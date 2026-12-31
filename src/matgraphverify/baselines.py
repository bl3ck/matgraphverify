"""Formula-only baseline predictors (Ridge, CrabNet) and unified comparison harness."""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from pymatgen.core import Composition, Element
from sklearn.linear_model import Ridge

from matgraphverify.benchmark import (
    BenchmarkCase,
    _batch_predict_np,
    _comp_descriptor,
    evaluate_matphysbench,
)
from matgraphverify.chemistry import resolve_and_validate_chemistry
from matgraphverify.datasets import ExpBandGapSample, JarvisSample
from matgraphverify.gnn import (
    CrystalPlausibilityGNN,
    FidelityConformalCalibrator,
)
from matgraphverify.graph import (
    ELEMENT_FEAT_DIM,
    composition_to_graph,
    element_features,
    structure_to_graph,
)
from matgraphverify.schemas import PropertyType
from matgraphverify.train import calibrate_from_split_predictions
from matgraphverify.verifier import MatGraphVerifier


def _build_element_table() -> torch.Tensor:
    rows = [np.zeros(ELEMENT_FEAT_DIM, dtype=np.float32)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for z in range(1, 96):
            rows.append(np.asarray(element_features(Element.from_Z(z)), dtype=np.float32))
    return torch.from_numpy(np.vstack(rows))


def _encode_compositions(
    comps: list[Composition],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    n = len(comps)
    max_el = max((len(c.reduced_composition.elements) for c in comps), default=1)
    max_el = max(max_el, 1)
    z_mat = np.zeros((n, max_el), dtype=np.int64)
    frac_mat = np.zeros((n, max_el), dtype=np.float32)
    mask_mat = np.ones((n, max_el), dtype=bool)
    lens = np.ones(n, dtype=np.int64)
    for i, raw_c in enumerate(comps):
        comp = raw_c.reduced_composition
        els = [el for el in sorted(comp.elements, key=lambda e: e.Z) if el.Z <= 95]
        lens[i] = max(len(els), 1)
        for j, el in enumerate(els):
            z_mat[i, j] = el.Z
            frac_mat[i, j] = float(comp.get_atomic_fraction(el))
            mask_mat[i, j] = False
    return (
        torch.from_numpy(z_mat),
        torch.from_numpy(frac_mat),
        torch.from_numpy(mask_mat),
        lens,
    )


class CrabNetRegressor(nn.Module):
    """Compositionally Restricted Attention Network predicting heteroscedastic ``(mu, sigma)``.

    Follows Wang et al. (*npj Comput. Mater.* 2021): elemental descriptors + embeddings
    combined with fractional/log-fractional sinusoidal stoichiometry encoding, self-attention
    without positional token order, and RobustL1 heteroscedastic uncertainty estimation.
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.register_buffer("elem_table", _build_element_table())
        self.z_emb = nn.Embedding(96, d_model, padding_idx=0)
        self.feat_proj = nn.Linear(ELEMENT_FEAT_DIM, d_model)
        self.frac_proj = nn.Linear(d_model, d_model)
        half = d_model // 2
        self.register_buffer("pe_dim", torch.arange(0, half // 2, dtype=torch.float32))
        self.register_buffer("ple_dim", torch.arange(0, (d_model - half) // 2, dtype=torch.float32))
        enc = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2),
        )
        self.target_mean = 0.0
        self.target_scale = 1.0

    def _frac_encoding(self, frac: torch.Tensor) -> torch.Tensor:
        f = frac.unsqueeze(-1).clamp(min=1e-4)
        pe_scale = 10000.0 ** (-2.0 * self.pe_dim / max(len(self.pe_dim) * 2, 1))
        ang_pe = f * pe_scale * (2.0 * math.pi)
        pe = torch.cat([torch.sin(ang_pe), torch.cos(ang_pe)], dim=-1)

        f_log = torch.clamp((torch.log2(f) + 10.0) / 10.0, 0.0, 1.0)
        ple_scale = 10000.0 ** (-2.0 * self.ple_dim / max(len(self.ple_dim) * 2, 1))
        ang_ple = f_log * ple_scale * (2.0 * math.pi)
        ple = torch.cat([torch.sin(ang_ple), torch.cos(ang_ple)], dim=-1)
        return self.frac_proj(torch.cat([pe, ple], dim=-1))

    def forward_normalized(
        self,
        z: torch.Tensor,
        frac: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict standardized ``(mu_norm, sigma_norm)`` from padded element batches."""
        x = self.z_emb(z) + self.feat_proj(self.elem_table[z]) + self._frac_encoding(frac)
        h = self.encoder(x, src_key_padding_mask=pad_mask)
        out = self.head(h)
        w = frac.masked_fill(pad_mask, 0.0)
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        mu_n = (out[:, :, 0] * w).sum(dim=-1)
        log_s = (out[:, :, 1] * w).sum(dim=-1).clamp(-6.0, 4.0)
        return mu_n, torch.exp(log_s)

    def predict_compositions(
        self,
        comps: list[Composition],
        batch_size: int = 1024,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict physical ``(mean, sigma)`` numpy arrays for a list of compositions."""
        if not comps:
            empty = np.array([], dtype=np.float32)
            return empty, empty
        z, frac, pad, lens = _encode_compositions(comps)
        self.eval()
        mus, sigs = [], []
        with torch.no_grad():
            for start in range(0, len(comps), batch_size):
                seq_len = int(lens[start : start + batch_size].max())
                mn, sn = self.forward_normalized(
                    z[start : start + batch_size, :seq_len],
                    frac[start : start + batch_size, :seq_len],
                    pad[start : start + batch_size, :seq_len],
                )
                mus.append(mn.numpy() * self.target_scale + self.target_mean)
                sigs.append(sn.numpy() * self.target_scale)
        return np.concatenate(mus), np.concatenate(sigs)


class _DictPredictor:
    """Generic multi-property formula predictor adapter for ``MatGraphVerifier``."""

    def __init__(self, predict_batch_fn: Any) -> None:
        self._predict_batch_fn = predict_batch_fn
        self._cache: dict[tuple[str, str], tuple[float, float]] = {}

    def warm_cache(self, comps: list[Composition], prop: PropertyType) -> None:
        missing = [
            c
            for c in comps
            if (c.reduced_composition.reduced_formula, prop.value) not in self._cache
        ]
        if not missing:
            return
        dedup: dict[str, Composition] = {
            c.reduced_composition.reduced_formula: c.reduced_composition for c in missing
        }
        keys = list(dedup.keys())
        means, sigmas = self._predict_batch_fn([dedup[k] for k in keys], prop)
        for k, m, s in zip(keys, means, sigmas, strict=True):
            self._cache[(k, prop.value)] = (float(m), float(s))

    def predict(self, composition: Composition, prop: PropertyType) -> tuple[float, float] | None:
        key = (composition.reduced_composition.reduced_formula, prop.value)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        res = self._predict_batch_fn([composition.reduced_composition], prop)
        if res is None:
            return None
        means, sigmas = res
        val = (float(means[0]), float(sigmas[0]))
        self._cache[key] = val
        return val


def _train_crabnet_property(
    prop: PropertyType,
    train_samples: list[JarvisSample],
    tr_z: torch.Tensor,
    tr_f: torch.Tensor,
    tr_m: torch.Tensor,
    tr_len: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    d_model: int,
    nhead: int,
    num_layers: int,
    lr: float,
    seed: int,
) -> CrabNetRegressor:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr_idx = np.array([i for i, s in enumerate(train_samples) if prop in s.targets], dtype=np.int64)
    y_tr = np.array([train_samples[i].targets[prop] for i in tr_idx], dtype=np.float32)
    mean_y = float(np.mean(y_tr))
    scale_y = max(float(np.std(y_tr)), 1e-3)
    y_norm = torch.from_numpy((y_tr - mean_y) / scale_y)

    model = CrabNetRegressor(d_model=d_model, nhead=nhead, num_layers=num_layers)
    model.target_mean = mean_y
    model.target_scale = scale_y
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    sqrt2 = math.sqrt(2.0)

    for _ in range(epochs):
        model.train()
        order = np.argsort(tr_len[tr_idx] + rng.uniform(0.0, 0.8, size=len(tr_idx)))
        batches = [order[s : s + batch_size] for s in range(0, len(order), batch_size)]
        rng.shuffle(batches)
        for pos in batches:
            b = tr_idx[pos]
            seq_len = int(tr_len[b].max())
            mu_n, sig_n = model.forward_normalized(
                tr_z[b, :seq_len], tr_f[b, :seq_len], tr_m[b, :seq_len]
            )
            yt = y_norm[pos]
            loss = (sqrt2 * torch.abs(yt - mu_n) / sig_n + torch.log(sig_n)).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

    return model


def _calibrate_formula_predictor(
    predict_batch_fn: Any,
    cal_samples: list[JarvisSample],
    cal_exp: list[ExpBandGapSample],
    *,
    alpha: float = 0.05,
) -> FidelityConformalCalibrator:
    cal_comps = [s.structure.composition for s in cal_samples]
    cal_preds = {prop: predict_batch_fn(cal_comps, prop) for prop in PropertyType}
    exp_preds = (
        predict_batch_fn([Composition(e.composition_str) for e in cal_exp], PropertyType.BAND_GAP)
        if len(cal_exp) >= 20
        else None
    )
    return calibrate_from_split_predictions(
        cal_samples=cal_samples,
        cal_preds=cal_preds,
        cal_exp=cal_exp,
        exp_preds=exp_preds,
        alpha=alpha,
    )


def _compute_test_maes(
    test_samples: list[JarvisSample],
    predict_batch_fn: Any,
) -> dict[str, float]:
    maes: dict[str, float] = {}
    for prop in PropertyType:
        idxs = [i for i, s in enumerate(test_samples) if prop in s.targets]
        if not idxs:
            continue
        comps = [test_samples[i].structure.composition for i in idxs]
        preds, _ = predict_batch_fn(comps, prop)
        y_true = np.array([test_samples[i].targets[prop] for i in idxs], dtype=np.float32)
        maes[prop.value] = float(np.mean(np.abs(y_true - preds)))
    return maes


def evaluate_formula_only_baselines(
    *,
    train_samples: list[JarvisSample],
    cal_samples: list[JarvisSample],
    test_samples: list[JarvisSample],
    cal_exp: list[ExpBandGapSample],
    cases: list[BenchmarkCase],
    gnn_model: CrystalPlausibilityGNN,
    seed: int = 42,
    alpha: float = 0.05,
    crabnet_epochs: int = 16,
    crabnet_d_model: int = 256,
    crabnet_nhead: int = 4,
    crabnet_layers: int = 3,
    crabnet_batch_size: int = 512,
    crabnet_lr: float = 1e-3,
    save_crabnet_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare Ridge, CrabNet, and Formula-Only MatGraphVerify on identical splits and rules."""
    formula_cases = [
        BenchmarkCase(
            record=c.record.model_copy(update={"structure_dict": None, "structure_cif": None}),
            is_corrupted=c.is_corrupted,
            corruption_type=c.corruption_type,
            ground_truth_value=c.ground_truth_value,
            ground_truth_unit=c.ground_truth_unit,
        )
        for c in cases
    ]

    # 1) Composition Ridge
    x_tr = np.vstack([_comp_descriptor(s.structure.composition) for s in train_samples])
    x_cal = np.vstack([_comp_descriptor(s.structure.composition) for s in cal_samples])
    ridge_models: dict[PropertyType, Ridge] = {}
    ridge_stds: dict[PropertyType, float] = {}
    for prop in PropertyType:
        tr_i = [i for i, s in enumerate(train_samples) if prop in s.targets]
        cal_i = [i for i, s in enumerate(cal_samples) if prop in s.targets]
        if not tr_i or not cal_i:
            continue
        reg = Ridge(alpha=1.0)
        reg.fit(x_tr[tr_i], np.array([train_samples[i].targets[prop] for i in tr_i]))
        ridge_models[prop] = reg
        cal_hat = reg.predict(x_cal[cal_i]).astype(np.float32)
        cal_true = np.array([cal_samples[i].targets[prop] for i in cal_i], dtype=np.float32)
        ridge_stds[prop] = max(float(np.std(cal_true - cal_hat)), 0.1)

    def _ridge_batch(comps: list[Composition], prop: PropertyType) -> tuple[np.ndarray, np.ndarray]:
        feats = np.vstack([_comp_descriptor(c) for c in comps])
        pred = ridge_models[prop].predict(feats).astype(np.float32)
        return pred, np.full_like(pred, ridge_stds[prop])

    ridge_cal = _calibrate_formula_predictor(_ridge_batch, cal_samples, cal_exp, alpha=alpha)
    ridge_verifier = MatGraphVerifier(
        calibrator=ridge_cal,
        formula_predictor=_DictPredictor(_ridge_batch),
    )
    ridge_ablation = evaluate_matphysbench(formula_cases, ridge_verifier)

    # 2) CrabNet (single-task per property)
    tr_comps = [s.structure.composition for s in train_samples]
    tr_z, tr_f, tr_m, tr_len = _encode_compositions(tr_comps)
    crab_models: dict[PropertyType, CrabNetRegressor] = {}
    for offset, prop in enumerate(PropertyType):
        if not any(prop in s.targets for s in train_samples):
            continue
        crab_models[prop] = _train_crabnet_property(
            prop,
            train_samples,
            tr_z,
            tr_f,
            tr_m,
            tr_len,
            epochs=crabnet_epochs,
            batch_size=crabnet_batch_size,
            d_model=crabnet_d_model,
            nhead=crabnet_nhead,
            num_layers=crabnet_layers,
            lr=crabnet_lr,
            seed=seed + offset,
        )

    if save_crabnet_dir is not None:
        save_crabnet_dir.mkdir(parents=True, exist_ok=True)
        for prop, m in crab_models.items():
            torch.save(m.state_dict(), save_crabnet_dir / f"crabnet_{prop.value}.pt")

    def _crab_batch(comps: list[Composition], prop: PropertyType) -> tuple[np.ndarray, np.ndarray]:
        return crab_models[prop].predict_compositions(comps)

    crab_cal = _calibrate_formula_predictor(_crab_batch, cal_samples, cal_exp, alpha=alpha)
    crab_adapter = _DictPredictor(_crab_batch)
    case_comps: list[Composition] = []
    for c in formula_cases:
        chem = resolve_and_validate_chemistry(c.record, canonical_value=None)
        if chem.composition is not None:
            case_comps.append(chem.composition)
    for prop in crab_models:
        crab_adapter.warm_cache(case_comps, prop)
    crab_verifier = MatGraphVerifier(calibrator=crab_cal, formula_predictor=crab_adapter)
    crab_ablation = evaluate_matphysbench(formula_cases, crab_verifier)

    # 3) Formula-Only CrystalPlausibilityGNN under identical formula calibration & formula cases
    cal_gnn_preds = _batch_predict_np(
        gnn_model,
        [composition_to_graph(s.structure.composition) for s in cal_samples],
        batch_size=256,
    )
    exp_gnn_preds = (
        _batch_predict_np(
            gnn_model,
            [composition_to_graph(Composition(e.composition_str)) for e in cal_exp],
            batch_size=256,
        )[PropertyType.BAND_GAP]
        if len(cal_exp) >= 20
        else None
    )
    gnn_formula_cal = calibrate_from_split_predictions(
        cal_samples=cal_samples,
        cal_preds=cal_gnn_preds,
        cal_exp=cal_exp,
        exp_preds=exp_gnn_preds,
        alpha=alpha,
    )
    gnn_formula_verifier = MatGraphVerifier(model=gnn_model, calibrator=gnn_formula_cal)
    gnn_formula_ablation = evaluate_matphysbench(formula_cases, gnn_formula_verifier)

    # Also compute 3D GNN MAE on identical test split for clean separation of MAE vs AUROC
    test_3d_graphs = [structure_to_graph(s.structure) for s in test_samples]
    test_3d_preds = _batch_predict_np(gnn_model, test_3d_graphs, batch_size=256)
    test_f_graphs = [composition_to_graph(s.structure.composition) for s in test_samples]
    test_f_preds = _batch_predict_np(gnn_model, test_f_graphs, batch_size=256)
    gnn_3d_mae: dict[str, float] = {}
    gnn_f_mae: dict[str, float] = {}
    for prop in PropertyType:
        idxs = [i for i, s in enumerate(test_samples) if prop in s.targets]
        if not idxs:
            continue
        y_true = np.array([test_samples[i].targets[prop] for i in idxs], dtype=np.float32)
        gnn_3d_mae[prop.value] = float(np.mean(np.abs(y_true - test_3d_preds[prop][0][idxs])))
        gnn_f_mae[prop.value] = float(np.mean(np.abs(y_true - test_f_preds[prop][0][idxs])))

    return {
        "test_mae": {
            "ridge": _compute_test_maes(test_samples, _ridge_batch),
            "crabnet": _compute_test_maes(test_samples, _crab_batch),
            "crystal_gnn_formula": gnn_f_mae,
            "crystal_gnn_3d": gnn_3d_mae,
        },
        "verification": {
            "rules_only_formula": ridge_ablation["rules_only"],
            "ridge_only": ridge_ablation["gnn_only"],
            "ridge_plus_rules": ridge_ablation["matgraphverify"],
            "crabnet_only": crab_ablation["gnn_only"],
            "crabnet_plus_rules": crab_ablation["matgraphverify"],
            "gnn_formula_only": gnn_formula_ablation["gnn_only"],
            "gnn_formula_plus_rules": gnn_formula_ablation["matgraphverify"],
        },
    }
