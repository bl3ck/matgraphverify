"""Training and split-conformal calibration pipeline for CrystalPlausibilityGNN."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pymatgen.core import Composition

from matgraphverify.datasets import (
    ExpBandGapSample,
    JarvisSample,
    load_foundry_exp_bandgaps,
    load_jarvis_dft_3d,
    split_by_reduced_formula,
)
from matgraphverify.gnn import (
    CrystalPlausibilityGNN,
    FidelityConformalCalibrator,
    fit_fidelity_calibrator,
    save_verifier_checkpoint,
)
from matgraphverify.graph import (
    GraphData,
    collate_graphs,
    composition_to_graph,
    structure_to_graph,
)
from matgraphverify.schemas import PropertyType


@dataclass
class TrainingSummary:
    """Metrics and artifact paths returned by ``train_and_calibrate``."""

    checkpoint_dir: Path
    n_train: int
    n_cal: int
    n_test: int
    train_loss_final: float
    cal_mae: dict[str, float]
    conformal_summary: dict[str, dict[str, Any]]


def _select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _compute_target_stats(samples: list[JarvisSample]) -> dict[PropertyType, tuple[float, float]]:
    stats: dict[PropertyType, tuple[float, float]] = {}
    for prop in PropertyType:
        vals = [s.targets[prop] for s in samples if prop in s.targets]
        if vals:
            arr = np.asarray(vals, dtype=np.float32)
            stats[prop] = (float(np.mean(arr)), max(float(np.std(arr)), 1e-3))
        else:
            stats[prop] = (0.0, 1.0)
    return stats


def _gaussian_nll(
    mu_norm: torch.Tensor,
    sigma_norm: torch.Tensor,
    y_norm: torch.Tensor,
) -> torch.Tensor:
    return 0.5 * ((y_norm - mu_norm) / sigma_norm) ** 2 + torch.log(sigma_norm)


def _predict_batch(
    model: CrystalPlausibilityGNN,
    graphs: list[GraphData],
    device: torch.device,
    batch_size: int = 128,
) -> dict[PropertyType, tuple[np.ndarray, np.ndarray]]:
    model.eval()
    means: dict[PropertyType, list[np.ndarray]] = {p: [] for p in model.properties}
    sigmas: dict[PropertyType, list[np.ndarray]] = {p: [] for p in model.properties}
    with torch.no_grad():
        for start in range(0, len(graphs), batch_size):
            batch = collate_graphs(graphs[start : start + batch_size])
            batch.node_feats = batch.node_feats.to(device)
            batch.node_weights = batch.node_weights.to(device)
            batch.edge_index = batch.edge_index.to(device)
            batch.edge_attr = batch.edge_attr.to(device)
            batch.batch_index = batch.batch_index.to(device)
            out = model(batch)
            for prop, (m, s) in out.items():
                means[prop].append(m.cpu().numpy())
                sigmas[prop].append(s.cpu().numpy())
    return {
        prop: (
            np.concatenate(means[prop]) if means[prop] else np.array([], dtype=np.float32),
            np.concatenate(sigmas[prop]) if sigmas[prop] else np.array([], dtype=np.float32),
        )
        for prop in model.properties
    }


@dataclass
class DataSplits:
    """Zero-leakage formula-disjoint dataset splits for JARVIS and Foundry-ML."""

    train_samples: list[JarvisSample]
    cal_samples: list[JarvisSample]
    test_samples: list[JarvisSample]
    cal_exp: list[ExpBandGapSample]
    test_exp: list[ExpBandGapSample]


def prepare_data_splits(
    raw_dir: Path,
    max_samples: int | None = None,
    seed: int = 42,
) -> DataSplits:
    """Load JARVIS + Foundry experimental band gaps with zero formula leakage."""
    rng = random.Random(seed)
    samples = load_jarvis_dft_3d(raw_dir, max_samples=max_samples, seed=seed)
    train_samples, cal_samples, test_samples = split_by_reduced_formula(samples, seed=seed)

    train_formulas = {s.reduced_formula for s in train_samples}
    test_formulas = {s.reduced_formula for s in test_samples}
    all_exp = load_foundry_exp_bandgaps(raw_dir)
    cal_exp = [
        e
        for e in all_exp
        if e.reduced_formula not in train_formulas and e.reduced_formula not in test_formulas
    ]
    test_exp = [e for e in all_exp if e.reduced_formula in test_formulas]

    cal_exp_split: list[ExpBandGapSample] = []
    if len(cal_exp) >= 20:
        exp_formulas = sorted({e.reduced_formula for e in cal_exp})
        rng.shuffle(exp_formulas)
        half = max(20, len(exp_formulas) // 2)
        cal_exp_formulas = set(exp_formulas[:half])
        cal_exp_split = [e for e in cal_exp if e.reduced_formula in cal_exp_formulas]
        extra_test_exp = [e for e in cal_exp if e.reduced_formula not in cal_exp_formulas]
        test_exp.extend(extra_test_exp)

    return DataSplits(
        train_samples=train_samples,
        cal_samples=cal_samples,
        test_samples=test_samples,
        cal_exp=cal_exp_split,
        test_exp=test_exp,
    )


def calibrate_from_split_predictions(
    cal_samples: list[JarvisSample],
    cal_preds: dict[PropertyType, tuple[np.ndarray, np.ndarray]],
    cal_exp: list[ExpBandGapSample],
    exp_preds: tuple[np.ndarray, np.ndarray] | None,
    *,
    alpha: float = 0.05,
) -> FidelityConformalCalibrator:
    """Fit ``FidelityConformalCalibrator`` uniformly from precomputed cal-split predictions."""
    cal_targets: dict[PropertyType, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for prop in PropertyType:
        idxs = [i for i, s in enumerate(cal_samples) if prop in s.targets]
        if idxs:
            cal_targets[prop] = (
                np.array([cal_samples[i].targets[prop] for i in idxs], dtype=np.float32),
                cal_preds[prop][0][idxs],
                cal_preds[prop][1][idxs],
            )

    hse_idxs = [i for i, s in enumerate(cal_samples) if s.hse_gap is not None]
    hse_data = (
        (
            np.array([float(cal_samples[i].hse_gap) for i in hse_idxs], dtype=np.float32),
            cal_preds[PropertyType.BAND_GAP][0][hse_idxs],
            cal_preds[PropertyType.BAND_GAP][1][hse_idxs],
        )
        if len(hse_idxs) >= 15
        else None
    )

    mbj_idxs = [i for i, s in enumerate(cal_samples) if s.mbj_gap is not None]
    mbj_data = (
        (
            np.array([float(cal_samples[i].mbj_gap) for i in mbj_idxs], dtype=np.float32),
            cal_preds[PropertyType.BAND_GAP][0][mbj_idxs],
            cal_preds[PropertyType.BAND_GAP][1][mbj_idxs],
        )
        if len(mbj_idxs) >= 20
        else None
    )

    exp_data = (
        (
            np.array([e.exp_gap for e in cal_exp], dtype=np.float32),
            exp_preds[0],
            exp_preds[1],
        )
        if exp_preds is not None and len(cal_exp) >= 20
        else None
    )

    return fit_fidelity_calibrator(
        cal_targets=cal_targets,
        alpha=alpha,
        hse_data=hse_data,
        mbj_data=mbj_data,
        exp_data=exp_data,
    )


def train_and_calibrate(
    raw_dir: Path,
    checkpoint_dir: Path,
    max_samples: int | None = 8000,
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    hidden_dim: int = 96,
    num_layers: int = 3,
    alpha: float = 0.05,
    seed: int = 42,
    device_name: str = "auto",
) -> tuple[
    TrainingSummary,
    list[JarvisSample],
    list[ExpBandGapSample],
]:
    """Train ``CrystalPlausibilityGNN`` on NIST JARVIS-DFT and fit conformal calibration."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    device = _select_device(device_name)

    splits = prepare_data_splits(raw_dir=raw_dir, max_samples=max_samples, seed=seed)
    train_samples = splits.train_samples
    cal_samples = splits.cal_samples
    test_samples = splits.test_samples

    # Pre-build crystal + composition graphs so training epochs are fast.
    train_crystal_graphs = [structure_to_graph(s.structure) for s in train_samples]
    train_comp_graphs = [composition_to_graph(s.structure.composition) for s in train_samples]
    cal_crystal_graphs = [structure_to_graph(s.structure) for s in cal_samples]

    stats = _compute_target_stats(train_samples)
    model = CrystalPlausibilityGNN(hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    model.set_target_stats(stats)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    # Build target tensors once for train split.
    n_train = len(train_samples)
    y_mat = np.zeros((n_train, len(PropertyType)), dtype=np.float32)
    mask_mat = np.zeros((n_train, len(PropertyType)), dtype=np.bool_)
    props = list(PropertyType)
    for row_idx, s in enumerate(train_samples):
        for col_idx, prop in enumerate(props):
            if prop in s.targets:
                mean_p, scale_p = stats[prop]
                y_mat[row_idx, col_idx] = (s.targets[prop] - mean_p) / scale_p
                mask_mat[row_idx, col_idx] = True

    final_loss = 0.0
    order = list(range(n_train))
    for _epoch in range(epochs):
        model.train()
        rng.shuffle(order)
        epoch_loss = 0.0
        n_steps = 0
        for start in range(0, n_train, batch_size):
            batch_ids = order[start : start + batch_size]
            # Mix 75% crystal graphs and 25% composition graphs so formula-only papers work too.
            batch_graphs = [
                train_comp_graphs[i] if rng.random() < 0.25 else train_crystal_graphs[i]
                for i in batch_ids
            ]
            bg = collate_graphs(batch_graphs)
            bg.node_feats = bg.node_feats.to(device)
            bg.node_weights = bg.node_weights.to(device)
            bg.edge_index = bg.edge_index.to(device)
            bg.edge_attr = bg.edge_attr.to(device)
            bg.batch_index = bg.batch_index.to(device)

            out_norm = model.forward_normalized(bg)
            total_loss = torch.tensor(0.0, device=device)
            active_props = 0
            for col_idx, prop in enumerate(props):
                mask_np = mask_mat[batch_ids, col_idx]
                if not np.any(mask_np):
                    continue
                mask_t = torch.from_numpy(mask_np).to(device)
                y_t = torch.from_numpy(y_mat[batch_ids, col_idx]).to(device)
                mu_norm, sigma_norm = out_norm[prop]
                loss_p = _gaussian_nll(mu_norm[mask_t], sigma_norm[mask_t], y_t[mask_t]).mean()
                total_loss = total_loss + loss_p
                active_props += 1

            if active_props == 0:
                continue
            loss = total_loss / active_props
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            n_steps += 1
        scheduler.step()
        final_loss = epoch_loss / max(n_steps, 1)

    # Fit split-conformal calibration on held-out calibration split (DFT_PBE + HSE06 + UNKNOWN).
    cal_preds = _predict_batch(model, cal_crystal_graphs, device=device)
    cal_mae: dict[str, float] = {}
    for prop in props:
        idxs = [i for i, s in enumerate(cal_samples) if prop in s.targets]
        if idxs:
            y_true = np.array([cal_samples[i].targets[prop] for i in idxs], dtype=np.float32)
            cal_mae[prop.value] = float(np.mean(np.abs(y_true - cal_preds[prop][0][idxs])))

    cal_exp_split = splits.cal_exp
    test_exp = splits.test_exp
    exp_gap_preds: tuple[np.ndarray, np.ndarray] | None = None
    if len(cal_exp_split) >= 20:
        cal_by_formula: dict[str, JarvisSample] = {}
        for s in cal_samples:
            cal_by_formula.setdefault(s.reduced_formula, s)

        exp_graphs = [
            structure_to_graph(cal_by_formula[e.reduced_formula].structure)
            if e.reduced_formula in cal_by_formula
            else composition_to_graph(Composition(e.composition_str))
            for e in cal_exp_split
        ]
        exp_gap_preds = _predict_batch(model, exp_graphs, device=device)[PropertyType.BAND_GAP]

    calibrator = calibrate_from_split_predictions(
        cal_samples=cal_samples,
        cal_preds=cal_preds,
        cal_exp=cal_exp_split,
        exp_preds=exp_gap_preds,
        alpha=alpha,
    )

    conformal_summary = calibrator.to_dict()
    save_verifier_checkpoint(
        checkpoint_dir,
        model.cpu(),
        calibrator,
        metadata={
            "n_train": n_train,
            "n_cal": len(cal_samples),
            "n_test": len(test_samples),
            "cal_mae": cal_mae,
            "alpha": alpha,
            "seed": seed,
        },
    )

    summary = TrainingSummary(
        checkpoint_dir=checkpoint_dir,
        n_train=n_train,
        n_cal=len(cal_samples),
        n_test=len(test_samples),
        train_loss_final=float(final_loss) if math.isfinite(final_loss) else 0.0,
        cal_mae=cal_mae,
        conformal_summary=conformal_summary,
    )
    return summary, test_samples, test_exp
