"""CGCNN-style gated Crystal GNN and split-conformal fidelity calibrator."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from matgraphverify.graph import EDGE_FEAT_DIM, ELEMENT_FEAT_DIM, BatchedGraph
from matgraphverify.schemas import MethodFidelity, PropertyType


class CGCNNBlock(nn.Module):
    """Edge-gated crystal graph convolution with residual LayerNorm."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.edge_gate = nn.Linear(3 * hidden_dim, 2 * hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_emb: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        z = torch.cat([h[dst], h[src], edge_emb], dim=-1)
        gated = self.edge_gate(z)
        gate_part, core_part = gated.chunk(2, dim=-1)
        messages = torch.sigmoid(gate_part) * F.silu(core_part)
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, messages)
        return self.norm(h + self.out_proj(agg))


class CrystalPlausibilityGNN(nn.Module):
    """Multi-task Crystal/Molecular GNN predicting property mean and uncertainty."""

    def __init__(
        self,
        hidden_dim: int = 96,
        num_layers: int = 3,
        dropout: float = 0.05,
        properties: tuple[PropertyType, ...] = tuple(PropertyType),
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.properties = properties

        self.node_embed = nn.Sequential(
            nn.Linear(ELEMENT_FEAT_DIM, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_embed = nn.Linear(EDGE_FEAT_DIM, hidden_dim)
        self.convs = nn.ModuleList([CGCNNBlock(hidden_dim) for _ in range(num_layers)])
        self.register_buffer("target_means", torch.zeros(len(properties), dtype=torch.float32))
        self.register_buffer("target_scales", torch.ones(len(properties), dtype=torch.float32))
        self._prop_index = {prop: idx for idx, prop in enumerate(properties)}
        self.heads = nn.ModuleDict(
            {
                prop.value: nn.Sequential(
                    nn.Linear(2 * hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 2),  # (mean, raw_log_sigma)
                )
                for prop in properties
            }
        )

    def set_target_stats(self, stats: dict[PropertyType, tuple[float, float]]) -> None:
        """Set per-property standardization ``(mean, scale)`` buffers."""
        means = torch.zeros(len(self.properties), dtype=torch.float32)
        scales = torch.ones(len(self.properties), dtype=torch.float32)
        for prop, idx in self._prop_index.items():
            if prop in stats:
                mean_val, scale_val = stats[prop]
                means[idx] = float(mean_val)
                scales[idx] = max(float(scale_val), 1e-3)
        self.target_means.copy_(means.to(self.target_means.device))
        self.target_scales.copy_(scales.to(self.target_scales.device))

    def encode(self, batch: BatchedGraph) -> torch.Tensor:
        """Encode a ``BatchedGraph`` into fixed-size graph embeddings."""
        h = self.node_embed(batch.node_feats)
        e = self.edge_embed(batch.edge_attr)
        for conv in self.convs:
            h = conv(h, batch.edge_index, e)

        # Stoichiometric/uniform weighted mean pooling + max pooling per graph.
        weighted_h = h * batch.node_weights.unsqueeze(-1)
        mean_pool = torch.zeros((batch.num_graphs, self.hidden_dim), dtype=h.dtype, device=h.device)
        mean_pool.index_add_(0, batch.batch_index, weighted_h)

        max_pool = torch.full(
            (batch.num_graphs, self.hidden_dim),
            -1e9,
            dtype=h.dtype,
            device=h.device,
        )
        idx_expand = batch.batch_index.unsqueeze(-1).expand(-1, self.hidden_dim)
        max_pool.scatter_reduce_(0, idx_expand, h, reduce="amax", include_self=True)
        return torch.cat([mean_pool, max_pool], dim=-1)

    def forward_normalized(
        self, batch: BatchedGraph
    ) -> dict[PropertyType, tuple[torch.Tensor, torch.Tensor]]:
        """Predict standardized ``(mean_norm, sigma_norm)`` tensors per target property."""
        graph_emb = self.encode(batch)
        outputs: dict[PropertyType, tuple[torch.Tensor, torch.Tensor]] = {}
        for prop in self.properties:
            raw = self.heads[prop.value](graph_emb)
            mean_norm = raw[:, 0]
            sigma_norm = F.softplus(raw[:, 1]) + 1e-2
            outputs[prop] = (mean_norm, sigma_norm)
        return outputs

    def forward(self, batch: BatchedGraph) -> dict[PropertyType, tuple[torch.Tensor, torch.Tensor]]:
        """Predict ``(mean, sigma)`` tensors in physical units per target property."""
        norm_outputs = self.forward_normalized(batch)
        outputs: dict[PropertyType, tuple[torch.Tensor, torch.Tensor]] = {}
        for prop, (mean_norm, sigma_norm) in norm_outputs.items():
            idx = self._prop_index[prop]
            scale = self.target_scales[idx]
            mean = mean_norm * scale + self.target_means[idx]
            sigma = sigma_norm * scale
            outputs[prop] = (mean, sigma)
        return outputs


@dataclass
class ConformalParams:
    """Calibrated affine fidelity transform + split-conformal residual quantile."""

    scale: float = 1.0
    bias: float = 0.0
    residual_quantile: float = 3.0
    min_sigma: float = 0.05
    n_calibration: int = 0
    split_threshold: float | None = None
    high_regime: dict[str, float | int] | None = None

    def regime_params(self, y_pred: float) -> tuple[float, float, float, float]:
        """Return ``(scale, bias, residual_quantile, min_sigma)`` for ``y_pred``."""
        if (
            self.split_threshold is not None
            and self.high_regime is not None
            and y_pred >= self.split_threshold
        ):
            return (
                float(self.high_regime["scale"]),
                float(self.high_regime["bias"]),
                float(self.high_regime["residual_quantile"]),
                float(self.high_regime["min_sigma"]),
            )
        return (self.scale, self.bias, self.residual_quantile, self.min_sigma)


def _fit_single_regime(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma_pred: np.ndarray,
    alpha: float,
    fit_affine: bool,
    min_sigma: float,
) -> tuple[float, float, float, int]:
    scale, bias = 1.0, 0.0
    if fit_affine and len(y_true) >= 15 and np.std(y_pred) > 1e-6:
        cov = float(np.cov(y_pred, y_true, ddof=1)[0, 1])
        var = float(np.var(y_pred, ddof=1)) + 1e-4
        scale = float(np.clip(cov / var, 0.5, 2.5))
        bias = float(np.mean(y_true) - scale * np.mean(y_pred))

    cal_pred = scale * y_pred + bias
    eff_sigma = np.maximum(sigma_pred, min_sigma)
    nonconformity = np.abs(y_true - cal_pred) / eff_sigma
    n = len(nonconformity)
    q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    q_val = float(np.quantile(nonconformity, q_level, method="higher"))
    return scale, bias, max(q_val, 1.5), int(n)


class FidelityConformalCalibrator:
    """Split-conformal calibrator conditioned on ``(property_type, method_fidelity)``."""

    def __init__(self, params: dict[str, ConformalParams] | None = None) -> None:
        self.params: dict[str, ConformalParams] = params or {}

    @staticmethod
    def _key(prop: PropertyType, fidelity: MethodFidelity) -> str:
        return f"{prop.value}:{fidelity.value}"

    def fit_group(
        self,
        prop: PropertyType,
        fidelity: MethodFidelity,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sigma_pred: np.ndarray,
        alpha: float = 0.05,
        fit_affine: bool = False,
        min_sigma: float = 0.05,
        split_threshold: float | None = None,
    ) -> ConformalParams:
        """Fit split-conformal threshold (and optional affine shift) on calibration data."""
        if len(y_true) == 0:
            raise ValueError("Calibration set cannot be empty.")

        if split_threshold is not None:
            low_mask = y_pred < split_threshold
            high_mask = ~low_mask
            if int(np.sum(low_mask)) >= 20 and int(np.sum(high_mask)) >= 20:
                s_l, b_l, q_l, n_l = _fit_single_regime(
                    y_true[low_mask],
                    y_pred[low_mask],
                    sigma_pred[low_mask],
                    alpha=alpha,
                    fit_affine=fit_affine,
                    min_sigma=min_sigma,
                )
                s_h, b_h, q_h, n_h = _fit_single_regime(
                    y_true[high_mask],
                    y_pred[high_mask],
                    sigma_pred[high_mask],
                    alpha=alpha,
                    fit_affine=fit_affine,
                    min_sigma=min_sigma,
                )
                cp = ConformalParams(
                    scale=s_l,
                    bias=b_l,
                    residual_quantile=q_l,
                    min_sigma=min_sigma,
                    n_calibration=n_l + n_h,
                    split_threshold=split_threshold,
                    high_regime={
                        "scale": s_h,
                        "bias": b_h,
                        "residual_quantile": q_h,
                        "min_sigma": min_sigma,
                        "n_calibration": n_h,
                    },
                )
                self.params[self._key(prop, fidelity)] = cp
                return cp

        scale, bias, q_val, n = _fit_single_regime(
            y_true,
            y_pred,
            sigma_pred,
            alpha=alpha,
            fit_affine=fit_affine,
            min_sigma=min_sigma,
        )
        cp = ConformalParams(
            scale=scale,
            bias=bias,
            residual_quantile=q_val,
            min_sigma=min_sigma,
            n_calibration=n,
        )
        self.params[self._key(prop, fidelity)] = cp
        return cp

    def evaluate(
        self,
        prop: PropertyType,
        fidelity: MethodFidelity,
        y_extracted: float,
        y_pred: float,
        sigma_pred: float,
    ) -> tuple[float, float, tuple[float, float], float, bool]:
        """Score an extracted value against calibrated GNN interval.

        Returns:
            ``(cal_pred, eff_sigma, (low, high), z_score, is_within_interval)``.
        """
        cp = (
            self.params.get(self._key(prop, fidelity))
            or self.params.get(self._key(prop, MethodFidelity.DFT_PBE))
            or self.params.get(self._key(prop, MethodFidelity.UNKNOWN))
            or ConformalParams()
        )
        scale, bias, q_val, min_sig = cp.regime_params(y_pred)
        cal_pred = scale * y_pred + bias
        if prop in (PropertyType.BAND_GAP, PropertyType.DENSITY, PropertyType.BULK_MODULUS):
            cal_pred = max(0.0, cal_pred)
        eff_sigma = max(float(sigma_pred), min_sig)
        half_width = q_val * eff_sigma
        low = cal_pred - half_width
        if prop in (PropertyType.BAND_GAP, PropertyType.DENSITY, PropertyType.BULK_MODULUS):
            low = max(0.0, low)
        high = cal_pred + half_width
        z_score = abs(y_extracted - cal_pred) / eff_sigma
        is_plausible = low <= y_extracted <= high
        return cal_pred, eff_sigma, (low, high), float(z_score), is_plausible

    def to_dict(self) -> dict[str, Any]:
        return {k: asdict(v) for k, v in self.params.items()}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> FidelityConformalCalibrator:
        return cls({k: ConformalParams(**v) for k, v in raw.items()})


def fit_fidelity_calibrator(
    *,
    cal_targets: dict[PropertyType, tuple[np.ndarray, np.ndarray, np.ndarray]],
    alpha: float = 0.05,
    hse_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    mbj_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    exp_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> FidelityConformalCalibrator:
    """Fit a ``FidelityConformalCalibrator`` uniformly across all supported fidelities."""
    calibrator = FidelityConformalCalibrator()
    for prop, (y_true, y_pred, s_pred) in cal_targets.items():
        if len(y_true) == 0:
            continue
        calibrator.fit_group(prop, MethodFidelity.DFT_PBE, y_true, y_pred, s_pred, alpha=alpha)
        calibrator.fit_group(prop, MethodFidelity.UNKNOWN, y_true, y_pred, s_pred, alpha=alpha)

    if hse_data is not None and len(hse_data[0]) >= 15:
        y_hse, p_hse, s_hse = hse_data
        calibrator.fit_group(
            PropertyType.BAND_GAP,
            MethodFidelity.DFT_HSE06,
            y_hse,
            p_hse,
            s_hse,
            alpha=alpha,
            fit_affine=True,
        )

    if mbj_data is not None and len(mbj_data[0]) >= 20:
        y_mbj, p_mbj, s_mbj = mbj_data
        calibrator.fit_group(
            PropertyType.BAND_GAP,
            MethodFidelity.DFT_SCAN,
            y_mbj,
            p_mbj,
            s_mbj,
            alpha=alpha,
            fit_affine=True,
            split_threshold=0.25,
        )

    if exp_data is not None and len(exp_data[0]) >= 20:
        y_exp, p_exp, s_exp = exp_data
        calibrator.fit_group(
            PropertyType.BAND_GAP,
            MethodFidelity.EXPERIMENTAL,
            y_exp,
            p_exp,
            s_exp,
            alpha=alpha,
            fit_affine=True,
            min_sigma=0.20,
            split_threshold=0.25,
        )

    return calibrator


def save_verifier_checkpoint(
    checkpoint_dir: Path,
    model: CrystalPlausibilityGNN,
    calibrator: FidelityConformalCalibrator,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save GNN weights and conformal calibration safely (weights_only + JSON)."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_dir / "model_weights.pt")
    payload = {
        "model_config": {
            "hidden_dim": model.hidden_dim,
            "num_layers": model.num_layers,
            "dropout": model.dropout,
            "properties": [p.value for p in model.properties],
        },
        "calibrator": calibrator.to_dict(),
        "metadata": metadata or {},
    }
    (checkpoint_dir / "calibrator.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_verifier_checkpoint(
    checkpoint_dir: Path,
    device: str | torch.device = "cpu",
) -> tuple[CrystalPlausibilityGNN, FidelityConformalCalibrator, dict[str, Any]]:
    """Load GNN weights (``weights_only=True``) and JSON conformal calibration."""
    cfg = json.loads((checkpoint_dir / "calibrator.json").read_text(encoding="utf-8"))
    mc = cfg["model_config"]
    model = CrystalPlausibilityGNN(
        hidden_dim=mc["hidden_dim"],
        num_layers=mc["num_layers"],
        dropout=mc["dropout"],
        properties=tuple(PropertyType(p) for p in mc["properties"]),
    )
    state_dict = torch.load(
        checkpoint_dir / "model_weights.pt",
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()
    calibrator = FidelityConformalCalibrator.from_dict(cfg["calibrator"])
    return model, calibrator, cfg.get("metadata", {})
