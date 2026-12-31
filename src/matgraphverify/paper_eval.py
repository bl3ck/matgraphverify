"""Full-dataset paper evaluation suite and publication figure generator."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matgraphverify.agent_loop import build_literature_snippets, run_closed_loop_benchmark
from matgraphverify.baselines import evaluate_formula_only_baselines
from matgraphverify.benchmark import (
    build_matphysbench_v1,
    evaluate_composition_ridge_baseline,
    evaluate_conformal_coverage,
    evaluate_matphysbench,
    evaluate_modality_ablation,
    evaluate_operating_points,
    save_benchmark_cases,
)
from matgraphverify.schemas import PropertyType
from matgraphverify.train import TrainingSummary, prepare_data_splits, train_and_calibrate
from matgraphverify.verifier import MatGraphVerifier


def _aggregate_formula_baseline_runs(
    per_seed_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    mae_agg: dict[str, dict[str, dict[str, float]]] = {}
    for model_key in ("ridge", "crabnet", "crystal_gnn_formula", "crystal_gnn_3d"):
        mae_agg[model_key] = {}
        for prop in PropertyType:
            vals = [
                float(run["test_mae"][model_key][prop.value])
                for run in per_seed_runs
                if prop.value in run["test_mae"].get(model_key, {})
            ]
            if vals:
                mae_agg[model_key][prop.value] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }

    ver_metrics = (
        "auroc",
        "auprc",
        "f1",
        "precision",
        "recall",
        "false_positive_rate",
        "false_acceptance_rate",
        "closed_loop_recovery_rate",
    )
    variants = (
        "rules_only_formula",
        "ridge_only",
        "ridge_plus_rules",
        "crabnet_only",
        "crabnet_plus_rules",
        "gnn_formula_only",
        "gnn_formula_plus_rules",
    )
    ver_agg: dict[str, dict[str, dict[str, float]]] = {}
    for variant in variants:
        ver_agg[variant] = {}
        for m in ver_metrics:
            vals = [float(run["verification"][variant][m]) for run in per_seed_runs]
            ver_agg[variant][m] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
            }

    return {"test_mae": mae_agg, "verification": ver_agg}


def _aggregate_seed_metrics(per_seed_ablation: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [
        "auroc",
        "auprc",
        "f1",
        "precision",
        "recall",
        "false_positive_rate",
        "false_acceptance_rate",
        "closed_loop_recovery_rate",
    ]
    agg: dict[str, Any] = {}
    for variant in ("rules_only", "gnn_only", "matgraphverify"):
        agg[variant] = {}
        for m in metrics:
            vals = [float(run[variant][m]) for run in per_seed_ablation]
            agg[variant][m] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
            }
    return agg


def generate_paper_figures(suite: dict[str, Any], figures_dir: Path) -> list[Path]:
    """Render publication-quality PNG + PDF figures from observed suite metrics."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.dpi": 300,
        }
    )

    written: list[Path] = []

    # Figure 1: Ablation (AUROC/AUPRC/F1/Recall) + Corruption Mode Breakdown + Formula-Only
    ab = suite["primary_ablation"]
    mod = suite["modality_ablation"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    metric_keys = ["auroc", "auprc", "f1", "recall"]
    metric_labels = ["AUROC", "AUPRC", "F1", "Recall"]
    variants = [
        ("Rules Only", ab["rules_only"], "#94a3b8"),
        ("GNN Only", ab["gnn_only"], "#60a5fa"),
        ("MatGraphVerify (Formula)", mod["formula_only"], "#38bdf8"),
        ("MatGraphVerify (Full)", ab["matgraphverify"], "#1d4ed8"),
    ]
    x = np.arange(len(metric_keys))
    width = 0.2
    for idx, (label, data, color) in enumerate(variants):
        vals = [data[k] for k in metric_keys]
        bars = ax1.bar(x + (idx - 1.5) * width, vals, width, label=label, color=color)
        for b, v in zip(bars, vals, strict=True):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_labels)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Score")
    ax1.set_title("(a) Overall Benchmark & Modality Ablation")
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    modes = [
        ("unit_scale_error", "Unit Scale"),
        ("stoichiometry_error", "Stoichiometry"),
        ("row_swap_error", "Row Swap"),
        ("fidelity_conflation", "Fidelity Conflation"),
    ]
    x2 = np.arange(len(modes))
    for idx, (label, data, color) in enumerate(variants):
        vals = [data["per_type"][mk]["rate"] for mk, _ in modes]
        bars = ax2.bar(x2 + (idx - 1.5) * width, vals, width, label=label, color=color)
        for b, v in zip(bars, vals, strict=True):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                v + 0.015,
                f"{v * 100:.0f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([ml for _, ml in modes])
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Detection Recall (%)")
    ax2.set_title("(b) Recall by Scientific Hallucination Mode")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = figures_dir / f"fig1_ablation_and_modality.{ext}"
        fig.savefig(out, bbox_inches="tight")
        written.append(out)
    plt.close(fig)

    # Figure 2: Split-conformal empirical coverage + Experimental gap parity
    cov = suite["conformal_coverage"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    nom_levels = [0.80, 0.90, 0.95]
    ax1.plot([0.78, 0.97], [0.78, 0.97], "k:", linewidth=1.1, label="Ideal y = x")
    series_cfg = [
        ("band_gap", "Band Gap (DFT-PBE)", "#1e293b", "o", "-"),
        ("formation_energy_per_atom", "Formation Energy", "#475569", "s", "--"),
        ("bulk_modulus", "Bulk Modulus", "#64748b", "^", "-."),
        ("density", "Density", "#94a3b8", "D", ":"),
        ("band_gap:experimental", "Band Gap (Experimental)", "#1d4ed8", "P", "-"),
    ]
    for key, label, color, marker, linestyle in series_cfg:
        pts = sorted(cov["curves"].get(key, []), key=lambda item: item["nominal"])
        if not pts:
            continue
        xs = [p["nominal"] for p in pts]
        ys = [p["empirical_coverage"] for p in pts]
        lw = 2.2 if "experimental" in key else 1.5
        ax1.plot(
            xs,
            ys,
            marker=marker,
            linestyle=linestyle,
            linewidth=lw,
            label=label,
            color=color,
        )

    ax1.set_xticks(nom_levels)
    ax1.set_xticklabels(["80%", "90%", "95%"])
    ax1.set_xlim(0.78, 0.97)
    ax1.set_ylim(0.75, 1.01)
    ax1.set_xlabel("Nominal Split-Conformal Coverage (1 - α)")
    ax1.set_ylabel("Empirical Held-Out Coverage")
    ax1.set_title("(a) Formula-Disjoint Empirical Coverage")
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(linestyle="--", alpha=0.35)

    scatter = cov.get("exp_scatter", [])
    if scatter:
        pbe_x = np.array([p["pbe_gnn_mu"] for p in scatter])
        exp_y = np.array([p["true_exp_gap"] for p in scatter])
        cov_ok = np.array([p["covered"] > 0.5 for p in scatter])
        ax2.scatter(
            pbe_x[cov_ok],
            exp_y[cov_ok],
            s=14,
            alpha=0.45,
            color="#64748b",
            label="Covered (95% conformal)",
        )
        ax2.scatter(
            pbe_x[~cov_ok],
            exp_y[~cov_ok],
            s=26,
            alpha=0.90,
            color="#1e293b",
            marker="x",
            linewidths=1.2,
            label="Outside interval",
        )
        # Plot average calibrated lower/upper envelope binned by predicted DFT-PBE gap.
        order = np.argsort(pbe_x)
        xs_s = pbe_x[order]
        lo_s = np.array([p["low"] for p in scatter])[order]
        hi_s = np.array([p["high"] for p in scatter])[order]
        cal_s = np.array([p["cal_exp_mu"] for p in scatter])[order]
        bins = np.linspace(0, max(float(np.max(xs_s)), 1.0), 14)
        bx, bcal, blo, bhi = [], [], [], []
        for b0, b1 in zip(bins[:-1], bins[1:], strict=True):
            m = (xs_s >= b0) & (xs_s < b1)
            if np.any(m):
                bx.append(float(np.mean(xs_s[m])))
                bcal.append(float(np.mean(cal_s[m])))
                blo.append(float(np.mean(lo_s[m])))
                bhi.append(float(np.mean(hi_s[m])))
        if bx:
            ax2.plot(bx, bcal, color="#1d4ed8", linewidth=2.0, label="Two-Regime Affine μ")
            ax2.fill_between(bx, blo, bhi, color="#93c5fd", alpha=0.28, label="95% Conformal Band")
    ax2.set_xlabel("GNN Predicted DFT-PBE Gap (eV)")
    ax2.set_ylabel("Foundry-ML Experimental Gap (eV)")
    ax2.set_title("(b) Cross-Fidelity Calibration (DFT-PBE → Exp)")
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(linestyle="--", alpha=0.35)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = figures_dir / f"fig2_conformal_coverage.{ext}"
        fig.savefig(out, bbox_inches="tight")
        written.append(out)
    plt.close(fig)

    # Figure 3: Closed-Loop Pass@1 vs Pass@2 Extraction Recovery
    cl = suite["closed_loop"]
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    cl_modes = [
        ("clean", "Clean"),
        ("dropped_si_prefix", "SI Prefix Drop"),
        ("fidelity_omission", "Fidelity Mismatch"),
        ("row_swap", "Row Swap"),
        ("stoich_ocr", "Stoich OCR"),
    ]
    present = [(k, lbl) for k, lbl in cl_modes if k in cl["per_mode"]]
    x3 = np.arange(len(present))
    w3 = 0.34
    p1 = [cl["per_mode"][k]["pass1_acc"] for k, _ in present]
    p2 = [cl["per_mode"][k]["pass2_acc"] for k, _ in present]
    b1 = ax.bar(x3 - w3 / 2, p1, w3, label="Pass@1 (Unverified)", color="#94a3b8")
    b2 = ax.bar(x3 + w3 / 2, p2, w3, label="Pass@2 (+ MatGraphVerify Loop)", color="#1d4ed8")
    for b, v in zip(b1, p1, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.015,
            f"{v * 100:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for b, v in zip(b2, p2, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.015,
            f"{v * 100:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(x3)
    ax.set_xticklabels([lbl for _, lbl in present])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Extraction Exact-Match Accuracy")
    ax.set_title(
        f"Closed-Loop Self-Correction Uplift: "
        f"{cl['pass_at_1_accuracy'] * 100:.1f}% → {cl['pass_at_2_accuracy'] * 100:.1f}% "
        f"(n={cl['n_snippets']})",
        pad=24,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = figures_dir / f"fig3_closed_loop_recovery.{ext}"
        fig.savefig(out, bbox_inches="tight")
        written.append(out)
    plt.close(fig)

    return written


def _combined_rate(per_type: dict[str, Any], keys: tuple[str, ...]) -> float:
    cnt = sum(int(per_type.get(k, {}).get("count", 0)) for k in keys)
    flg = sum(int(per_type.get(k, {}).get("flagged", 0)) for k in keys)
    return float(flg / cnt) if cnt > 0 else 0.0


def _save_fig4(fig: Any, figures_dir: Path) -> list[Path]:
    fig.tight_layout()
    written: list[Path] = []
    for ext in ("png", "pdf"):
        out = figures_dir / f"fig4_real_and_llm_judge.{ext}"
        fig.savefig(out, bbox_inches="tight")
        written.append(out)
    plt.close(fig)
    return written


def _generate_multi_vendor_judge_figure(
    v1_judge_report: dict[str, Any],
    real_judge_report: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    """Render Figure 4 across Google, OpenAI, and Anthropic LLM judges vs. MatGraphVerify."""
    plt.rcParams["hatch.linewidth"] = 0.55
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    v1_by_name = {row["verifier"]: row for row in v1_judge_report["comparison"]}
    real_by_name = {row["verifier"]: row for row in real_judge_report["comparison"]}

    # Strictly 2 hues (steel blue + neutral slate grays) differentiated by hatch & shade.
    v1_specs = [
        ("MatGraphVerify", "MatGraphVerify (3.7 ms, $0)", "#1d4ed8", ""),
        ("gemini-3.5-flash-lite", "Gemini 3.5-lite (836 ms)", "#cbd5e1", ""),
        ("gemini-3.8-flash", "Gemini 3.8-flash (5.1 s)", "#94a3b8", "///"),
        ("gpt-6-luna", "GPT-6 Luna (4.3 s)", "#cbd5e1", "..."),
        ("claude-haiku-5-5", "Claude Haiku 5.5 (3.1 s)", "#64748b", "xxx"),
    ]
    v1_active = [(k, lbl, col, h) for k, lbl, col, h in v1_specs if k in v1_by_name]

    x1 = np.arange(3)
    w1 = 0.80 / max(len(v1_active), 1)
    offset1 = (len(v1_active) - 1) / 2.0
    for idx, (key, label, color, hatch) in enumerate(v1_active):
        row = v1_by_name[key]
        vals = [
            float(row["auroc"]),
            float(row["recall"]),
            _combined_rate(row.get("per_type", {}), ("row_swap_error",)),
        ]
        bars = ax1.bar(
            x1 + (idx - offset1) * w1,
            vals,
            w1,
            label=label,
            color=color,
            hatch=hatch,
            edgecolor="#1e293b",
            linewidth=0.65,
        )
        for b, v in zip(bars, vals, strict=True):
            lbl_txt = f"{v:.3f}".lstrip("0") if v < 1.0 else "1.00"
            ax1.text(
                b.get_x() + b.get_width() / 2,
                v + 0.015,
                lbl_txt,
                ha="center",
                va="bottom",
                fontsize=6.0,
            )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["AUROC", "Overall Recall", "Row-Swap Recall"])
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Score")
    ax1.set_title("(a) MatPhysBench v1 (n=720) Across Labs", pad=58)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, fontsize=7.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    real_specs = [
        ("MatGraphVerify", "MatGraphVerify (2.0 ms, $0)", "#1d4ed8", ""),
        ("gemini-3.5-flash-lite", "Gemini 3.5-lite", "#cbd5e1", ""),
        ("gemini-3.8-flash", "Gemini 3.8-flash", "#94a3b8", "///"),
        ("gpt-6-luna", "GPT-6 Luna", "#cbd5e1", "..."),
        ("claude-sonnet-5-6", "Claude Sonnet 5.6", "#64748b", "xxx"),
    ]
    real_active = [(k, lbl, col, h) for k, lbl, col, h in real_specs if k in real_by_name]
    real_groups = [
        ("Formula OCR\n(n=5)", ("formula_ocr",)),
        ("Symbolic\n(n=4)", ("symbolic_formula",)),
        ("Method Label\n(n=2)", ("fidelity_mismatch",)),
        ("Non-Target\n(n=31)", ("non_target_property", "total_or_cohesive_energy")),
    ]
    x2 = np.arange(len(real_groups))
    w2 = 0.80 / max(len(real_active), 1)
    offset2 = (len(real_active) - 1) / 2.0
    for idx, (key, label, color, hatch) in enumerate(real_active):
        pt = real_by_name[key].get("per_type", {})
        rates = [_combined_rate(pt, ks) * 100.0 for _, ks in real_groups]
        bars = ax2.bar(
            x2 + (idx - offset2) * w2,
            rates,
            w2,
            label=label,
            color=color,
            hatch=hatch,
            edgecolor="#1e293b",
            linewidth=0.65,
        )
        for b, v in zip(bars, rates, strict=True):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                v + 1.5,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([g[0] for g in real_groups])
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Error Recall (%)")
    ax2.set_title("(b) MatPhysBench-Real (n=154) Error-Category Recall", pad=58)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, fontsize=7.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    return _save_fig4(fig, figures_dir)


def generate_real_and_judge_figure(
    v1_judge_report: dict[str, Any],
    real_judge_report: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    """Render Figure 4 comparing LLM-as-judge baselines and MatGraphVerify on v1 and Real."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.0,
            "figure.dpi": 300,
        }
    )

    if "comparison" in v1_judge_report and "comparison" in real_judge_report:
        return _generate_multi_vendor_judge_figure(v1_judge_report, real_judge_report, figures_dir)

    mgv_v1 = v1_judge_report["matgraphverify_comparison"]
    mgv_real = real_judge_report["matgraphverify_comparison"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    metric_keys = ["auroc", "auprc", "f1", "recall"]
    metric_labels = ["AUROC", "AUPRC", "F1", "Recall"]
    series = [
        ("Gemini Judge (v1)", v1_judge_report, "#94a3b8"),
        ("MatGraphVerify (v1)", mgv_v1, "#1d4ed8"),
        ("Gemini Judge (Real)", real_judge_report, "#f59e0b"),
        ("MatGraphVerify (Real)", mgv_real, "#059669"),
    ]
    x = np.arange(len(metric_keys))
    width = 0.2
    for idx, (label, data, color) in enumerate(series):
        vals = [float(data[k]) for k in metric_keys]
        bars = ax1.bar(x + (idx - 1.5) * width, vals, width, label=label, color=color)
        for b, v in zip(bars, vals, strict=True):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_labels)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Score")
    ax1.set_title("(a) Overall Detection: v1 (n=720) vs. Real (n=154)", pad=34)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    groups = [
        (
            "Row Swap\n(v1, n=80)",
            v1_judge_report["per_type"],
            mgv_v1["per_type"],
            ("row_swap_error",),
        ),
        (
            "Fidelity\n(v1, n=80)",
            v1_judge_report["per_type"],
            mgv_v1["per_type"],
            ("fidelity_conflation",),
        ),
        (
            "Formula/Symb.\n(Real, n=9)",
            real_judge_report["per_type"],
            mgv_real["per_type"],
            ("formula_ocr", "symbolic_formula"),
        ),
        (
            "Non-Target\n(Real, n=31)",
            real_judge_report["per_type"],
            mgv_real["per_type"],
            ("non_target_property", "total_or_cohesive_energy"),
        ),
    ]
    x2 = np.arange(len(groups))
    w2 = 0.34
    llm_rates = [_combined_rate(lp, ks) for _, lp, _, ks in groups]
    mgv_rates = [_combined_rate(mp, ks) for _, _, mp, ks in groups]
    b_llm = ax2.bar(
        x2 - w2 / 2,
        llm_rates,
        w2,
        label="Gemini 3.5-flash-lite Judge",
        color="#94a3b8",
    )
    b_mgv = ax2.bar(
        x2 + w2 / 2,
        mgv_rates,
        w2,
        label="MatGraphVerify (GNN + Rules)",
        color="#1d4ed8",
    )
    for b, v in zip(b_llm, llm_rates, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + 0.015,
            f"{v * 100:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    for b, v in zip(b_mgv, mgv_rates, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + 0.015,
            f"{v * 100:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([g[0] for g in groups])
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Error Recall")
    ax2.set_title("(b) Key Error Categories (LLM-Judge vs. MatGraphVerify)", pad=34)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    return _save_fig4(fig, figures_dir)


def run_paper_suite(
    raw_dir: Path,
    checkpoint_dir: Path,
    report_dir: Path,
    figures_dir: Path,
    max_samples: int | None = None,
    epochs: int = 16,
    batch_size: int = 128,
    max_bench_clean: int = 400,
    seeds: tuple[int, ...] = (42,),
    reuse_checkpoints: bool = False,
    crabnet_epochs: int = 16,
) -> dict[str, Any]:
    """Run full-scale training, ablations, coverage verification, and closed-loop eval."""
    per_seed_runs: list[dict[str, Any]] = []
    per_seed_baselines: list[dict[str, Any]] = []
    primary_payload: dict[str, Any] | None = None

    for idx, seed in enumerate(seeds):
        seed_ckpt = checkpoint_dir if idx == 0 else checkpoint_dir.parent / f"checkpoint_seed{seed}"
        splits = prepare_data_splits(raw_dir=raw_dir, max_samples=max_samples, seed=seed)
        if reuse_checkpoints and (seed_ckpt / "calibrator.json").exists():
            verifier = MatGraphVerifier.from_checkpoint(seed_ckpt)
            cfg = json.loads((seed_ckpt / "calibrator.json").read_text(encoding="utf-8"))
            meta = cfg.get("metadata", {})
            summary = TrainingSummary(
                checkpoint_dir=Path("artifacts") / seed_ckpt.name
                if seed_ckpt.is_absolute()
                else seed_ckpt,
                n_train=int(meta.get("n_train", len(splits.train_samples))),
                n_cal=int(meta.get("n_cal", len(splits.cal_samples))),
                n_test=int(meta.get("n_test", len(splits.test_samples))),
                train_loss_final=float(meta.get("train_loss_final", 0.0)),
                cal_mae=dict(meta.get("cal_mae", {})),
                conformal_summary=dict(cfg.get("calibrator", {})),
            )
            test_samples, test_exp = splits.test_samples, splits.test_exp
        else:
            summary, test_samples, test_exp = train_and_calibrate(
                raw_dir=raw_dir,
                checkpoint_dir=seed_ckpt,
                max_samples=max_samples,
                epochs=epochs,
                batch_size=batch_size,
                seed=seed,
            )
            verifier = MatGraphVerifier.from_checkpoint(seed_ckpt)

        cases = build_matphysbench_v1(
            test_samples,
            test_exp,
            max_clean=max_bench_clean,
            seed=seed,
        )
        ablation = evaluate_matphysbench(cases, verifier)
        per_seed_runs.append(ablation)

        formula_baseline_res = evaluate_formula_only_baselines(
            train_samples=splits.train_samples,
            cal_samples=splits.cal_samples,
            test_samples=splits.test_samples,
            cal_exp=splits.cal_exp,
            cases=cases,
            gnn_model=verifier.model,  # type: ignore[arg-type]
            seed=seed,
            crabnet_epochs=crabnet_epochs,
        )
        per_seed_baselines.append(formula_baseline_res)

        if idx == 0:
            modality = evaluate_modality_ablation(cases, verifier)
            coverage = evaluate_conformal_coverage(
                model=verifier.model,  # type: ignore[arg-type]
                cal_samples=splits.cal_samples,
                test_samples=splits.test_samples,
                cal_exp=splits.cal_exp,
                test_exp=splits.test_exp,
            )
            snippets = build_literature_snippets(
                splits.test_samples,
                splits.test_exp,
                n_clean=80,
                n_noisy=160,
                seed=seed,
            )
            closed_loop = run_closed_loop_benchmark(snippets, verifier)
            ridge_baseline = evaluate_composition_ridge_baseline(
                train_samples=splits.train_samples,
                cal_samples=splits.cal_samples,
                test_samples=splits.test_samples,
                cases=cases,
                model=verifier.model,  # type: ignore[arg-type]
            )
            operating_points = evaluate_operating_points(
                cases=cases,
                verifier=verifier,
                model=verifier.model,  # type: ignore[arg-type]
                cal_samples=splits.cal_samples,
                cal_exp=splits.cal_exp,
            )

            save_benchmark_cases(cases, report_dir / "matphysbench_v1.jsonl")
            ui_report = {
                "training": {
                    **asdict(summary),
                    "checkpoint_dir": str(summary.checkpoint_dir),
                },
                "benchmark": ablation,
            }
            report_dir.mkdir(parents=True, exist_ok=True)
            (report_dir / "matphysbench_v1_results.json").write_text(
                json.dumps(ui_report, indent=2),
                encoding="utf-8",
            )
            primary_payload = {
                "seeds": list(seeds),
                "primary_training": ui_report["training"],
                "primary_ablation": ablation,
                "modality_ablation": modality,
                "conformal_coverage": coverage,
                "closed_loop": closed_loop,
                "ridge_baseline": ridge_baseline,
                "formula_baselines": formula_baseline_res,
                "operating_points": operating_points,
            }

    assert primary_payload is not None
    primary_payload["multi_seed_summary"] = _aggregate_seed_metrics(per_seed_runs)
    primary_payload["formula_baselines_per_seed"] = per_seed_baselines
    primary_payload["formula_baselines_summary"] = _aggregate_formula_baseline_runs(
        per_seed_baselines
    )
    out_path = report_dir / "paper_suite_results.json"
    out_path.write_text(json.dumps(primary_payload, indent=2), encoding="utf-8")
    generate_paper_figures(primary_payload, figures_dir)
    return primary_payload
