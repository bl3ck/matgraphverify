"""MatPhysBench v1 evaluation suite and ablation harness."""

from __future__ import annotations

import contextlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pymatgen.core import Composition
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from matgraphverify.chemistry import resolve_and_validate_chemistry
from matgraphverify.datasets import ExpBandGapSample, JarvisSample
from matgraphverify.gnn import CrystalPlausibilityGNN, FidelityConformalCalibrator
from matgraphverify.graph import (
    GraphData,
    collate_graphs,
    composition_to_graph,
    element_features,
    structure_to_graph,
)
from matgraphverify.schemas import ExtractedRecord, MethodFidelity, PropertyType
from matgraphverify.units import CANONICAL_UNITS, normalize_property_value
from matgraphverify.verifier import MatGraphVerifier


@dataclass
class BenchmarkCase:
    """Single labeled record in MatPhysBench."""

    record: ExtractedRecord
    is_corrupted: bool
    # clean | unit_scale_error | row_swap_error | stoichiometry_error | fidelity_conflation
    corruption_type: str
    ground_truth_value: float
    ground_truth_unit: str


def _make_clean_jarvis_record(
    sample: JarvisSample,
    prop: PropertyType,
    record_id: str,
    include_structure: bool = True,
) -> ExtractedRecord:
    val = sample.targets[prop]
    return ExtractedRecord(
        record_id=record_id,
        material_name=sample.formula,
        formula=sample.reduced_formula,
        structure_dict=sample.structure.as_dict() if include_structure else None,
        space_group=sample.spg_symbol,
        property_type=prop,
        value=float(val),
        unit=CANONICAL_UNITS[prop],
        method_fidelity=MethodFidelity.DFT_PBE,
        source_doi=f"nist-jarvis:{sample.jid}",
    )


def build_matphysbench_v1(
    test_samples: list[JarvisSample],
    test_exp: list[ExpBandGapSample],
    max_clean: int = 240,
    seed: int = 42,
) -> list[BenchmarkCase]:
    """Construct a balanced MatPhysBench v1 dataset from held-out NIST & Foundry records."""
    rng = random.Random(seed)
    cases: list[BenchmarkCase] = []
    props = list(PropertyType)
    per_prop = max(1, max_clean // (len(props) + (1 if test_exp else 0)))

    # Index test_samples by property for row-swap pairing.
    by_prop: dict[PropertyType, list[JarvisSample]] = {p: [] for p in props}
    for s in test_samples:
        for p in s.targets:
            by_prop[p].append(s)

    clean_pool: list[tuple[JarvisSample, PropertyType, ExtractedRecord]] = []
    for prop in props:
        candidates = list(by_prop[prop])
        rng.shuffle(candidates)
        for idx, s in enumerate(candidates[:per_prop]):
            # Mix 80% structure-resolved and 20% formula-only records.
            rec = _make_clean_jarvis_record(
                s,
                prop,
                record_id=f"clean-{prop.value}-{idx}",
                include_structure=(idx % 5 != 0),
            )
            cases.append(
                BenchmarkCase(
                    record=rec,
                    is_corrupted=False,
                    corruption_type="clean",
                    ground_truth_value=float(s.targets[prop]),
                    ground_truth_unit=CANONICAL_UNITS[prop],
                )
            )
            clean_pool.append((s, prop, rec))

    # Add held-out experimental band gap cases.
    test_by_formula = {s.reduced_formula: s for s in test_samples}
    exp_candidates = list(test_exp)
    rng.shuffle(exp_candidates)
    for idx, exp in enumerate(exp_candidates[:per_prop]):
        matched = test_by_formula.get(exp.reduced_formula)
        rec = ExtractedRecord(
            record_id=f"clean-exp-gap-{idx}",
            material_name=exp.composition_str,
            formula=exp.reduced_formula,
            structure_dict=matched.structure.as_dict() if matched else None,
            property_type=PropertyType.BAND_GAP,
            value=float(exp.exp_gap),
            unit="eV",
            method_fidelity=MethodFidelity.EXPERIMENTAL,
            source_doi=f"foundry-ml:{exp.sample_id}",
        )
        cases.append(
            BenchmarkCase(
                record=rec,
                is_corrupted=False,
                corruption_type="clean",
                ground_truth_value=float(exp.exp_gap),
                ground_truth_unit="eV",
            )
        )

    # Generate balanced corrupted records across the 4 failure modes.
    rng.shuffle(clean_pool)
    quarter = max(1, len(clean_pool) // 4)

    # 1) Unit-scale & unit-dimension errors.
    for idx, (s, prop, rec) in enumerate(clean_pool[:quarter]):
        true_val = float(s.targets[prop])
        if prop in (PropertyType.BAND_GAP, PropertyType.FORMATION_ENERGY):
            bad_val = true_val * 1000.0 if abs(true_val) > 0.05 else 1500.0
            bad_unit = "eV" if prop == PropertyType.BAND_GAP else "eV/atom"
        elif prop == PropertyType.BULK_MODULUS:
            bad_val = true_val * 1000.0
            bad_unit = "GPa"
        else:
            bad_val = true_val * 1000.0
            bad_unit = "g/cm^3"
        if idx % 5 == 0:
            # Incompatible dimension (e.g., GPa for band gap or eV for density)
            bad_val = max(abs(true_val), 1.5)
            bad_unit = "GPa" if prop != PropertyType.BULK_MODULUS else "eV"
        corrupted = rec.model_copy(
            update={"record_id": f"corrupt-unit-{idx}", "value": bad_val, "unit": bad_unit}
        )
        cases.append(
            BenchmarkCase(
                record=corrupted,
                is_corrupted=True,
                corruption_type="unit_scale_error",
                ground_truth_value=true_val,
                ground_truth_unit=CANONICAL_UNITS[prop],
            )
        )

    # 2) Table row-swap errors (plausible standalone number/unit, wrong material!).
    min_delta = {
        PropertyType.BAND_GAP: 2.0,
        PropertyType.FORMATION_ENERGY: 1.5,
        PropertyType.BULK_MODULUS: 90.0,
        PropertyType.DENSITY: 3.5,
    }
    for idx, (s, prop, rec) in enumerate(clean_pool[quarter : 2 * quarter]):
        true_val = float(s.targets[prop])
        pool = by_prop[prop]
        far_candidates = [
            other.targets[prop]
            for other in pool
            if abs(other.targets[prop] - true_val) >= min_delta[prop]
        ]
        if not far_candidates:
            continue
        swapped_val = float(rng.choice(far_candidates))
        corrupted = rec.model_copy(
            update={"record_id": f"corrupt-swap-{idx}", "value": swapped_val}
        )
        cases.append(
            BenchmarkCase(
                record=corrupted,
                is_corrupted=True,
                corruption_type="row_swap_error",
                ground_truth_value=true_val,
                ground_truth_unit=CANONICAL_UNITS[prop],
            )
        )

    # 3) Stoichiometric & chemical-validity errors.
    for idx, (s, prop, rec) in enumerate(clean_pool[2 * quarter : 3 * quarter]):
        true_val = float(s.targets[prop])
        mode = idx % 3
        if mode == 0 and rec.structure_dict is not None:
            # Formula-structure mismatch (table row formula swapped with structure)
            bad_formula = "LiFePO4" if s.reduced_formula != "LiFePO4" else "SiO2"
            corrupted = rec.model_copy(
                update={"record_id": f"corrupt-stoich-{idx}", "formula": bad_formula}
            )
        elif mode == 1:
            # Non-existent element / unparsable formula
            corrupted = rec.model_copy(
                update={
                    "record_id": f"corrupt-stoich-{idx}",
                    "formula": f"Xx2{s.reduced_formula}",
                    "structure_dict": None,
                }
            )
        else:
            # Invalid SMILES
            corrupted = rec.model_copy(
                update={
                    "record_id": f"corrupt-stoich-{idx}",
                    "smiles": "C1(C)(C)(C)(C)(C)C",
                    "structure_dict": None,
                }
            )
        cases.append(
            BenchmarkCase(
                record=corrupted,
                is_corrupted=True,
                corruption_type="stoichiometry_error",
                ground_truth_value=true_val,
                ground_truth_unit=CANONICAL_UNITS[prop],
            )
        )

    # 4) Method-fidelity conflation (e.g., severe DFT-PBE underestimation vs experimental gap).
    exp_high = [e for e in test_exp if e.exp_gap >= 3.0]
    pbe_low = [s for s in by_prop[PropertyType.BAND_GAP] if s.targets[PropertyType.BAND_GAP] <= 0.3]
    for idx in range(min(quarter, max(len(exp_high), len(pbe_low)))):
        if idx % 2 == 0 and exp_high:
            e = exp_high[idx % len(exp_high)]
            matched = test_by_formula.get(e.reduced_formula)
            # True experimental gap is large (>=3.0 eV), but LLM extracted ~0.1 eV as
            # experimental (or large experimental gap mislabeled as DFT_PBE).
            bad_val = 0.05 if matched is None else min(0.2, matched.targets[PropertyType.BAND_GAP])
            corrupted = ExtractedRecord(
                record_id=f"corrupt-fidelity-{idx}",
                material_name=e.composition_str,
                formula=e.reduced_formula,
                structure_dict=matched.structure.as_dict() if matched else None,
                property_type=PropertyType.BAND_GAP,
                value=float(bad_val),
                unit="eV",
                method_fidelity=MethodFidelity.EXPERIMENTAL,
                source_doi=f"foundry-ml:{e.sample_id}",
            )
            cases.append(
                BenchmarkCase(
                    record=corrupted,
                    is_corrupted=True,
                    corruption_type="fidelity_conflation",
                    ground_truth_value=float(e.exp_gap),
                    ground_truth_unit="eV",
                )
            )
        elif pbe_low:
            s = pbe_low[idx % len(pbe_low)]
            # Small-gap DFT crystal (~0.0-0.3 eV) misattributed with a huge 5.5 eV gap.
            corrupted = ExtractedRecord(
                record_id=f"corrupt-fidelity-{idx}",
                material_name=s.formula,
                formula=s.reduced_formula,
                structure_dict=s.structure.as_dict(),
                property_type=PropertyType.BAND_GAP,
                value=5.5,
                unit="eV",
                method_fidelity=MethodFidelity.DFT_PBE,
                source_doi=f"nist-jarvis:{s.jid}",
            )
            cases.append(
                BenchmarkCase(
                    record=corrupted,
                    is_corrupted=True,
                    corruption_type="fidelity_conflation",
                    ground_truth_value=float(s.targets[PropertyType.BAND_GAP]),
                    ground_truth_unit="eV",
                )
            )

    return cases


def compute_detection_metrics(
    cases: list[BenchmarkCase],
    is_plausible_flags: list[bool],
    anomaly_scores: list[float],
) -> dict[str, Any]:
    """Compute binary anomaly-detection and per-corruption metrics on ``BenchmarkCase`` items."""
    y_true = np.array([1 if c.is_corrupted else 0 for c in cases], dtype=np.int64)
    y_pred = np.array([0 if flag else 1 for flag in is_plausible_flags], dtype=np.int64)
    scores = np.array(anomaly_scores, dtype=np.float64)

    clean_mask = y_true == 0
    corrupt_mask = y_true == 1
    fpr = float(np.mean(y_pred[clean_mask] == 1)) if np.any(clean_mask) else 0.0
    far = float(np.mean(y_pred[corrupt_mask] == 0)) if np.any(corrupt_mask) else 0.0
    recall = float(np.mean(y_pred[corrupt_mask] == 1)) if np.any(corrupt_mask) else 0.0
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

    per_type: dict[str, dict[str, Any]] = {}
    for ctype in sorted({c.corruption_type for c in cases}):
        idxs = [i for i, c in enumerate(cases) if c.corruption_type == ctype]
        flagged = sum(1 for i in idxs if not is_plausible_flags[i])
        per_type[ctype] = {
            "count": len(idxs),
            "flagged": flagged,
            "rate": float(flagged / max(len(idxs), 1)),
        }

    auroc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else 0.5
    auprc = float(average_precision_score(y_true, scores)) if len(np.unique(y_true)) > 1 else 0.5
    return {
        "n_cases": len(cases),
        "n_clean": int(np.sum(clean_mask)),
        "n_corrupted": int(np.sum(corrupt_mask)),
        "auroc": auroc,
        "auprc": auprc,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": precision,
        "recall": recall,
        "false_positive_rate": fpr,
        "false_acceptance_rate": far,
        "per_type": per_type,
    }


def _score_config(
    cases: list[BenchmarkCase],
    verifier: MatGraphVerifier,
    use_rules: bool,
    use_gnn: bool,
) -> dict[str, Any]:
    results = [verifier.verify(c.record, use_rules=use_rules, use_gnn=use_gnn) for c in cases]
    metrics = compute_detection_metrics(
        cases,
        is_plausible_flags=[r.is_plausible for r in results],
        anomaly_scores=[r.anomaly_score for r in results],
    )

    # Closed-loop recovery check: count how many corrupted records produced actionable feedback
    # and pass verification once ground truth is restored.
    recovered = 0
    for case, res in zip(cases, results, strict=True):
        if case.is_corrupted and not res.is_plausible and res.feedback_prompt:
            updates: dict[str, Any] = {
                "value": case.ground_truth_value,
                "unit": case.ground_truth_unit,
            }
            if case.corruption_type == "stoichiometry_error":
                updates["smiles"] = None
                with contextlib.suppress(Exception):
                    updates["formula"] = Composition(case.record.material_name).reduced_formula
            fixed_record = case.record.model_copy(update=updates)
            re_res = verifier.verify(fixed_record, use_rules=use_rules, use_gnn=use_gnn)
            if re_res.is_plausible:
                recovered += 1

    metrics["closed_loop_recovery_rate"] = float(recovered / max(metrics["n_corrupted"], 1))
    return metrics


def evaluate_matphysbench(
    cases: list[BenchmarkCase],
    verifier: MatGraphVerifier,
) -> dict[str, Any]:
    """Run 3-way ablation on MatPhysBench v1: RulesOnly, GNNOnly, and MatGraphVerify."""
    return {
        "rules_only": _score_config(cases, verifier, use_rules=True, use_gnn=False),
        "gnn_only": _score_config(cases, verifier, use_rules=False, use_gnn=True),
        "matgraphverify": _score_config(cases, verifier, use_rules=True, use_gnn=True),
    }


def evaluate_modality_ablation(
    cases: list[BenchmarkCase],
    verifier: MatGraphVerifier,
) -> dict[str, Any]:
    """Compare full crystal+formula verification vs formula-only verification."""
    formula_only_cases = [
        BenchmarkCase(
            record=c.record.model_copy(update={"structure_dict": None, "structure_cif": None}),
            is_corrupted=c.is_corrupted,
            corruption_type=c.corruption_type,
            ground_truth_value=c.ground_truth_value,
            ground_truth_unit=c.ground_truth_unit,
        )
        for c in cases
    ]
    return {
        "with_3d_structure": _score_config(cases, verifier, use_rules=True, use_gnn=True),
        "formula_only": _score_config(formula_only_cases, verifier, use_rules=True, use_gnn=True),
    }


def _batch_predict_np(
    model: CrystalPlausibilityGNN,
    graphs: list[GraphData],
    batch_size: int = 128,
) -> dict[PropertyType, tuple[np.ndarray, np.ndarray]]:
    model.eval()
    means: dict[PropertyType, list[np.ndarray]] = {p: [] for p in model.properties}
    sigmas: dict[PropertyType, list[np.ndarray]] = {p: [] for p in model.properties}
    with torch.no_grad():
        for start in range(0, len(graphs), batch_size):
            batch = collate_graphs(graphs[start : start + batch_size])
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


def evaluate_conformal_coverage(
    model: CrystalPlausibilityGNN,
    cal_samples: list[JarvisSample],
    test_samples: list[JarvisSample],
    cal_exp: list[ExpBandGapSample],
    test_exp: list[ExpBandGapSample],
    alphas: tuple[float, ...] = (0.20, 0.10, 0.05),
) -> dict[str, Any]:
    """Measure empirical vs nominal coverage across multiple conformal alpha levels."""
    cal_graphs = [structure_to_graph(s.structure) for s in cal_samples]
    test_graphs = [structure_to_graph(s.structure) for s in test_samples]
    cal_preds = _batch_predict_np(model, cal_graphs)
    test_preds = _batch_predict_np(model, test_graphs)

    cal_map = {s.reduced_formula: s for s in cal_samples}
    test_map = {s.reduced_formula: s for s in test_samples}

    cal_exp_graphs = [
        structure_to_graph(cal_map[e.reduced_formula].structure)
        if e.reduced_formula in cal_map
        else composition_to_graph(Composition(e.composition_str))
        for e in cal_exp
    ]
    test_exp_graphs = [
        structure_to_graph(test_map[e.reduced_formula].structure)
        if e.reduced_formula in test_map
        else composition_to_graph(Composition(e.composition_str))
        for e in test_exp
    ]
    cal_exp_preds = (
        _batch_predict_np(model, cal_exp_graphs)[PropertyType.BAND_GAP]
        if cal_exp
        else (np.array([]), np.array([]))
    )
    test_exp_preds = (
        _batch_predict_np(model, test_exp_graphs)[PropertyType.BAND_GAP]
        if test_exp
        else (np.array([]), np.array([]))
    )

    curves: dict[str, list[dict[str, Any]]] = {p.value: [] for p in PropertyType}
    curves["band_gap:experimental"] = []

    for alpha in alphas:
        cal = FidelityConformalCalibrator()
        for prop in PropertyType:
            c_idx = [i for i, s in enumerate(cal_samples) if prop in s.targets]
            t_idx = [i for i, s in enumerate(test_samples) if prop in s.targets]
            if not c_idx or not t_idx:
                continue
            y_cal = np.array([cal_samples[i].targets[prop] for i in c_idx], dtype=np.float32)
            cal.fit_group(
                prop,
                MethodFidelity.DFT_PBE,
                y_cal,
                cal_preds[prop][0][c_idx],
                cal_preds[prop][1][c_idx],
                alpha=alpha,
            )
            covered, widths = [], []
            for ti in t_idx:
                _, _, (lo, hi), _, ok = cal.evaluate(
                    prop,
                    MethodFidelity.DFT_PBE,
                    float(test_samples[ti].targets[prop]),
                    float(test_preds[prop][0][ti]),
                    float(test_preds[prop][1][ti]),
                )
                covered.append(1.0 if ok else 0.0)
                widths.append(hi - lo)
            curves[prop.value].append(
                {
                    "alpha": alpha,
                    "nominal": 1.0 - alpha,
                    "empirical_coverage": float(np.mean(covered)),
                    "mean_width": float(np.mean(widths)),
                    "n_test": len(t_idx),
                }
            )

        if len(cal_exp) >= 20 and len(test_exp) > 0:
            y_cexp = np.array([e.exp_gap for e in cal_exp], dtype=np.float32)
            cal.fit_group(
                PropertyType.BAND_GAP,
                MethodFidelity.EXPERIMENTAL,
                y_cexp,
                cal_exp_preds[0],
                cal_exp_preds[1],
                alpha=alpha,
                fit_affine=True,
                min_sigma=0.20,
                split_threshold=0.25,
            )
            covered_e, widths_e = [], []
            for ei, e in enumerate(test_exp):
                _, _, (lo, hi), _, ok = cal.evaluate(
                    PropertyType.BAND_GAP,
                    MethodFidelity.EXPERIMENTAL,
                    float(e.exp_gap),
                    float(test_exp_preds[0][ei]),
                    float(test_exp_preds[1][ei]),
                )
                covered_e.append(1.0 if ok else 0.0)
                widths_e.append(hi - lo)
            curves["band_gap:experimental"].append(
                {
                    "alpha": alpha,
                    "nominal": 1.0 - alpha,
                    "empirical_coverage": float(np.mean(covered_e)),
                    "mean_width": float(np.mean(widths_e)),
                    "n_test": len(test_exp),
                }
            )

    exp_scatter: list[dict[str, float]] = []
    if len(cal_exp) >= 20 and len(test_exp) > 0:
        cal_05 = FidelityConformalCalibrator()
        y_cexp = np.array([e.exp_gap for e in cal_exp], dtype=np.float32)
        cal_05.fit_group(
            PropertyType.BAND_GAP,
            MethodFidelity.EXPERIMENTAL,
            y_cexp,
            cal_exp_preds[0],
            cal_exp_preds[1],
            alpha=0.05,
            fit_affine=True,
            min_sigma=0.20,
            split_threshold=0.25,
        )
        for ei, e in enumerate(test_exp):
            pred_c, _, (lo, hi), _, ok = cal_05.evaluate(
                PropertyType.BAND_GAP,
                MethodFidelity.EXPERIMENTAL,
                float(e.exp_gap),
                float(test_exp_preds[0][ei]),
                float(test_exp_preds[1][ei]),
            )
            exp_scatter.append(
                {
                    "pbe_gnn_mu": float(test_exp_preds[0][ei]),
                    "cal_exp_mu": float(pred_c),
                    "true_exp_gap": float(e.exp_gap),
                    "low": float(lo),
                    "high": float(hi),
                    "covered": float(1.0 if ok else 0.0),
                }
            )

    return {"curves": curves, "exp_scatter": exp_scatter}


def _comp_descriptor(comp: Composition) -> np.ndarray:
    reduced = comp.reduced_composition
    elems = list(reduced.elements)
    if not elems:
        return np.zeros(22, dtype=np.float32)
    feats = np.array([element_features(el) for el in elems], dtype=np.float32)
    weights = np.array([reduced.get_atomic_fraction(el) for el in elems], dtype=np.float32)
    weights = weights / max(float(np.sum(weights)), 1e-8)
    mean = np.sum(feats * weights[:, None], axis=0)
    var = np.sum(((feats - mean[None, :]) ** 2) * weights[:, None], axis=0)
    return np.concatenate([mean, np.sqrt(np.maximum(var, 0.0))], axis=0)


def evaluate_composition_ridge_baseline(
    train_samples: list[JarvisSample],
    cal_samples: list[JarvisSample],
    test_samples: list[JarvisSample],
    cases: list[BenchmarkCase],
    model: CrystalPlausibilityGNN,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compare CrystalPlausibilityGNN against a standard Composition-Ridge baseline."""
    x_tr = np.vstack([_comp_descriptor(s.structure.composition) for s in train_samples])
    x_cal = np.vstack([_comp_descriptor(s.structure.composition) for s in cal_samples])
    x_te = np.vstack([_comp_descriptor(s.structure.composition) for s in test_samples])

    test_graphs = [structure_to_graph(s.structure) for s in test_samples]
    gnn_preds = _batch_predict_np(model, test_graphs)

    ridge_models: dict[PropertyType, Ridge] = {}
    ridge_stds: dict[PropertyType, float] = {}
    ridge_calibrator = FidelityConformalCalibrator()
    ridge_mae: dict[str, float] = {}
    gnn_mae: dict[str, float] = {}

    for prop in PropertyType:
        tr_idx = [i for i, s in enumerate(train_samples) if prop in s.targets]
        cal_idx = [i for i, s in enumerate(cal_samples) if prop in s.targets]
        te_idx = [i for i, s in enumerate(test_samples) if prop in s.targets]
        if not tr_idx or not cal_idx or not te_idx:
            continue
        reg = Ridge(alpha=1.0)
        reg.fit(x_tr[tr_idx], np.array([train_samples[i].targets[prop] for i in tr_idx]))
        ridge_models[prop] = reg

        cal_true = np.array([cal_samples[i].targets[prop] for i in cal_idx], dtype=np.float32)
        cal_hat = reg.predict(x_cal[cal_idx]).astype(np.float32)
        sigma_val = max(float(np.std(cal_true - cal_hat)), 0.1)
        ridge_stds[prop] = sigma_val
        cal_std = np.full_like(cal_hat, sigma_val)
        ridge_calibrator.fit_group(
            prop,
            MethodFidelity.DFT_PBE,
            cal_true,
            cal_hat,
            cal_std,
            alpha=alpha,
        )

        te_true = np.array([test_samples[i].targets[prop] for i in te_idx], dtype=np.float32)
        te_hat = reg.predict(x_te[te_idx]).astype(np.float32)
        ridge_mae[prop.value] = float(np.mean(np.abs(te_true - te_hat)))
        gnn_mae[prop.value] = float(np.mean(np.abs(te_true - gnn_preds[prop][0][te_idx])))

    def _score_ridge(with_rules: bool) -> dict[str, Any]:
        y_true = np.array([1 if c.is_corrupted else 0 for c in cases], dtype=np.int64)
        y_pred = np.zeros(len(cases), dtype=np.int64)
        scores = np.zeros(len(cases), dtype=np.float64)
        for i, c in enumerate(cases):
            rec = c.record
            norm = normalize_property_value(rec.property_type, rec.value, rec.unit)
            chem = resolve_and_validate_chemistry(rec, norm.canonical_value)
            has_rule_err = with_rules and (
                any(iss.severity.value == "error" for iss in norm.issues)
                or any(iss.severity.value == "error" for iss in chem.issues)
            )
            z = 0.0
            ml_err = False
            if (
                not has_rule_err
                and norm.canonical_value is not None
                and chem.composition is not None
                and rec.property_type in ridge_models
            ):
                desc = _comp_descriptor(chem.composition)[None, :]
                mu_r = float(ridge_models[rec.property_type].predict(desc)[0])
                _, _, _, z, ok = ridge_calibrator.evaluate(
                    rec.property_type,
                    rec.method_fidelity,
                    norm.canonical_value,
                    mu_r,
                    ridge_stds[rec.property_type],
                )
                ml_err = not ok
            y_pred[i] = 1 if (has_rule_err or ml_err) else 0
            scores[i] = (1000.0 + z) if has_rule_err else float(z)
        return {
            "auroc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else 0.5,
            "auprc": (
                float(average_precision_score(y_true, scores))
                if len(np.unique(y_true)) > 1
                else 0.5
            ),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "recall": float(np.mean(y_pred[y_true == 1] == 1)) if np.any(y_true == 1) else 0.0,
            "false_positive_rate": (
                float(np.mean(y_pred[y_true == 0] == 1)) if np.any(y_true == 0) else 0.0
            ),
            "false_acceptance_rate": (
                float(np.mean(y_pred[y_true == 1] == 0)) if np.any(y_true == 1) else 0.0
            ),
        }

    return {
        "test_mae": {"ridge": ridge_mae, "crystal_gnn": gnn_mae},
        "ridge_only": _score_ridge(with_rules=False),
        "ridge_plus_rules": _score_ridge(with_rules=True),
    }


def evaluate_operating_points(
    cases: list[BenchmarkCase],
    verifier: MatGraphVerifier,
    model: CrystalPlausibilityGNN,
    cal_samples: list[JarvisSample],
    cal_exp: list[ExpBandGapSample],
    alphas: tuple[float, ...] = (0.20, 0.10, 0.05, 0.01),
) -> list[dict[str, Any]]:
    """Measure FPR vs. Recall trade-off across strictness alpha operating points."""
    cal_graphs = [structure_to_graph(s.structure) for s in cal_samples]
    cal_preds = _batch_predict_np(model, cal_graphs)
    cal_map = {s.reduced_formula: s for s in cal_samples}
    cal_exp_graphs = [
        structure_to_graph(cal_map[e.reduced_formula].structure)
        if e.reduced_formula in cal_map
        else composition_to_graph(Composition(e.composition_str))
        for e in cal_exp
    ]
    cal_exp_preds = (
        _batch_predict_np(model, cal_exp_graphs)[PropertyType.BAND_GAP]
        if cal_exp
        else (np.array([]), np.array([]))
    )

    points: list[dict[str, Any]] = []
    for alpha in alphas:
        cal = FidelityConformalCalibrator()
        for prop in PropertyType:
            idx = [i for i, s in enumerate(cal_samples) if prop in s.targets]
            if not idx:
                continue
            y_cal = np.array([cal_samples[i].targets[prop] for i in idx], dtype=np.float32)
            cal.fit_group(
                prop,
                MethodFidelity.DFT_PBE,
                y_cal,
                cal_preds[prop][0][idx],
                cal_preds[prop][1][idx],
                alpha=alpha,
            )
        if len(cal_exp) >= 20:
            cal.fit_group(
                PropertyType.BAND_GAP,
                MethodFidelity.EXPERIMENTAL,
                np.array([e.exp_gap for e in cal_exp], dtype=np.float32),
                cal_exp_preds[0],
                cal_exp_preds[1],
                alpha=alpha,
                fit_affine=True,
                min_sigma=0.20,
                split_threshold=0.25,
            )
        v_alpha = MatGraphVerifier(model=model, calibrator=cal)
        scored = _score_config(cases, v_alpha, use_rules=True, use_gnn=True)
        points.append(
            {
                "alpha": alpha,
                "nominal": 1.0 - alpha,
                "false_positive_rate": scored["false_positive_rate"],
                "recall": scored["recall"],
                "precision": scored["precision"],
                "f1": scored["f1"],
                "false_acceptance_rate": scored["false_acceptance_rate"],
            }
        )
    return points


def save_benchmark_cases(cases: list[BenchmarkCase], output_path: Path) -> None:
    """Persist MatPhysBench cases as JSONL for reproducibility."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "record": c.record.model_dump(mode="json"),
                "is_corrupted": c.is_corrupted,
                "corruption_type": c.corruption_type,
                "ground_truth_value": c.ground_truth_value,
                "ground_truth_unit": c.ground_truth_unit,
            }
        )
        for c in cases
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_benchmark_cases(input_path: Path) -> list[BenchmarkCase]:
    """Load persisted MatPhysBench cases from a JSONL file."""
    cases: list[BenchmarkCase] = []
    for raw_line in input_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        cases.append(
            BenchmarkCase(
                record=ExtractedRecord.model_validate(item["record"]),
                is_corrupted=bool(item["is_corrupted"]),
                corruption_type=str(item["corruption_type"]),
                ground_truth_value=float(item["ground_truth_value"]),
                ground_truth_unit=str(item["ground_truth_unit"]),
            )
        )
    return cases
