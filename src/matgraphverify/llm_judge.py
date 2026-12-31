"""LLM-as-judge self-verification baseline evaluator for MatPhysBench and MatPhysBench-Real."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from matgraphverify.benchmark import BenchmarkCase, _score_config, compute_detection_metrics
from matgraphverify.schemas import ExtractedRecord
from matgraphverify.verifier import MatGraphVerifier

DEFAULT_MULTI_JUDGE_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.1-pro-preview",
    "gemini-4-neon",
    "gemma-4-31b-it",
)

# Approximate published token rates ($ per 1M tokens) for cost estimation.
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-flash-latest": (0.15, 0.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-3.1-pro": (2.00, 12.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-4-neon": (3.00, 15.00),
    "gemma-4-31b-it": (0.00, 0.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-opus-5-6": (4.00, 20.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-fable-5-2": (8.00, 40.00),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6.3-astra": (8.00, 40.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
    "o4-mini": (1.10, 4.40),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


def resolve_token_pricing(
    model: str,
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
) -> tuple[float, float]:
    """Return ``(input_usd_per_1m, output_usd_per_1m)`` pricing for a model name."""
    if input_cost_per_1m is not None and output_cost_per_1m is not None:
        return float(input_cost_per_1m), float(output_cost_per_1m)
    lower = model.lower()
    for prefix, rates in MODEL_PRICING_PER_1M_USD.items():
        if prefix in lower:
            in_rate = float(input_cost_per_1m) if input_cost_per_1m is not None else rates[0]
            out_rate = float(output_cost_per_1m) if output_cost_per_1m is not None else rates[1]
            return in_rate, out_rate
    return float(input_cost_per_1m or 0.0), float(output_cost_per_1m or 0.0)


def build_judge_prompt(record: ExtractedRecord, include_source_span: bool = False) -> str:
    """Format an extracted materials property record into an LLM plausibility audit prompt."""
    payload: dict[str, Any] = {
        "material_name": record.material_name,
        "formula": record.formula,
        "smiles": record.smiles,
        "property_type": record.property_type.value,
        "value": record.value,
        "unit": record.unit,
        "method_fidelity": record.method_fidelity.value,
    }
    if include_source_span and record.source_span:
        payload["source_span"] = record.source_span
    return (
        "You are a materials science data integrity verifier. Decide whether the following "
        "extracted property record is physically, chemically, and unit-wise plausible for the "
        "stated compound and method fidelity (checking for unit-scale errors such as meV vs eV or "
        "kg/m^3 vs g/cm^3, invalid stoichiometry, physically impossible values, DFT-PBE vs "
        "experimental band-gap mismatch, or misattributed values).\n"
        'Return strictly JSON: {"is_plausible": boolean, "anomaly_score": number_between_0_and_1, '
        '"suspected_issue": string, "reason": string}.\n'
        "Set anomaly_score near 1.0 when highly confident the record is corrupted/implausible, "
        "and near 0.0 when confident it is valid.\n\n"
        f"RECORD:\n{json.dumps(payload, indent=2)}"
    )


def _coerce_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "1", "yes", "y"}:
            return True
        if norm in {"false", "0", "no", "n"}:
            return False
    return default


def judge_single_record(
    extractor: Any,
    record: ExtractedRecord,
    *,
    include_source_span: bool = False,
) -> dict[str, Any]:
    """Query ``extractor`` for a single record's plausibility judgment with timing and usage."""
    prompt = build_judge_prompt(record, include_source_span=include_source_span)
    t0 = time.perf_counter()
    try:
        if hasattr(extractor, "_chat_json_with_meta"):
            raw, meta = extractor._chat_json_with_meta(prompt)
        else:
            raw = extractor._chat_json(prompt)
            meta = {}
        latency_ms = float(meta.get("latency_ms") or (time.perf_counter() - t0) * 1000.0)
        is_plausible = _coerce_bool(raw.get("is_plausible"), default=True)
        raw_score = raw.get("anomaly_score")
        parsed_score = float(raw_score) if raw_score is not None else float("nan")
        if not math.isfinite(parsed_score):
            anomaly_score = 0.15 if is_plausible else 0.85
        else:
            anomaly_score = float(min(1.0, max(0.0, parsed_score)))
        return {
            "is_plausible": is_plausible,
            "anomaly_score": anomaly_score,
            "suspected_issue": str(raw.get("suspected_issue", "")),
            "reason": str(raw.get("reason", "")),
            "latency_ms": latency_ms,
            "prompt_tokens": int(meta.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(meta.get("completion_tokens", 0) or 0),
            "error": None,
        }
    except Exception as exc:
        return {
            "is_plausible": True,
            "anomaly_score": 0.5,
            "suspected_issue": "judge_error",
            "reason": "",
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "error": str(exc),
        }


def evaluate_llm_judge(
    cases: list[BenchmarkCase],
    extractor: Any,
    *,
    include_source_span: bool = False,
    max_workers: int = 4,
    verifier_for_comparison: MatGraphVerifier | None = None,
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
) -> dict[str, Any]:
    """Benchmark an LLM-as-judge verifier on ``cases`` with latency, cost, and accuracy metrics."""
    if max_workers <= 1 or len(cases) <= 1:
        judgments = [
            judge_single_record(extractor, c.record, include_source_span=include_source_span)
            for c in cases
        ]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            judgments = list(
                pool.map(
                    lambda c: judge_single_record(
                        extractor, c.record, include_source_span=include_source_span
                    ),
                    cases,
                )
            )

    detection = compute_detection_metrics(
        cases,
        is_plausible_flags=[bool(j["is_plausible"]) for j in judgments],
        anomaly_scores=[float(j["anomaly_score"]) for j in judgments],
    )

    latencies = [j["latency_ms"] for j in judgments]
    prompt_tokens = sum(int(j["prompt_tokens"]) for j in judgments)
    completion_tokens = sum(int(j["completion_tokens"]) for j in judgments)
    n_errors = sum(1 for j in judgments if j["error"] is not None)
    model_name = getattr(extractor, "model", "unknown")
    in_rate, out_rate = resolve_token_pricing(model_name, input_cost_per_1m, output_cost_per_1m)
    est_cost = (prompt_tokens / 1_000_000.0) * in_rate + (
        completion_tokens / 1_000_000.0
    ) * out_rate
    n_cases = len(cases)

    result: dict[str, Any] = {
        "model": model_name,
        "provider": getattr(extractor, "provider", "custom"),
        "include_source_span": include_source_span,
        "n_errors": n_errors,
        "error_rate": float(n_errors / max(n_cases, 1)),
        **detection,
        "mean_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "estimated_cost_usd": est_cost,
        "cost_per_1k_usd": (est_cost / n_cases) * 1000.0 if n_cases else 0.0,
        "records": [
            {
                "record_id": c.record.record_id,
                "is_corrupted": c.is_corrupted,
                "corruption_type": c.corruption_type,
                "judge_plausible": j["is_plausible"],
                "judge_anomaly_score": j["anomaly_score"],
                "suspected_issue": j["suspected_issue"],
                "latency_ms": round(j["latency_ms"], 2),
                "error": j["error"],
            }
            for c, j in zip(cases, judgments, strict=True)
        ],
    }

    if verifier_for_comparison is not None:
        t_ver = time.perf_counter()
        mgv_metrics = _score_config(cases, verifier_for_comparison, use_rules=True, use_gnn=True)
        mgv_total_ms = (time.perf_counter() - t_ver) * 1000.0
        mgv_metrics["mean_latency_ms"] = mgv_total_ms / max(n_cases, 1)
        result["matgraphverify_comparison"] = mgv_metrics

    return result


def _safe_model_slug(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model).strip("_") or "model"


def _comparison_row_from_judge(
    report: dict[str, Any],
    *,
    mgv_latency_ms: float | None,
) -> dict[str, Any]:
    mean_ms = float(report.get("mean_latency_ms", 0.0) or 0.0)
    speedup = (mean_ms / mgv_latency_ms) if (mgv_latency_ms and mgv_latency_ms > 0) else None
    return {
        "verifier": report.get("model", "unknown"),
        "kind": "llm_judge",
        "model": report.get("model", "unknown"),
        "provider": report.get("provider", "custom"),
        "n_cases": report.get("n_cases", 0),
        "n_errors": report.get("n_errors", 0),
        "error_rate": report.get("error_rate", 0.0),
        "auroc": report.get("auroc", 0.0),
        "auprc": report.get("auprc", 0.0),
        "f1": report.get("f1", 0.0),
        "precision": report.get("precision", 0.0),
        "recall": report.get("recall", 0.0),
        "false_acceptance_rate": report.get("false_acceptance_rate", 0.0),
        "false_positive_rate": report.get("false_positive_rate", 0.0),
        "mean_latency_ms": mean_ms,
        "p95_latency_ms": float(report.get("p95_latency_ms", 0.0) or 0.0),
        "speedup_vs_matgraphverify": speedup,
        "cost_per_1k_usd": float(report.get("cost_per_1k_usd", 0.0) or 0.0),
        "estimated_cost_usd": float(report.get("estimated_cost_usd", 0.0) or 0.0),
        "total_prompt_tokens": int(report.get("total_prompt_tokens", 0) or 0),
        "total_completion_tokens": int(report.get("total_completion_tokens", 0) or 0),
        "per_type": report.get("per_type", {}),
    }


def evaluate_multi_llm_judges(
    cases: list[BenchmarkCase],
    extractor_factory: Callable[[str], Any],
    models: Sequence[str] = DEFAULT_MULTI_JUDGE_MODELS,
    *,
    include_source_span: bool = False,
    max_workers: int = 4,
    verifier_for_comparison: MatGraphVerifier | None = None,
    per_model_dir: Path | None = None,
    dataset_label: str = "custom",
    reuse_existing: bool = False,
) -> dict[str, Any]:
    """Benchmark multiple LLM judges head-to-head against ``MatGraphVerifier`` on ``cases``."""
    if not models:
        raise ValueError("models must contain at least one model identifier.")

    n_cases = len(cases)
    n_corrupted = sum(1 for c in cases if c.is_corrupted)
    n_clean = n_cases - n_corrupted

    mgv_metrics: dict[str, Any] | None = None
    mgv_latency_ms: float | None = None
    comparison: list[dict[str, Any]] = []

    if verifier_for_comparison is not None:
        t_ver = time.perf_counter()
        mgv_metrics = _score_config(cases, verifier_for_comparison, use_rules=True, use_gnn=True)
        mgv_total_ms = (time.perf_counter() - t_ver) * 1000.0
        mgv_latency_ms = mgv_total_ms / max(n_cases, 1)
        mgv_metrics["mean_latency_ms"] = mgv_latency_ms
        comparison.append(
            {
                "verifier": "MatGraphVerify",
                "kind": "neuro_symbolic",
                "model": "MatGraphVerify",
                "provider": "local",
                "n_cases": mgv_metrics.get("n_cases", n_cases),
                "n_errors": 0,
                "error_rate": 0.0,
                "auroc": mgv_metrics["auroc"],
                "auprc": mgv_metrics["auprc"],
                "f1": mgv_metrics["f1"],
                "precision": mgv_metrics["precision"],
                "recall": mgv_metrics["recall"],
                "false_acceptance_rate": mgv_metrics["false_acceptance_rate"],
                "false_positive_rate": mgv_metrics["false_positive_rate"],
                "mean_latency_ms": mgv_latency_ms,
                "p95_latency_ms": mgv_latency_ms,
                "speedup_vs_matgraphverify": 1.0,
                "cost_per_1k_usd": 0.0,
                "estimated_cost_usd": 0.0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "per_type": mgv_metrics.get("per_type", {}),
            }
        )

    model_summaries: dict[str, dict[str, Any]] = {}
    per_model_paths: dict[str, str] = {}
    if per_model_dir is not None:
        per_model_dir.mkdir(parents=True, exist_ok=True)

    for model_name in models:
        target_path = (
            per_model_dir / f"{dataset_label}_{_safe_model_slug(model_name)}.json"
            if per_model_dir is not None
            else None
        )
        report: dict[str, Any] | None = None
        if reuse_existing and target_path is not None and target_path.is_file():
            try:
                cached = json.loads(target_path.read_text(encoding="utf-8"))
                if cached.get("n_cases") == n_cases and cached.get("n_errors", 1) == 0:
                    report = cached
            except Exception:
                report = None

        if report is None:
            extractor = extractor_factory(model_name)
            report = evaluate_llm_judge(
                cases,
                extractor,
                include_source_span=include_source_span,
                max_workers=max_workers,
                verifier_for_comparison=None,
            )
            if mgv_metrics is not None:
                report["matgraphverify_comparison"] = mgv_metrics
            if target_path is not None:
                target_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        if target_path is not None:
            per_model_paths[model_name] = str(target_path)
        comparison.append(_comparison_row_from_judge(report, mgv_latency_ms=mgv_latency_ms))
        model_summaries[model_name] = {k: v for k, v in report.items() if k != "records"}

    return {
        "dataset": dataset_label,
        "include_source_span": include_source_span,
        "n_cases": n_cases,
        "n_clean": n_clean,
        "n_corrupted": n_corrupted,
        "models": list(models),
        "matgraphverify_comparison": mgv_metrics,
        "comparison": comparison,
        "model_summaries": model_summaries,
        "per_model_paths": per_model_paths,
    }
