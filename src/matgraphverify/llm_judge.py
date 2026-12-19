"""LLM-as-judge self-verification baseline evaluator for MatPhysBench and MatPhysBench-Real."""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from matgraphverify.benchmark import BenchmarkCase, _score_config, compute_detection_metrics
from matgraphverify.schemas import ExtractedRecord
from matgraphverify.verifier import MatGraphVerifier

# Approximate published token rates ($ per 1M tokens) for cost estimation.
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-flash-latest": (0.15, 0.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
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
