"""Local HTTP server providing an interactive web UI for MatGraphVerify & MatPhysBench."""

from __future__ import annotations

import base64
import contextlib
import json
import signal
import sys
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from pymatgen.core import Composition, Structure

from matgraphverify import __version__
from matgraphverify.pdf_ingest import (
    create_sample_paper_pdf,
    extract_candidates_from_pdf,
    retry_pdf_record,
)
from matgraphverify.schemas import ExtractedRecord
from matgraphverify.verifier import MatGraphVerifier

_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

DEFAULT_PRESETS: list[dict[str, Any]] = [
    {
        "id": "valid-si-exp",
        "label": "Valid: Si Optical Gap (1120 meV)",
        "badge": "pass",
        "description": "Experimental silicon gap reported in meV; passes pint + affine GNN.",
        "record": {
            "record_id": "preset-si-exp",
            "material_name": "Silicon",
            "formula": "Si",
            "property_type": "band_gap",
            "value": 1120.0,
            "unit": "meV",
            "method_fidelity": "experimental",
            "source_span": "Indirect band gap of crystalline Si at 300 K is 1120 meV.",
        },
    },
    {
        "id": "unit-1000x",
        "label": "Error: 1000x Unit Prefix (1120 eV)",
        "badge": "error",
        "description": (
            "Table unit meV misparsed as eV; caught by physical bounds & 1000x hypothesis."
        ),
        "record": {
            "record_id": "preset-unit-1000x",
            "material_name": "Silicon",
            "formula": "Si",
            "property_type": "band_gap",
            "value": 1120.0,
            "unit": "eV",
            "method_fidelity": "experimental",
            "source_span": "Table 1: Si Eg = 1120 [milli-prefix dropped by OCR].",
        },
    },
    {
        "id": "fidelity-conflation",
        "label": "Error: PBE Gap Labeled Experimental",
        "badge": "error",
        "description": (
            "DFT-PBE gap for MgO (~4.4 eV) vs experimental (~7.8 eV) or PBE-underestimated."
        ),
        "record": {
            "record_id": "preset-fidelity",
            "material_name": "Magnesium Oxide",
            "formula": "MgO",
            "property_type": "band_gap",
            "value": 0.4,
            "unit": "eV",
            "method_fidelity": "experimental",
            "source_span": "Measured UV-vis optical gap of MgO reported as 0.4 eV.",
        },
    },
    {
        "id": "stoich-error",
        "label": "Error: Impossible Valence (Mg2O3)",
        "badge": "error",
        "description": "OCR/LLM stoichiometry typo Mg2O3 fails oxidation-state charge balance.",
        "record": {
            "record_id": "preset-stoich",
            "material_name": "Magnesium Oxide",
            "formula": "Mg2O3",
            "property_type": "band_gap",
            "value": 7.8,
            "unit": "eV",
            "method_fidelity": "experimental",
            "source_span": "Mg2O3 thin film dielectric constant and gap = 7.8 eV.",
        },
    },
    {
        "id": "row-swap",
        "label": "Error: Row Swap (NaCl Bulk Modulus)",
        "badge": "error",
        "description": (
            "Chemically valid formula NaCl paired with diamond-scale bulk modulus 440 GPa."
        ),
        "record": {
            "record_id": "preset-row-swap",
            "material_name": "Sodium Chloride",
            "formula": "NaCl",
            "property_type": "bulk_modulus",
            "value": 440.0,
            "unit": "GPa",
            "method_fidelity": "dft_pbe",
            "source_span": "Table 2 row misaligned: NaCl K = 440 GPa (adjacent Diamond row).",
        },
    },
    {
        "id": "smiles-organic",
        "label": "Valid: Benzene Density (RDKit)",
        "badge": "pass",
        "description": (
            "Demonstrates organic SMILES sanitization alongside inorganic crystal support."
        ),
        "record": {
            "record_id": "preset-smiles",
            "material_name": "Benzene crystal",
            "formula": "C6H6",
            "smiles": "c1ccccc1",
            "property_type": "density",
            "value": 876.5,
            "unit": "kg/m^3",
            "method_fidelity": "experimental",
            "source_span": "Liquid/solid benzene density ~876.5 kg/m^3 near triple point.",
        },
    },
]


@dataclass
class AppState:
    """Loaded model, calibration metadata, and MatPhysBench evaluation caches."""

    verifier: MatGraphVerifier
    has_checkpoint: bool
    results: dict[str, Any]
    paper_suite: dict[str, Any]
    real_results: dict[str, Any]
    llm_judge_v1: dict[str, Any]
    llm_judge_real: dict[str, Any]
    llm_judge_multi_v1: dict[str, Any]
    llm_judge_multi_real: dict[str, Any]
    hybrid_cascade: dict[str, Any]
    cases: list[dict[str, Any]]
    cases_summary: list[dict[str, Any]]
    throughput: dict[str, float]


def _load_optional_report(
    report_dir: Path | None,
    filename: str,
    *,
    strip_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    if not report_dir:
        return {}
    path = report_dir / filename
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in strip_keys:
        payload.pop(key, None)
    return payload


def _compact_hybrid_report(report_dir: Path | None) -> dict[str, Any]:
    raw = _load_optional_report(report_dir, "hybrid_cascade_results.json")
    if not raw:
        return {}
    out: dict[str, Any] = {}
    for suite_key in ("matphysbench_v1", "matphysbench_real"):
        section = raw.get(suite_key)
        if not isinstance(section, dict):
            continue
        compact_sec: dict[str, Any] = {}
        if "alpha_sweep" in section:
            compact_sec["alpha_sweep"] = section["alpha_sweep"]
        fp_causes = section.get("clean_fp_root_causes_alpha_0_05")
        if isinstance(fp_causes, dict):
            compact_sec["clean_fp_root_causes_alpha_0_05"] = {
                k: v for k, v in fp_causes.items() if k != "items"
            }
        hc = section.get("hybrid_cascade")
        if isinstance(hc, dict):
            compact_sec["hybrid_cascade"] = {k: v for k, v in hc.items() if k != "rows"}
        out[suite_key] = compact_sec
    return out


def _extract_structure_summary(record: ExtractedRecord) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "has_structure": bool(record.structure_dict),
        "space_group": record.space_group,
        "elements": [],
        "lattice": None,
        "theoretical_density": None,
        "nsites": None,
    }
    comp: Composition | None = None
    if record.structure_dict:
        with contextlib.suppress(Exception):
            struct = Structure.from_dict(record.structure_dict)
            comp = struct.composition
            lat = struct.lattice
            summary["lattice"] = {
                "a": round(float(lat.a), 3),
                "b": round(float(lat.b), 3),
                "c": round(float(lat.c), 3),
                "alpha": round(float(lat.alpha), 2),
                "beta": round(float(lat.beta), 2),
                "gamma": round(float(lat.gamma), 2),
                "volume": round(float(struct.volume), 2),
            }
            summary["nsites"] = len(struct)
            summary["theoretical_density"] = round(float(struct.density), 3)
    if comp is None and record.formula:
        with contextlib.suppress(Exception):
            comp = Composition(record.formula)
    if comp is not None:
        total = float(comp.num_atoms) or 1.0
        summary["elements"] = [
            {
                "symbol": str(el),
                "amount": round(float(amt), 3),
                "fraction": round(amt / total, 4),
            }
            for el, amt in comp.get_el_amt_dict().items()
        ]
    return summary


def _summarize_case(idx: int, raw_case: dict[str, Any]) -> dict[str, Any]:
    rec = raw_case["record"]
    return {
        "idx": idx,
        "record_id": rec.get("record_id"),
        "material_name": rec.get("material_name"),
        "formula": rec.get("formula"),
        "property_type": rec.get("property_type"),
        "value": rec.get("value"),
        "unit": rec.get("unit"),
        "method_fidelity": rec.get("method_fidelity"),
        "corruption_type": raw_case.get("corruption_type"),
        "is_corrupted": raw_case.get("is_corrupted"),
        "ground_truth_value": raw_case.get("ground_truth_value"),
        "ground_truth_unit": raw_case.get("ground_truth_unit"),
        "space_group": rec.get("space_group"),
        "source_doi": rec.get("source_doi"),
        "has_structure": bool(rec.get("structure_dict") or rec.get("structure_cif")),
    }


def load_app_state(
    checkpoint_dir: Path | None = None,
    report_dir: Path | None = None,
) -> AppState:
    """Load trained checkpoint (if present) and MatPhysBench v1 JSON/JSONL reports."""
    has_checkpoint = bool(
        checkpoint_dir
        and (checkpoint_dir / "model_weights.pt").exists()
        and (checkpoint_dir / "calibrator.json").exists()
    )
    verifier = (
        MatGraphVerifier.from_checkpoint(checkpoint_dir) if has_checkpoint else MatGraphVerifier()
    )

    results = _load_optional_report(report_dir, "matphysbench_v1_results.json")
    paper_suite = _load_optional_report(report_dir, "paper_suite_results.json")
    real_results = _load_optional_report(report_dir, "matphysbench_real_results.json")
    llm_judge_v1 = _load_optional_report(
        report_dir, "llm_judge_gemini_results.json", strip_keys=("records",)
    )
    llm_judge_real = _load_optional_report(
        report_dir, "llm_judge_real_results.json", strip_keys=("records",)
    )
    llm_judge_multi_v1 = _load_optional_report(
        report_dir, "llm_judge_multi_v1.json", strip_keys=("records",)
    )
    llm_judge_multi_real = _load_optional_report(
        report_dir, "llm_judge_multi_real.json", strip_keys=("records",)
    )
    hybrid_cascade = _compact_hybrid_report(report_dir)
    cases: list[dict[str, Any]] = []
    if report_dir:
        jsonl_path = report_dir / "matphysbench_v1.jsonl"
        if jsonl_path.exists():
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    cases.append(json.loads(line))

    sample_records = [ExtractedRecord.model_validate(c["record"]) for c in cases[:20]] or [
        ExtractedRecord.model_validate(p["record"]) for p in DEFAULT_PRESETS
    ]
    t0 = time.perf_counter()
    for rec in sample_records:
        verifier.verify(rec)
    total_ms = max((time.perf_counter() - t0) * 1000.0, 0.01)
    mean_ms = total_ms / max(len(sample_records), 1)

    cases_summary = [_summarize_case(idx, case) for idx, case in enumerate(cases)]
    return AppState(
        verifier=verifier,
        has_checkpoint=has_checkpoint,
        results=results,
        paper_suite=paper_suite,
        real_results=real_results,
        llm_judge_v1=llm_judge_v1,
        llm_judge_real=llm_judge_real,
        llm_judge_multi_v1=llm_judge_multi_v1,
        llm_judge_multi_real=llm_judge_multi_real,
        hybrid_cascade=hybrid_cascade,
        cases=cases,
        cases_summary=cases_summary,
        throughput={
            "mean_ms_per_record": round(mean_ms, 2),
            "records_per_sec": round(1000.0 / mean_ms, 1),
            "measured_sample_count": float(len(sample_records)),
        },
    )


def make_handler(state: AppState) -> type[BaseHTTPRequestHandler]:
    """Create a request handler class bound to an initialized ``AppState``."""

    class MatGraphVerifyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: HTTPStatus, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/" or path == "/index.html":
                if not _STATIC_INDEX.exists():
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": f"UI asset missing at {_STATIC_INDEX}"},
                    )
                    return
                self._send_html(_STATIC_INDEX.read_text(encoding="utf-8"))
                return

            if path == "/api/state":
                cal_dict = state.verifier.calibrator.to_dict() if state.verifier.calibrator else {}
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "version": __version__,
                        "has_checkpoint": state.has_checkpoint,
                        "calibrator": cal_dict,
                        "results": state.results,
                        "paper_suite": state.paper_suite,
                        "real_results": state.real_results,
                        "llm_judge_v1": state.llm_judge_v1,
                        "llm_judge_real": state.llm_judge_real,
                        "llm_judge_multi_v1": state.llm_judge_multi_v1,
                        "llm_judge_multi_real": state.llm_judge_multi_real,
                        "hybrid_cascade": state.hybrid_cascade,
                        "throughput": state.throughput,
                        "presets": DEFAULT_PRESETS,
                        "cases_summary": state.cases_summary,
                    },
                )
                return

            if path.startswith("/api/case/"):
                idx_str = path.removeprefix("/api/case/")
                try:
                    idx = int(idx_str)
                    case = state.cases[idx]
                except (ValueError, IndexError):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown case '{idx_str}'."})
                    return
                self._send_json(HTTPStatus.OK, case)
                return

            if path == "/api/batch-sample":
                if state.cases:
                    by_mode: dict[str, list[dict[str, Any]]] = {}
                    for c in state.cases:
                        by_mode.setdefault(str(c.get("corruption_type", "unknown")), []).append(c)
                    sample: list[dict[str, Any]] = []
                    for mode in (
                        "clean",
                        "unit_scale_error",
                        "stoichiometry_error",
                        "row_swap_error",
                        "fidelity_conflation",
                    ):
                        for item in by_mode.get(mode, [])[:4]:
                            rec = dict(item["record"])
                            sample.append(rec)
                else:
                    sample = [dict(p["record"]) for p in DEFAULT_PRESETS]
                self._send_json(HTTPStatus.OK, {"records": sample})
                return

            if path == "/api/sample-pdf":
                pdf_b64 = base64.b64encode(create_sample_paper_pdf()).decode("ascii")
                self._send_json(
                    HTTPStatus.OK,
                    {"filename": "demo_materials_paper.pdf", "pdf_base64": pdf_b64},
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            allowed_posts = (
                "/api/verify",
                "/api/verify-batch",
                "/api/verify-pdf",
                "/api/retry-pdf-item",
            )
            if path not in allowed_posts:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {path}"})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length."})
                return

            raw_body = self.rfile.read(content_len)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            if path == "/api/verify-pdf":
                if not isinstance(payload, dict) or not payload.get("pdf_base64"):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Expected JSON object with 'pdf_base64'."},
                    )
                    return
                try:
                    pdf_bytes = base64.b64decode(payload["pdf_base64"])
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid base64: {exc}"})
                    return
                llm_cfg = payload.get("llm_config") if isinstance(payload, dict) else None
                try:
                    mode, extracted, num_pages = extract_candidates_from_pdf(
                        pdf_bytes,
                        llm_config=llm_cfg if isinstance(llm_cfg, dict) else None,
                    )
                except Exception as exc:
                    self._send_json(
                        HTTPStatus.UNPROCESSABLE_ENTITY,
                        {"error": f"PDF parsing/extraction failed: {exc}"},
                    )
                    return

                verified_items: list[dict[str, Any]] = []
                plausible_n = 0
                flagged_n = 0
                t_all = time.perf_counter()
                for idx, entry in enumerate(extracted):
                    rec = ExtractedRecord.model_validate(entry["record"])
                    rt0 = time.perf_counter()
                    res = state.verifier.verify(rec)
                    rms = round((time.perf_counter() - rt0) * 1000.0, 2)
                    if res.is_plausible:
                        plausible_n += 1
                    else:
                        flagged_n += 1
                    verified_items.append(
                        {
                            "index": idx,
                            "page": entry.get("page", 1),
                            "source_span": entry.get("source_span", ""),
                            "record": rec.model_dump(mode="json"),
                            "result": res.model_dump(mode="json"),
                            "chemistry_summary": _extract_structure_summary(rec),
                            "verify_ms": rms,
                        }
                    )
                total_ms = round((time.perf_counter() - t_all) * 1000.0, 2)
                n_items = len(verified_items)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "filename": payload.get("filename", "paper.pdf"),
                        "num_pages": num_pages,
                        "extractor_mode": mode,
                        "total": n_items,
                        "plausible": plausible_n,
                        "flagged": flagged_n,
                        "total_ms": total_ms,
                        "mean_ms": round(total_ms / max(n_items, 1), 2),
                        "items": verified_items,
                    },
                )
                return

            if path == "/api/retry-pdf-item":
                if not isinstance(payload, dict) or not payload.get("record"):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Expected JSON object with 'record'."},
                    )
                    return
                try:
                    rec1 = ExtractedRecord.model_validate(payload["record"])
                except ValidationError as exc:
                    self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
                    return
                res1 = state.verifier.verify(rec1)
                span = str(payload.get("source_span") or rec1.source_span or "")
                llm_cfg = payload.get("llm_config") if isinstance(payload, dict) else None
                rec2 = retry_pdf_record(
                    rec1,
                    res1,
                    span,
                    llm_config=llm_cfg if isinstance(llm_cfg, dict) else None,
                )
                rt0 = time.perf_counter()
                res2 = state.verifier.verify(rec2)
                rms = round((time.perf_counter() - rt0) * 1000.0, 2)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "record": rec2.model_dump(mode="json"),
                        "result": res2.model_dump(mode="json"),
                        "chemistry_summary": _extract_structure_summary(rec2),
                        "verify_ms": rms,
                        "changed": rec2 != rec1,
                    },
                )
                return

            if path == "/api/verify-batch":
                records_in = payload.get("records") if isinstance(payload, dict) else None
                if not isinstance(records_in, list) or len(records_in) > 200:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Expected JSON object with 'records' list (max 200)."},
                    )
                    return
                items: list[dict[str, Any]] = []
                plausible_count = 0
                flagged_count = 0
                batch_t0 = time.perf_counter()
                for idx, raw_rec in enumerate(records_in):
                    try:
                        rec = ExtractedRecord.model_validate(raw_rec)
                    except ValidationError as exc:
                        items.append(
                            {
                                "index": idx,
                                "record": raw_rec,
                                "result": None,
                                "verify_ms": 0.0,
                                "error": str(exc),
                            }
                        )
                        continue
                    rt0 = time.perf_counter()
                    res = state.verifier.verify(rec)
                    rms = round((time.perf_counter() - rt0) * 1000.0, 2)
                    if res.is_plausible:
                        plausible_count += 1
                    else:
                        flagged_count += 1
                    items.append(
                        {
                            "index": idx,
                            "record": rec.model_dump(mode="json"),
                            "result": res.model_dump(mode="json"),
                            "verify_ms": rms,
                            "error": None,
                        }
                    )
                total_ms = round((time.perf_counter() - batch_t0) * 1000.0, 2)
                n_ok = plausible_count + flagged_count
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "total": len(items),
                        "plausible": plausible_count,
                        "flagged": flagged_count,
                        "total_ms": total_ms,
                        "mean_ms": round(total_ms / max(n_ok, 1), 2),
                        "items": items,
                    },
                )
                return

            # Allow callers to inspect a full benchmark case by idx with optional form overrides.
            if isinstance(payload, dict) and "case_idx" in payload:
                try:
                    base_case = state.cases[int(payload["case_idx"])]
                    record_data = dict(base_case["record"])
                except (KeyError, TypeError, ValueError, IndexError):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Benchmark case not found."})
                    return
                overrides = payload.get("overrides") or {}
                if isinstance(overrides, dict):
                    record_data.update(overrides)
            elif isinstance(payload, dict):
                record_data = payload
            else:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Expected JSON object."})
                return

            try:
                record = ExtractedRecord.model_validate(record_data)
            except ValidationError as exc:
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
                return

            t0 = time.perf_counter()
            result = state.verifier.verify(record)
            verify_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._send_json(
                HTTPStatus.OK,
                {
                    "record": record.model_dump(mode="json"),
                    "result": result.model_dump(mode="json"),
                    "chemistry_summary": _extract_structure_summary(record),
                    "verify_ms": verify_ms,
                },
            )

    return MatGraphVerifyHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    checkpoint_dir: Path | None = None,
    report_dir: Path | None = None,
) -> tuple[ThreadingHTTPServer, AppState]:
    """Create a configured ``ThreadingHTTPServer`` without blocking on ``serve_forever``."""
    state = load_app_state(checkpoint_dir=checkpoint_dir, report_dir=report_dir)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    return server, state


def serve_ui(
    host: str = "127.0.0.1",
    port: int = 8765,
    checkpoint_dir: Path | None = None,
    report_dir: Path | None = None,
) -> None:
    """Start the blocking HTTP server until interrupted."""
    server, state = create_server(
        host=host,
        port=port,
        checkpoint_dir=checkpoint_dir,
        report_dir=report_dir,
    )
    bound_port = server.server_address[1]
    ckpt_status = "loaded" if state.has_checkpoint else "rules-only fallback"
    print(
        f"MatGraphVerify UI listening at http://{host}:{bound_port} "
        f"(checkpoint={ckpt_status}, cases={len(state.cases)})",
        flush=True,
    )

    def _handle_sig(_signum: int, _frame: Any) -> None:
        server.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_sig)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
