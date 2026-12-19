"""Batch collection, annotation sync, and evaluation for MatPhysBench-Real."""

from __future__ import annotations

import contextlib
import csv
import math
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pymatgen.core import Composition

from matgraphverify.agent_loop import RevisionAbstainedError
from matgraphverify.benchmark import BenchmarkCase, compute_detection_metrics
from matgraphverify.pdf_ingest import extract_candidates_from_pdf, retry_pdf_record
from matgraphverify.schemas import ExtractedRecord, MethodFidelity, PropertyType, VerificationResult
from matgraphverify.units import normalize_property_value
from matgraphverify.verifier import MatGraphVerifier

_ARXIV_ID_RE = re.compile(r"^(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+/\d{7}(?:v\d+)?)$", re.IGNORECASE)

_CSV_FIELDS = [
    "claim_id",
    "paper_id",
    "page",
    "extractor_mode",
    "source_span",
    "pass1_formula",
    "pass1_property_type",
    "pass1_value",
    "pass1_unit",
    "pass1_fidelity",
    "pass1_plausible",
    "pass1_issues",
    "pass2_formula",
    "pass2_value",
    "pass2_unit",
    "pass2_fidelity",
    "pass2_plausible",
    "pass2_abstained",
    "pass2_note",
    "truth_is_valid_claim",
    "truth_formula",
    "truth_property_type",
    "truth_value",
    "truth_unit",
    "truth_fidelity",
    "error_category",
    "annotation_notes",
]


class RealClaimRecord(BaseModel):
    """Single real-paper extraction trace with Pass@1/Pass@2 results and optional ground truth."""

    claim_id: str
    paper_id: str
    page: int
    extractor_mode: str
    source_span: str
    pass1_record: ExtractedRecord
    pass1_verification: VerificationResult
    pass2_record: ExtractedRecord | None = None
    pass2_verification: VerificationResult | None = None
    pass2_abstained: bool = False
    pass2_note: str | None = None
    truth_is_valid_claim: bool | None = None
    truth_formula: str | None = None
    truth_property_type: PropertyType | None = None
    truth_value: float | None = None
    truth_unit: str | None = None
    truth_fidelity: MethodFidelity | None = None
    error_category: str | None = None
    annotation_notes: str | None = None


def normalize_arxiv_id(raw: str) -> str:
    """Normalize an arXiv identifier or URL (e.g. ``arXiv:2512.11935`` -> ``2512.11935``)."""
    text = raw.strip()
    text = re.sub(r"^https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^arxiv:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\.pdf$", "", text, flags=re.IGNORECASE).strip("/")
    if not _ARXIV_ID_RE.match(text):
        raise ValueError(f"Unrecognized arXiv identifier: {raw!r}")
    return text


def fetch_arxiv_pdf(arxiv_id: str, cache_dir: Path, timeout: float = 30.0) -> Path:
    """Download and cache an open-access arXiv PDF by identifier."""
    clean_id = normalize_arxiv_id(arxiv_id)
    safe_name = clean_id.replace("/", "_")
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"{safe_name}.pdf"
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    url = f"https://arxiv.org/pdf/{clean_id}.pdf"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "MatGraphVerify/0.1 (research benchmark collector)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = resp.read()
    if not payload.startswith(b"%PDF"):
        raise ValueError(f"Downloaded payload for arXiv:{clean_id} does not look like a PDF.")
    dest.write_bytes(payload)
    time.sleep(0.35)
    return dest


def _resolve_source_pdf(source: str | Path, cache_dir: Path) -> tuple[str, Path]:
    if isinstance(source, Path):
        return source.stem, source
    candidate = Path(source)
    if candidate.exists():
        return candidate.stem, candidate
    arxiv_id = normalize_arxiv_id(source)
    pdf_path = fetch_arxiv_pdf(arxiv_id, cache_dir=cache_dir)
    return f"arxiv:{arxiv_id}", pdf_path


def _expand_sources(sources: list[str | Path]) -> list[str | Path]:
    expanded: list[str | Path] = []
    for src in sources:
        p = src if isinstance(src, Path) else Path(src)
        if p.exists() and p.is_dir():
            expanded.extend(sorted(p.glob("*.pdf")))
        else:
            expanded.append(src)
    return expanded


def _run_pass2_retry(
    claim_id: str,
    rec1: ExtractedRecord,
    res1: VerificationResult,
    source_span: str,
    verifier: MatGraphVerifier,
    llm_config: dict[str, Any] | None,
) -> tuple[ExtractedRecord | None, VerificationResult | None, bool, str | None]:
    if res1.is_plausible:
        return None, None, False, None
    try:
        rec2 = retry_pdf_record(rec1, res1, source_span, llm_config=llm_config).model_copy(
            update={"record_id": claim_id}
        )
        res2 = verifier.verify(rec2)
        return rec2, res2, False, None
    except RevisionAbstainedError as exc:
        return None, None, True, str(exc)
    except Exception as exc:
        return None, None, False, f"{type(exc).__name__}: {exc}"


def retry_flagged_claims(
    claims: list[RealClaimRecord],
    verifier: MatGraphVerifier,
    *,
    llm_config: dict[str, Any] | None = None,
    only_missing: bool = True,
) -> list[RealClaimRecord]:
    """Re-run Pass@2 retry on flagged real-paper claims without re-running Pass@1."""
    updated: list[RealClaimRecord] = []
    for c in claims:
        if c.pass1_verification.is_plausible:
            updated.append(c)
            continue
        if only_missing and (c.pass2_record is not None or c.pass2_abstained):
            updated.append(c)
            continue
        rec2, res2, abstained, note = _run_pass2_retry(
            c.claim_id,
            c.pass1_record,
            c.pass1_verification,
            c.source_span,
            verifier,
            llm_config,
        )
        updated.append(
            c.model_copy(
                update={
                    "pass2_record": rec2,
                    "pass2_verification": res2,
                    "pass2_abstained": abstained,
                    "pass2_note": note,
                }
            )
        )
    return updated


def collect_real_bench_claims(
    sources: list[str | Path],
    verifier: MatGraphVerifier,
    *,
    cache_dir: Path = Path("data/raw/pdfs"),
    max_records_per_paper: int = 20,
    max_pages: int = 12,
    per_page_limit: int = 8,
    llm_config: dict[str, Any] | None = None,
    skip_errors: bool = False,
) -> list[RealClaimRecord]:
    """Run Pass@1 -> verify -> Pass@2 across PDFs, directories of PDFs, or arXiv IDs."""
    claims: list[RealClaimRecord] = []
    for src in _expand_sources(sources):
        try:
            paper_id, pdf_path = _resolve_source_pdf(src, cache_dir=cache_dir)
            pdf_bytes = pdf_path.read_bytes()
            mode, extracted, _ = extract_candidates_from_pdf(
                pdf_bytes,
                max_records=max_records_per_paper,
                llm_config=llm_config,
                max_pages=max_pages,
                per_page_limit=per_page_limit,
            )
            slug = re.sub(r"[^A-Za-z0-9._-]+", "-", paper_id).strip("-")
            for idx, entry in enumerate(extracted, start=1):
                page = int(entry.get("page", 1))
                span = str(entry.get("source_span") or "")
                claim_id = f"{slug}-p{page}-{idx}"
                rec1 = ExtractedRecord.model_validate(entry["record"]).model_copy(
                    update={"record_id": claim_id}
                )
                res1 = verifier.verify(rec1)

                rec2, res2, abstained, note = _run_pass2_retry(
                    claim_id,
                    rec1,
                    res1,
                    span,
                    verifier,
                    llm_config,
                )

                claims.append(
                    RealClaimRecord(
                        claim_id=claim_id,
                        paper_id=paper_id,
                        page=page,
                        extractor_mode=mode,
                        source_span=span,
                        pass1_record=rec1,
                        pass1_verification=res1,
                        pass2_record=rec2,
                        pass2_verification=res2,
                        pass2_abstained=abstained,
                        pass2_note=note,
                    )
                )
        except Exception:
            if not skip_errors:
                raise
            continue
    return claims


def export_annotation_csv(claims: list[RealClaimRecord], csv_path: Path) -> None:
    """Export real-paper claims to a human-editable CSV annotation sheet."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for c in claims:
            p1 = c.pass1_record
            v1 = c.pass1_verification
            p2 = c.pass2_record
            v2 = c.pass2_verification
            writer.writerow(
                {
                    "claim_id": c.claim_id,
                    "paper_id": c.paper_id,
                    "page": c.page,
                    "extractor_mode": c.extractor_mode,
                    "source_span": c.source_span,
                    "pass1_formula": p1.formula or p1.material_name,
                    "pass1_property_type": p1.property_type.value,
                    "pass1_value": p1.value,
                    "pass1_unit": p1.unit,
                    "pass1_fidelity": p1.method_fidelity.value,
                    "pass1_plausible": v1.is_plausible,
                    "pass1_issues": ";".join(issue.code for issue in v1.issues),
                    "pass2_formula": (p2.formula or p2.material_name) if p2 else "",
                    "pass2_value": p2.value if p2 else "",
                    "pass2_unit": p2.unit if p2 else "",
                    "pass2_fidelity": p2.method_fidelity.value if p2 else "",
                    "pass2_plausible": v2.is_plausible if v2 else "",
                    "pass2_abstained": str(c.pass2_abstained).lower(),
                    "pass2_note": c.pass2_note or "",
                    "truth_is_valid_claim": (
                        ""
                        if c.truth_is_valid_claim is None
                        else str(c.truth_is_valid_claim).lower()
                    ),
                    "truth_formula": c.truth_formula or "",
                    "truth_property_type": (
                        c.truth_property_type.value if c.truth_property_type else ""
                    ),
                    "truth_value": "" if c.truth_value is None else c.truth_value,
                    "truth_unit": c.truth_unit or "",
                    "truth_fidelity": c.truth_fidelity.value if c.truth_fidelity else "",
                    "error_category": c.error_category or "",
                    "annotation_notes": c.annotation_notes or "",
                }
            )


def save_real_claims(
    claims: list[RealClaimRecord],
    jsonl_path: Path,
    csv_path: Path | None = None,
) -> None:
    """Save ``RealClaimRecord`` items to JSONL and optionally an annotation CSV sheet."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [c.model_dump_json() for c in claims]
    jsonl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    if csv_path is not None:
        export_annotation_csv(claims, csv_path)


def load_real_claims(jsonl_path: Path) -> list[RealClaimRecord]:
    """Load ``RealClaimRecord`` items from a JSONL file."""
    claims: list[RealClaimRecord] = []
    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            claims.append(RealClaimRecord.model_validate_json(line))
    return claims


def _parse_optional_bool(raw: str | None) -> bool | None:
    if raw is None or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in {"true", "1", "yes", "y"}:
        return True
    if val in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean cell value: {raw!r}")


def merge_annotations_csv(
    claims_jsonl: Path,
    annotated_csv: Path,
    output_jsonl: Path | None = None,
) -> list[RealClaimRecord]:
    """Merge ground-truth columns from an edited CSV sheet back into ``RealClaimRecord`` JSONL."""
    claims = load_real_claims(claims_jsonl)
    rows_by_id: dict[str, dict[str, str]] = {}
    with annotated_csv.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cid = (row.get("claim_id") or "").strip()
            if cid:
                rows_by_id[cid] = row

    updated: list[RealClaimRecord] = []
    for c in claims:
        row = rows_by_id.get(c.claim_id)
        if row is None:
            updated.append(c)
            continue
        updates: dict[str, Any] = {}
        valid_flag = _parse_optional_bool(row.get("truth_is_valid_claim"))
        if valid_flag is not None:
            updates["truth_is_valid_claim"] = valid_flag
        if (row.get("truth_formula") or "").strip():
            updates["truth_formula"] = row["truth_formula"].strip()
        if (row.get("truth_property_type") or "").strip():
            updates["truth_property_type"] = PropertyType(row["truth_property_type"].strip())
        if (row.get("truth_value") or "").strip():
            updates["truth_value"] = float(row["truth_value"].strip())
        if (row.get("truth_unit") or "").strip():
            updates["truth_unit"] = row["truth_unit"].strip()
        if (row.get("truth_fidelity") or "").strip():
            updates["truth_fidelity"] = MethodFidelity(row["truth_fidelity"].strip())
        if (row.get("error_category") or "").strip():
            updates["error_category"] = row["error_category"].strip()
        if (row.get("annotation_notes") or "").strip():
            updates["annotation_notes"] = row["annotation_notes"].strip()
        updated.append(c.model_copy(update=updates))

    save_real_claims(updated, output_jsonl or claims_jsonl)
    return updated


def _canonical_formula_key(raw: str | None) -> str:
    text = (raw or "").strip()
    if not text:
        return ""
    with contextlib.suppress(Exception):
        return Composition(text).reduced_formula
    return text


def _record_matches_truth(
    rec: ExtractedRecord,
    claim: RealClaimRecord,
    rel_tol: float = 0.02,
    abs_tol: float = 0.05,
) -> bool:
    if claim.truth_is_valid_claim is False:
        return False
    truth_prop = claim.truth_property_type or claim.pass1_record.property_type
    if rec.property_type != truth_prop:
        return False

    truth_formula = _canonical_formula_key(
        claim.truth_formula or claim.pass1_record.formula or claim.pass1_record.material_name
    )
    rec_formula = _canonical_formula_key(rec.formula or rec.material_name)
    if truth_formula and rec_formula != truth_formula:
        return False

    if (
        claim.truth_fidelity is not None
        and claim.truth_fidelity != MethodFidelity.UNKNOWN
        and rec.method_fidelity != claim.truth_fidelity
    ):
        return False

    if claim.truth_value is None:
        return False
    truth_unit = claim.truth_unit or claim.pass1_record.unit
    norm_rec = normalize_property_value(rec.property_type, rec.value, rec.unit)
    norm_truth = normalize_property_value(truth_prop, claim.truth_value, truth_unit)
    if norm_rec.canonical_value is None or norm_truth.canonical_value is None:
        return False
    return math.isclose(
        norm_rec.canonical_value,
        norm_truth.canonical_value,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
    )


def real_claims_to_benchmark_cases(
    claims: list[RealClaimRecord],
    rel_tol: float = 0.02,
    abs_tol: float = 0.05,
) -> list[BenchmarkCase]:
    """Convert annotated ``MatPhysBench-Real`` claims into ``BenchmarkCase`` items."""
    cases: list[BenchmarkCase] = []
    for c in claims:
        if c.truth_is_valid_claim is None:
            continue
        ok1 = _record_matches_truth(c.pass1_record, c, rel_tol=rel_tol, abs_tol=abs_tol)
        ctype = c.error_category or ("clean" if ok1 else "real_extraction_error")
        gt_val = c.truth_value if c.truth_value is not None else c.pass1_record.value
        gt_unit = c.truth_unit or c.pass1_record.unit
        cases.append(
            BenchmarkCase(
                record=c.pass1_record,
                is_corrupted=not ok1,
                corruption_type=ctype,
                ground_truth_value=float(gt_val),
                ground_truth_unit=gt_unit,
            )
        )
    return cases


def evaluate_real_bench(
    claims: list[RealClaimRecord],
    rel_tol: float = 0.02,
    abs_tol: float = 0.05,
) -> dict[str, Any]:
    """Evaluate Pass@1, Pass@2 recovery, clean preservation, and verifier detection on real PDFs."""
    annotated = [c for c in claims if c.truth_is_valid_claim is not None]
    n_ann = len(annotated)
    pass1_ok = 0
    pass2_ok = 0
    clean_initial = 0
    clean_preserved = 0
    per_category: dict[str, dict[str, Any]] = {}

    cases = real_claims_to_benchmark_cases(annotated, rel_tol=rel_tol, abs_tol=abs_tol)
    for c, case in zip(annotated, cases, strict=True):
        ok1 = not case.is_corrupted
        rec2 = c.pass2_record or c.pass1_record
        ok2 = _record_matches_truth(rec2, c, rel_tol=rel_tol, abs_tol=abs_tol)
        if ok1:
            pass1_ok += 1
            clean_initial += 1
            if ok2:
                clean_preserved += 1
        if ok2:
            pass2_ok += 1

        bucket = per_category.setdefault(
            case.corruption_type,
            {"count": 0, "pass1_correct": 0, "flagged": 0, "pass2_correct": 0},
        )
        bucket["count"] += 1
        if ok1:
            bucket["pass1_correct"] += 1
        if not c.pass1_verification.is_plausible:
            bucket["flagged"] += 1
        if ok2:
            bucket["pass2_correct"] += 1

    for stats in per_category.values():
        cnt = max(stats["count"], 1)
        stats["pass1_acc"] = stats["pass1_correct"] / cnt
        stats["pass2_acc"] = stats["pass2_correct"] / cnt

    detection = (
        compute_detection_metrics(
            cases,
            is_plausible_flags=[c.pass1_verification.is_plausible for c in annotated],
            anomaly_scores=[c.pass1_verification.anomaly_score for c in annotated],
        )
        if cases
        else {}
    )
    paper_pool = annotated if annotated else claims
    return {
        "n_total": len(claims),
        "n_annotated": n_ann,
        "n_papers": len({c.paper_id for c in paper_pool}),
        "pass_at_1_accuracy": pass1_ok / max(n_ann, 1),
        "pass_at_2_accuracy": pass2_ok / max(n_ann, 1),
        "accuracy_gain": (pass2_ok - pass1_ok) / max(n_ann, 1),
        "clean_preservation_rate": clean_preserved / max(clean_initial, 1),
        "verifier_detection": detection,
        "per_category": per_category,
    }
