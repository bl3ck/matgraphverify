"""Live PDF text/table extraction and closed-loop Pass@2 revision utilities."""

from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any

import matplotlib
from pymatgen.core import Composition, DummySpecies, Element
from pypdf import PdfReader

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from matgraphverify.agent_loop import (
    LiteratureSnippet,
    NoisyTableExtractor,
    OpenAICompatibleExtractor,
)
from matgraphverify.schemas import ExtractedRecord, MethodFidelity, PropertyType, VerificationResult

_UNIT_PROPERTY_MAP: dict[str, PropertyType] = {
    "ev": PropertyType.BAND_GAP,
    "mev": PropertyType.BAND_GAP,
    "ev/atom": PropertyType.FORMATION_ENERGY,
    "mev/atom": PropertyType.FORMATION_ENERGY,
    "gpa": PropertyType.BULK_MODULUS,
    "mpa": PropertyType.BULK_MODULUS,
    "g/cm^3": PropertyType.DENSITY,
    "g/cm3": PropertyType.DENSITY,
    "g/cm³": PropertyType.DENSITY,
    "kg/m^3": PropertyType.DENSITY,
    "kg/m3": PropertyType.DENSITY,
    "kg/m³": PropertyType.DENSITY,
}

_VALUE_UNIT_RE = re.compile(
    r"([-\u2212]?\d+(?:\.\d+)?)\s*(meV/atom|eV/atom|meV|eV|GPa|MPa|g/cm\^?3|g/cm³|kg/m\^?3|kg/m³)\b",
    re.IGNORECASE,
)

# Avoid mistaking common capitalized English words for single-element chemical symbols.
_COMMON_WORD_STOP = frozenset(
    {
        "In",
        "As",
        "At",
        "No",
        "He",
        "Be",
        "Co",
        "La",
        "Al",
        "Ga",
        "Bi",
        "Si",
        "Ge",
        "Fe",
        "Ni",
        "Ti",
        "Cu",
        "Zn",
        "Sn",
        "Pb",
        "Li",
        "Na",
        "Mg",
        "Ca",
        "Sr",
        "Ba",
        "Te",
        "Se",
        "Br",
        "Cl",
        "Ne",
        "Ar",
        "Kr",
        "Xe",
    }
)
_NON_FORMULA_ACRONYMS = frozenset(
    {
        "Table",
        "Figure",
        "Fig",
        "DFT",
        "PBE",
        "GGA",
        "MSE",
        "MAE",
        "RMSE",
        "MPa",
        "GPa",
        "MBJ",
        "TBmBJ",
        "HSE",
        "HSE06",
        "SCAN",
        "LLM",
        "LLMs",
        "HYP",
        "DEF",
        "XRD",
        "POSCAR",
        "JARVIS",
        "AGAPI",
        "ALIGNN",
        "CIF",
        "SiO",
    }
)
_FORMULA_TOKEN_RE = re.compile(r"\b([A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*|\([A-Za-z0-9]+\)\d*)*)\b")
_ERROR_METRIC_RE = re.compile(
    r"\b(?:mae|rmse|mse|ehull|e_hull|∆ehull|∆e|error|bias|deviation|bin|n\s*=\s*\d+)\b",
    re.IGNORECASE,
)
_FUNC_METRIC_RE = re.compile(r"\b(?:mae|rmse|mse)\s*\([^)]{0,32}\)", re.IGNORECASE)


def extract_pages_from_pdf(pdf_bytes: bytes) -> list[str]:
    """Extract plain text per page from raw PDF bytes using ``pypdf``."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return [(page.extract_text() or "").strip() for page in reader.pages]


def _normalize_unit_str(raw_unit: str) -> str:
    low = raw_unit.lower()
    if low == "ev":
        return "eV"
    if low == "mev":
        return "meV"
    if low == "ev/atom":
        return "eV/atom"
    if low == "mev/atom":
        return "meV/atom"
    if low == "gpa":
        return "GPa"
    if low == "mpa":
        return "MPa"
    if low in {"g/cm3", "g/cm^3", "g/cm³"}:
        return "g/cm^3"
    if low in {"kg/m3", "kg/m^3", "kg/m³"}:
        return "kg/m^3"
    return raw_unit


def _infer_property_type(unit_str: str, context: str) -> PropertyType:
    low_u = unit_str.lower()
    low_c = context.lower()
    if low_u in {"ev", "mev"} and ("formation" in low_c or "e_f" in low_c):
        return PropertyType.FORMATION_ENERGY
    return _UNIT_PROPERTY_MAP.get(low_u, PropertyType.BAND_GAP)


def _infer_fidelity(context: str) -> MethodFidelity:
    low = context.lower()
    if re.search(r"\bhse0?6\b|\bhse\b", low):
        return MethodFidelity.DFT_HSE06
    if re.search(r"\btb-mbj\b|\bmbj\b|\bmeta-gga\b", low) or re.search(r"\bSCAN\b", context):
        return MethodFidelity.DFT_SCAN
    if re.search(r"\bdft(?:-pbe)?\b|\bpbe\b|\bkohn-sham\b|\bgga\b", low):
        return MethodFidelity.DFT_PBE
    if re.search(
        r"\b(?:expt?|experimental(?:ly)?|measured|uv-vis|optical|ellipsometry|300\s*k)\b",
        low,
    ):
        return MethodFidelity.EXPERIMENTAL
    return MethodFidelity.UNKNOWN


def _is_valid_formula_token(tok: str, tail: str = "") -> tuple[bool, int]:
    """Return (is_valid, n_elements) excluding DummySpecies, acronyms, and IDs like HYP-60."""
    if tok in _NON_FORMULA_ACRONYMS or tail.startswith("-"):
        return False, 0
    has_digits = any(ch.isdigit() for ch in tok)
    if (
        len(tok) <= 2
        and not has_digits
        and tok in _COMMON_WORD_STOP
        and tok in {"In", "As", "At", "No", "He", "Be"}
    ):
        return False, 0
    try:
        comp = Composition(tok)
    except Exception:
        return False, 0
    if len(comp) == 0:
        return False, 0
    # pymatgen turns unknown symbols ("GPa", "MBJ") into DummySpecies with random-hash Z.
    if any(
        isinstance(el, DummySpecies) or not isinstance(el, Element) or el.Z < 1 or el.Z > 95
        for el in comp.elements
    ):
        return False, 0
    if len(comp) >= 2 or tok in {"Si", "Ge", "Diamond"}:
        return True, len(comp)
    return False, len(comp)


def _find_formula_in_line(text: str, prefer_last: bool = False) -> str | None:
    matches_found: list[str] = []
    for match in _FORMULA_TOKEN_RE.finditer(text):
        tok = match.group(1)
        tail = text[match.end() : match.end() + 4]
        valid, _ = _is_valid_formula_token(tok, tail=tail)
        if valid:
            matches_found.append(tok)
    if not matches_found:
        return None
    return matches_found[-1] if prefer_last else matches_found[0]


def _extract_candidates_heuristic(pages: list[str], max_records: int) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for page_idx, page_text in enumerate(pages, start=1):
        lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
        for line_idx, line in enumerate(lines):
            matches = list(_VALUE_UNIT_RE.finditer(line))
            if not matches:
                continue
            prev_block = " ".join(lines[max(0, line_idx - 4) : line_idx])
            prev_line = lines[line_idx - 1] if line_idx > 0 else ""
            for m in matches:
                clause_bound = max(
                    0,
                    m.start() - 40,
                    line.rfind(")", 0, m.start()) + 1,
                    line.rfind(";", 0, m.start()) + 1,
                )
                prefix = f"{prev_line[-40:]} " if m.start() < 25 else ""
                local_window = f"{prefix}{line[clause_bound : m.end() + 12]}"
                raw_span_prefix = line[max(0, m.start() - 45) : m.start()]
                if _ERROR_METRIC_RE.search(local_window) or _FUNC_METRIC_RE.search(raw_span_prefix):
                    continue
                formula = _find_formula_in_line(line[: m.start()], prefer_last=True)
                if not formula:
                    formula = _find_formula_in_line(line[m.end() :])
                if not formula:
                    for back in range(line_idx - 1, max(-1, line_idx - 5), -1):
                        formula = _find_formula_in_line(lines[back], prefer_last=True)
                        if formula:
                            break
                if not formula:
                    continue
                val = float(m.group(1).replace("\u2212", "-"))
                unit = _normalize_unit_str(m.group(2))
                context_window = f"{prev_line} {line}"
                prop = _infer_property_type(unit, context_window)
                fid = _infer_fidelity(line)
                if fid == MethodFidelity.UNKNOWN:
                    fid = _infer_fidelity(prev_block)
                rec = ExtractedRecord(
                    record_id=f"pdf-p{page_idx}-{len(candidates) + 1}",
                    material_name=formula,
                    formula=formula,
                    property_type=prop,
                    value=val,
                    unit=unit,
                    method_fidelity=fid,
                    source_span=line,
                )
                candidates.append(
                    {
                        "page": page_idx,
                        "source_span": line,
                        "record": rec.model_dump(mode="json"),
                    }
                )
                if len(candidates) >= max_records:
                    return candidates
    return candidates


def _extract_candidates_llm(
    pages: list[str],
    llm_config: dict[str, str],
    max_records: int,
) -> list[dict[str, Any]]:
    extractor = OpenAICompatibleExtractor(
        model=llm_config.get("model") or "gpt-4o-mini",
        api_key=llm_config.get("api_key") or os.environ.get("OPENAI_API_KEY", ""),
        base_url=llm_config.get("base_url") or os.environ.get("OPENAI_BASE_URL"),
    )
    candidates: list[dict[str, Any]] = []
    for page_idx, page_text in enumerate(pages[:6], start=1):
        if not page_text:
            continue
        prompt = (
            "Extract up to 8 numeric materials property measurements from this scientific paper "
            'page as a JSON object `{"records": [...]}`. Each item must have keys: '
            "`material_name`, `formula`, `property_type` (one of `band_gap`, "
            "`formation_energy_per_atom`, `bulk_modulus`, `density`), `value` (float), `unit`, "
            "`method_fidelity` (`experimental`, `dft_pbe`, `dft_hse06`, `dft_scan`, `unknown`), "
            "and `source_span` (exact excerpt).\n\n"
            f"PAGE {page_idx}:\n{page_text[:6000]}"
        )
        raw = extractor._chat_json(prompt)
        for item in raw.get("records", []):
            try:
                rec = ExtractedRecord.model_validate(
                    {**item, "record_id": f"pdf-llm-p{page_idx}-{len(candidates) + 1}"}
                )
                candidates.append(
                    {
                        "page": page_idx,
                        "source_span": rec.source_span or "",
                        "record": rec.model_dump(mode="json"),
                    }
                )
                if len(candidates) >= max_records:
                    return candidates
            except Exception:
                continue
    return candidates


def extract_candidates_from_pdf(
    pdf_bytes: bytes,
    max_records: int = 30,
    llm_config: dict[str, str] | None = None,
) -> tuple[str, list[dict[str, Any]], int]:
    """Parse PDF pages and extract candidate property records (LLM if key given, else offline)."""
    pages = extract_pages_from_pdf(pdf_bytes)
    has_key = bool((llm_config and llm_config.get("api_key")) or os.environ.get("OPENAI_API_KEY"))
    if has_key:
        mode = f"llm:{(llm_config or {}).get('model') or 'gpt-4o-mini'}"
        items = _extract_candidates_llm(pages, llm_config or {}, max_records=max_records)
        return mode, items, len(pages)
    items = _extract_candidates_heuristic(pages, max_records=max_records)
    return "offline-parser", items, len(pages)


def retry_pdf_record(
    record: ExtractedRecord,
    verification: VerificationResult,
    source_span: str,
    llm_config: dict[str, str] | None = None,
) -> ExtractedRecord:
    """Run closed-loop Pass@2 revision given physical verifier diagnostics and source excerpt."""
    snippet = LiteratureSnippet(
        snippet_id=record.record_id or "pdf-retry",
        material_name=record.material_name,
        formula=record.formula or record.material_name,
        property_type=record.property_type,
        source_text=source_span or record.source_span or "",
        corruption_mode="live_pdf",
        truth_formula=record.formula or record.material_name,
        truth_value=record.value,
        truth_unit=record.unit,
        truth_fidelity=record.method_fidelity,
    )
    has_key = bool((llm_config and llm_config.get("api_key")) or os.environ.get("OPENAI_API_KEY"))
    if has_key:
        extractor = OpenAICompatibleExtractor(
            model=(llm_config or {}).get("model") or "gpt-4o-mini",
            api_key=(llm_config or {}).get("api_key") or os.environ.get("OPENAI_API_KEY", ""),
            base_url=(llm_config or {}).get("base_url") or os.environ.get("OPENAI_BASE_URL"),
        )
        return extractor.revise_with_feedback(snippet, record, verification)

    # Zero-key source-span re-inspection (uses only verification prompt + text).
    if not verification.feedback_prompt:
        return record
    fb = verification.feedback_prompt
    updates: dict[str, Any] = {}
    if "1000x unit-prefix error" in fb and verification.expected_interval is not None:
        lo, hi = verification.expected_interval
        if lo <= record.value / 1000.0 <= hi:
            updates["value"] = round(record.value / 1000.0, 6)
        elif lo <= record.value * 1000.0 <= hi:
            updates["value"] = round(record.value * 1000.0, 6)
    elif "DFT-PBE band gap" in fb and "dft" in snippet.source_text.lower():
        updates["method_fidelity"] = MethodFidelity.DFT_PBE
    elif "hybrid/HSE06" in fb and any(
        k in snippet.source_text.lower() for k in ("exp", "optical", "measured", "uv-vis")
    ):
        updates["method_fidelity"] = MethodFidelity.EXPERIMENTAL
    if updates:
        return record.model_copy(update=updates)
    return NoisyTableExtractor().revise_with_feedback(snippet, record, verification)


def create_sample_paper_pdf(output_path: Path | None = None) -> bytes:
    """Render a realistic 1-page materials paper PDF containing clean + noisy rows for demoing."""
    buf = io.BytesIO()
    fig = plt.figure(figsize=(8.5, 11.0))
    ax = fig.add_axes((0.08, 0.06, 0.84, 0.88))
    ax.axis("off")

    lines = [
        ("Optical and Mechanical Properties of Wide-Gap Solids (Demo Paper)", 14, "bold", 0.96),
        ("Table 1 & Experimental Summary for Live PDF Verification Testing", 10, "italic", 0.925),
        (
            "1. GaN experimental optical band gap measured via UV-vis is 3.40 eV at 300 K.",
            10.5,
            "normal",
            0.86,
        ),
        (
            "2. Si band_gap (source table in meV, OCR dropped 'm'): 1120 eV experimental.",
            10.5,
            "normal",
            0.81,
        ),
        (
            "3. ZnO experimental optical band gap measured at 300 K is 3.37 eV.",
            10.5,
            "normal",
            0.76,
        ),
        (
            "4. TiO2 DFT-PBE formation energy is -3.12 eV/atom and density is 4.23 g/cm^3.",
            10.5,
            "normal",
            0.71,
        ),
        (
            "5. Mg2O3 stoichiometry OCR typo reported with band gap = 7.80 eV experimental.",
            10.5,
            "normal",
            0.66,
        ),
        (
            "6. NaCl row-swap misattribution from adjacent diamond column: 440 GPa DFT-PBE.",
            10.5,
            "normal",
            0.61,
        ),
    ]
    for text, size, weight, ypos in lines:
        style = "italic" if weight == "italic" else "normal"
        fweight = "bold" if weight == "bold" else "normal"
        ax.text(0.0, ypos, text, fontsize=size, fontweight=fweight, fontstyle=style, va="top")

    with PdfPages(buf) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    pdf_bytes = buf.getvalue()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(pdf_bytes)
    return pdf_bytes
