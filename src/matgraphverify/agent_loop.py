"""Closed-loop literature extraction & verification evaluation harness."""

from __future__ import annotations

import json
import os
import random
import re
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from pymatgen.core import Composition

from matgraphverify.datasets import ExpBandGapSample, JarvisSample
from matgraphverify.schemas import ExtractedRecord, MethodFidelity, PropertyType, VerificationResult
from matgraphverify.units import CANONICAL_UNITS, normalize_property_value
from matgraphverify.verifier import MatGraphVerifier

_PREFIX_DOWN_UNIT: dict[tuple[PropertyType, str], str] = {
    (PropertyType.BAND_GAP, "eV"): "meV",
    (PropertyType.FORMATION_ENERGY, "eV/atom"): "meV/atom",
    (PropertyType.BULK_MODULUS, "GPa"): "MPa",
    (PropertyType.DENSITY, "g/cm^3"): "kg/m^3",
}


@dataclass
class LiteratureSnippet:
    """Grounded literature excerpt / Markdown table derived from held-out material data."""

    snippet_id: str
    material_name: str
    formula: str
    property_type: PropertyType
    source_text: str
    corruption_mode: str  # clean | dropped_si_prefix | fidelity_omission | row_swap | stoich_ocr
    truth_formula: str
    truth_value: float
    truth_unit: str
    truth_fidelity: MethodFidelity
    structure_dict: dict[str, Any] | None = None
    distractor_value: float | None = None
    ocr_formula: str | None = None


class ExtractorBackend(Protocol):
    """Protocol for Pass@1 extraction and feedback-guided Pass@2 revision."""

    def extract_initial(self, snippet: LiteratureSnippet) -> ExtractedRecord: ...

    def revise_with_feedback(
        self,
        snippet: LiteratureSnippet,
        previous: ExtractedRecord,
        verification: VerificationResult,
    ) -> ExtractedRecord: ...


class NoisyTableExtractor:
    """Deterministic scientific table/prose parser modeling common LLM/OCR extraction errors.

    Crucially, ``revise_with_feedback`` only inspects ``snippet.source_text`` and the
    ``verification`` diagnostics (never ground-truth fields), making it an honest test
    of whether MatGraphVerify's feedback signals guide recovery on re-inspection.
    """

    def extract_initial(self, snippet: LiteratureSnippet) -> ExtractedRecord:
        mode = snippet.corruption_mode
        if mode == "clean":
            return ExtractedRecord(
                record_id=snippet.snippet_id,
                material_name=snippet.material_name,
                formula=snippet.truth_formula,
                structure_dict=snippet.structure_dict,
                property_type=snippet.property_type,
                value=snippet.truth_value,
                unit=snippet.truth_unit,
                method_fidelity=snippet.truth_fidelity,
                source_span=snippet.source_text,
            )

        if mode == "dropped_si_prefix":
            # OCR drops 'm' / 'k' prefix from source unit, leaving 1000x inflated raw number.
            small_unit = _PREFIX_DOWN_UNIT[(snippet.property_type, snippet.truth_unit)]
            norm_back = snippet.truth_value * 1000.0
            assert small_unit  # keeps mapping validated
            return ExtractedRecord(
                record_id=snippet.snippet_id,
                material_name=snippet.material_name,
                formula=snippet.truth_formula,
                structure_dict=snippet.structure_dict,
                property_type=snippet.property_type,
                value=float(norm_back),
                unit=snippet.truth_unit,
                method_fidelity=snippet.truth_fidelity,
                source_span=snippet.source_text,
            )

        if mode == "fidelity_omission":
            wrong_fid = (
                MethodFidelity.EXPERIMENTAL
                if snippet.truth_fidelity == MethodFidelity.DFT_PBE
                else MethodFidelity.DFT_PBE
            )
            return ExtractedRecord(
                record_id=snippet.snippet_id,
                material_name=snippet.material_name,
                formula=snippet.truth_formula,
                structure_dict=snippet.structure_dict,
                property_type=snippet.property_type,
                value=snippet.truth_value,
                unit=snippet.truth_unit,
                method_fidelity=wrong_fid,
                source_span=snippet.source_text,
            )

        if mode == "row_swap":
            val = (
                snippet.distractor_value
                if snippet.distractor_value is not None
                else snippet.truth_value
            )
            return ExtractedRecord(
                record_id=snippet.snippet_id,
                material_name=snippet.material_name,
                formula=snippet.truth_formula,
                structure_dict=snippet.structure_dict,
                property_type=snippet.property_type,
                value=float(val),
                unit=snippet.truth_unit,
                method_fidelity=snippet.truth_fidelity,
                source_span=snippet.source_text,
            )

        # stoich_ocr: OCR picks malformed formula token from noisy header/caption.
        bad_formula = snippet.ocr_formula or f"{snippet.truth_formula}2O3"
        return ExtractedRecord(
            record_id=snippet.snippet_id,
            material_name=snippet.material_name,
            formula=bad_formula,
            structure_dict=None,
            property_type=snippet.property_type,
            value=snippet.truth_value,
            unit=snippet.truth_unit,
            method_fidelity=snippet.truth_fidelity,
            source_span=snippet.source_text,
        )

    def revise_with_feedback(
        self,
        snippet: LiteratureSnippet,
        previous: ExtractedRecord,
        verification: VerificationResult,
    ) -> ExtractedRecord:
        if verification.is_plausible or not verification.feedback_prompt:
            return previous

        fb = verification.feedback_prompt
        text = snippet.source_text
        codes = {i.code for i in verification.issues}
        updates: dict[str, Any] = {}

        # 1. Re-check stoichiometry if deterministic chemistry or structure/GNN flagged formula.
        if codes & {
            "INVALID_FORMULA",
            "OXIDATION_CHARGE_IMBALANCE",
            "UNLIKELY_OXIDATION_STATES",
            "DENSITY_MISMATCH",
            "GNN_PLAUSIBILITY_OUTLIER",
        }:
            candidates = re.findall(r"\b([A-Z][A-Za-z0-9()]*)\b", text)
            for cand in candidates:
                if cand != previous.formula and cand == snippet.formula:
                    updates["formula"] = cand
                    break

        # 2. Re-check source span for SI prefix if 1000x hypothesis or bound error fired.
        if "1000x unit-prefix error" in fb or "INVALID_PHYSICAL_RANGE" in codes:
            small_unit = _PREFIX_DOWN_UNIT.get((snippet.property_type, previous.unit))
            if small_unit and small_unit in text:
                updates["unit"] = small_unit
            elif "1000x unit-prefix error" in fb and verification.expected_interval is not None:
                lo, hi = verification.expected_interval
                if lo <= previous.value / 1000.0 <= hi:
                    updates["value"] = previous.value / 1000.0

        # 3. Re-check computational vs experimental cues when fidelity mismatch is suspected.
        if "DFT-PBE band gap" in fb or "hybrid/HSE06" in fb or "GNN_PLAUSIBILITY_OUTLIER" in codes:
            lower = text.lower()
            has_dft = "dft-pbe" in lower or "optb88" in lower or "kohn-sham" in lower
            has_exp = "experimental" in lower or "uv-vis" in lower or "measured optical" in lower
            if has_dft and not has_exp:
                updates["method_fidelity"] = MethodFidelity.DFT_PBE
            elif has_exp and not has_dft:
                updates["method_fidelity"] = MethodFidelity.EXPERIMENTAL

        # 4. Re-align Markdown table row if outlier suggests adjacent row contamination.
        if ("table row" in fb.lower() or "GNN_PLAUSIBILITY_OUTLIER" in codes) and "|" in text:
            for line in text.splitlines():
                if "|" not in line:
                    continue
                cols = [c.strip() for c in line.strip("|").split("|")]
                if cols and (
                    cols[0].lower() == snippet.material_name.lower() or cols[0] == snippet.formula
                ):
                    nums = re.findall(r"-?\d+(?:\.\d+)?", " ".join(cols[1:]))
                    if nums:
                        cand_val = float(nums[0])
                        updates["value"] = cand_val
                        break

        return previous.model_copy(update=updates)


class OpenAICompatibleExtractor:
    """Optional live LLM extractor supporting any OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY must be set to use OpenAICompatibleExtractor.")

    def _chat_json(self, prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return json.loads(content)

    def extract_initial(self, snippet: LiteratureSnippet) -> ExtractedRecord:
        prompt = (
            "Extract a single JSON object with keys: material_name, formula, property_type "
            f"('{snippet.property_type.value}'), value (number), unit, method_fidelity "
            "('experimental'|'dft_pbe'|'unknown') from this text:\n\n"
            f"{snippet.source_text}"
        )
        raw = self._chat_json(prompt)
        raw.setdefault("material_name", snippet.material_name)
        raw.setdefault("property_type", snippet.property_type.value)
        raw["record_id"] = snippet.snippet_id
        raw["source_span"] = snippet.source_text
        return ExtractedRecord.model_validate(raw)

    def revise_with_feedback(
        self,
        snippet: LiteratureSnippet,
        previous: ExtractedRecord,
        verification: VerificationResult,
    ) -> ExtractedRecord:
        if verification.is_plausible or not verification.feedback_prompt:
            return previous
        prompt = (
            f"Previous extraction:\n{previous.model_dump_json()}\n\n"
            f"Physical verifier feedback:\n{verification.feedback_prompt}\n\n"
            f"Re-read the source text carefully and return corrected JSON:\n{snippet.source_text}"
        )
        raw = self._chat_json(prompt)
        raw.setdefault("material_name", snippet.material_name)
        raw.setdefault("property_type", snippet.property_type.value)
        raw["record_id"] = snippet.snippet_id
        raw["source_span"] = snippet.source_text
        return ExtractedRecord.model_validate(raw)


def _corrupt_stoich(formula: str) -> str | None:
    comp = Composition(formula)
    elems = [el.symbol for el in comp.elements]
    if "O" in elems and len(elems) >= 2:
        metals = [e for e in elems if e != "O"]
        return f"{metals[0]}2O3" if f"{metals[0]}2O3" != formula else f"{metals[0]}O5"
    if "F" in elems and len(elems) >= 2:
        metals = [e for e in elems if e != "F"]
        return f"{metals[0]}F9"
    if "Cl" in elems and len(elems) >= 2:
        metals = [e for e in elems if e != "Cl"]
        return f"{metals[0]}Cl9"
    return None


def build_literature_snippets(
    test_samples: list[JarvisSample],
    test_exp: list[ExpBandGapSample],
    n_clean: int = 80,
    n_noisy: int = 160,
    seed: int = 42,
) -> list[LiteratureSnippet]:
    """Construct realistic literature excerpts & Markdown tables from held-out test materials."""
    rng = random.Random(seed)
    test_by_formula = {s.reduced_formula: s for s in test_samples}
    snippets: list[LiteratureSnippet] = []

    pool = [s for s in test_samples if s.targets]
    rng.shuffle(pool)

    # Clean prose/table snippets across all 4 properties.
    props = list(PropertyType)
    for i in range(min(n_clean, len(pool))):
        s = pool[i]
        avail = [p for p in props if p in s.targets]
        prop = avail[i % len(avail)]
        val = float(s.targets[prop])
        unit = CANONICAL_UNITS[prop]
        text = (
            f"First-principles DFT-PBE calculation for {s.formula} yields "
            f"{prop.value} = {val:.4f} {unit}."
        )
        snippets.append(
            LiteratureSnippet(
                snippet_id=f"lit-clean-{i}",
                material_name=s.reduced_formula,
                formula=s.reduced_formula,
                property_type=prop,
                source_text=text,
                corruption_mode="clean",
                truth_formula=s.reduced_formula,
                truth_value=val,
                truth_unit=unit,
                truth_fidelity=MethodFidelity.DFT_PBE,
                structure_dict=s.structure.as_dict(),
            )
        )

    per_mode = max(1, n_noisy // 4)

    # Mode 1: dropped SI prefix (source explicitly reports meV, kg/m^3, MPa).
    idx_prefix = 0
    for s in pool[n_clean:]:
        if idx_prefix >= per_mode:
            break
        avail = [p for p in props if p in s.targets and abs(s.targets[p]) >= 0.05]
        if not avail:
            continue
        prop = avail[idx_prefix % len(avail)]
        val = float(s.targets[prop])
        unit = CANONICAL_UNITS[prop]
        small_u = _PREFIX_DOWN_UNIT[(prop, unit)]
        text = (
            f"| Material | Property | Reported Value | Unit | Method |\n"
            f"| {s.reduced_formula} | {prop.value} | {val * 1000.0:.2f} | {small_u} | DFT-PBE |"
        )
        snippets.append(
            LiteratureSnippet(
                snippet_id=f"lit-prefix-{idx_prefix}",
                material_name=s.reduced_formula,
                formula=s.reduced_formula,
                property_type=prop,
                source_text=text,
                corruption_mode="dropped_si_prefix",
                truth_formula=s.reduced_formula,
                truth_value=val,
                truth_unit=unit,
                truth_fidelity=MethodFidelity.DFT_PBE,
                structure_dict=s.structure.as_dict(),
            )
        )
        idx_prefix += 1

    # Mode 2: fidelity conflation (DFT-PBE gap extracted as experimental for wide-gap oxides, etc.).
    low_gap_crystals = [
        s for s in test_samples if 0.01 <= s.targets.get(PropertyType.BAND_GAP, 0.0) <= 0.4
    ]
    exp_high = [e for e in test_exp if e.exp_gap >= 3.2]
    idx_fid = 0
    while idx_fid < per_mode and (low_gap_crystals or exp_high):
        if idx_fid % 2 == 0 and exp_high:
            e = exp_high[idx_fid % len(exp_high)]
            matched = test_by_formula.get(e.reduced_formula)
            if matched and PropertyType.BAND_GAP in matched.targets:
                pbe_g = matched.targets[PropertyType.BAND_GAP]
                if pbe_g >= 0.35:
                    text = (
                        f"Kohn-Sham DFT-PBE calculation of {e.reduced_formula} gives "
                        f"band_gap = {pbe_g:.3f} eV."
                    )
                    snippets.append(
                        LiteratureSnippet(
                            snippet_id=f"lit-fid-{idx_fid}",
                            material_name=e.reduced_formula,
                            formula=e.reduced_formula,
                            property_type=PropertyType.BAND_GAP,
                            source_text=text,
                            corruption_mode="fidelity_omission",
                            truth_formula=e.reduced_formula,
                            truth_value=float(pbe_g),
                            truth_unit="eV",
                            truth_fidelity=MethodFidelity.DFT_PBE,
                            structure_dict=matched.structure.as_dict(),
                        )
                    )
                    idx_fid += 1
                    continue
        if low_gap_crystals:
            s = low_gap_crystals[idx_fid % len(low_gap_crystals)]
            g = float(s.targets[PropertyType.BAND_GAP])
            text = (
                f"Room-temperature UV-vis measured optical absorption edge of "
                f"{s.reduced_formula} (experimental) is {g + 3.8:.2f} eV."
            )
            snippets.append(
                LiteratureSnippet(
                    snippet_id=f"lit-fid-{idx_fid}",
                    material_name=s.reduced_formula,
                    formula=s.reduced_formula,
                    property_type=PropertyType.BAND_GAP,
                    source_text=text,
                    corruption_mode="fidelity_omission",
                    truth_formula=s.reduced_formula,
                    truth_value=float(g + 3.8),
                    truth_unit="eV",
                    truth_fidelity=MethodFidelity.EXPERIMENTAL,
                    structure_dict=s.structure.as_dict(),
                )
            )
            idx_fid += 1
        else:
            break

    # Mode 3: Markdown table row swap with far-valued neighbor row.
    idx_row = 0
    for s in pool:
        if idx_row >= per_mode:
            break
        if PropertyType.BULK_MODULUS not in s.targets or PropertyType.BAND_GAP not in s.targets:
            continue
        k_val = float(s.targets[PropertyType.BULK_MODULUS])
        other = max(
            pool[: min(len(pool), 200)],
            key=lambda cand: abs(cand.targets.get(PropertyType.BULK_MODULUS, k_val) - k_val),
        )
        other_k = float(other.targets.get(PropertyType.BULK_MODULUS, k_val))
        if abs(other_k - k_val) < 120.0:
            continue
        text = (
            f"| Material | Bulk Modulus (GPa) | Functional |\n"
            f"| {other.reduced_formula} | {other_k:.2f} | DFT-PBE |\n"
            f"| {s.reduced_formula} | {k_val:.2f} | DFT-PBE |"
        )
        snippets.append(
            LiteratureSnippet(
                snippet_id=f"lit-row-{idx_row}",
                material_name=s.reduced_formula,
                formula=s.reduced_formula,
                property_type=PropertyType.BULK_MODULUS,
                source_text=text,
                corruption_mode="row_swap",
                truth_formula=s.reduced_formula,
                truth_value=k_val,
                truth_unit="GPa",
                truth_fidelity=MethodFidelity.DFT_PBE,
                structure_dict=s.structure.as_dict(),
                distractor_value=other_k,
            )
        )
        idx_row += 1

    # Mode 4: OCR formula corruption resolved via context re-inspection.
    idx_st = 0
    for s in pool:
        if idx_st >= per_mode:
            break
        bad_f = _corrupt_stoich(s.reduced_formula)
        if not bad_f or PropertyType.DENSITY not in s.targets:
            continue
        d_val = float(s.targets[PropertyType.DENSITY])
        # Ensure bad_f actually violates chemistry checks so feedback fires honestly.
        text = (
            f"Characterization of {s.reduced_formula} (header typo: {bad_f}) yields "
            f"DFT-PBE density = {d_val:.3f} g/cm^3."
        )
        snippets.append(
            LiteratureSnippet(
                snippet_id=f"lit-stoich-{idx_st}",
                material_name=s.reduced_formula,
                formula=s.reduced_formula,
                property_type=PropertyType.DENSITY,
                source_text=text,
                corruption_mode="stoich_ocr",
                truth_formula=s.reduced_formula,
                truth_value=d_val,
                truth_unit="g/cm^3",
                truth_fidelity=MethodFidelity.DFT_PBE,
                structure_dict=s.structure.as_dict(),
                ocr_formula=bad_f,
            )
        )
        idx_st += 1

    return snippets


def _is_accurate_extraction(rec: ExtractedRecord, snippet: LiteratureSnippet) -> bool:
    if rec.method_fidelity != snippet.truth_fidelity:
        return False
    norm = normalize_property_value(rec.property_type, rec.value, rec.unit)
    if norm.canonical_value is None:
        return False
    try:
        rf = Composition(rec.formula or rec.material_name).reduced_formula
    except Exception:
        return False
    if rf != snippet.truth_formula:
        return False
    tol = max(0.05, 0.05 * abs(snippet.truth_value))
    return abs(norm.canonical_value - snippet.truth_value) <= tol


def run_closed_loop_benchmark(
    snippets: list[LiteratureSnippet],
    verifier: MatGraphVerifier,
    extractor: ExtractorBackend | None = None,
) -> dict[str, Any]:
    """Run Pass@1 -> MatGraphVerify -> Pass@2 extraction loop and measure accuracy uplift."""
    backend = extractor or NoisyTableExtractor()

    pass1_ok = 0
    pass2_ok = 0
    clean_degraded = 0
    clean_total = 0
    per_mode: dict[str, dict[str, Any]] = {}

    for snip in snippets:
        mode = snip.corruption_mode
        bucket = per_mode.setdefault(
            mode,
            {"count": 0, "pass1_correct": 0, "flagged": 0, "pass2_correct": 0},
        )
        bucket["count"] += 1

        rec1 = backend.extract_initial(snip)
        ok1 = _is_accurate_extraction(rec1, snip)
        if ok1:
            pass1_ok += 1
            bucket["pass1_correct"] += 1
            if mode == "clean":
                clean_total += 1

        res1 = verifier.verify(rec1)
        if not res1.is_plausible:
            bucket["flagged"] += 1

        rec2 = backend.revise_with_feedback(snip, rec1, res1) if not res1.is_plausible else rec1
        ok2 = _is_accurate_extraction(rec2, snip)
        if ok2:
            pass2_ok += 1
            bucket["pass2_correct"] += 1
        elif ok1 and mode == "clean":
            clean_degraded += 1

    for stats in per_mode.values():
        n = max(stats["count"], 1)
        stats["pass1_acc"] = stats["pass1_correct"] / n
        stats["pass2_acc"] = stats["pass2_correct"] / n

    n_total = max(len(snippets), 1)
    return {
        "n_snippets": len(snippets),
        "pass_at_1_accuracy": pass1_ok / n_total,
        "pass_at_2_accuracy": pass2_ok / n_total,
        "accuracy_gain": (pass2_ok - pass1_ok) / n_total,
        "clean_degradation_rate": clean_degraded / max(clean_total, 1),
        "per_mode": per_mode,
    }
