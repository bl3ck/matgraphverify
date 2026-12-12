"""Deterministic pymatgen + RDKit stoichiometry, valence, and structure validation."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pymatgen.core import Composition, DummySpecies, Element, Species, Structure
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from matgraphverify.schemas import (
    ExtractedRecord,
    IssueSeverity,
    PropertyType,
    ValidationIssue,
    VerificationStage,
)

# Conservative volume per atom range (Å^3/atom) covering dense ceramics to porous crystals.
_MIN_VOL_PER_ATOM = 4.0
_MAX_VOL_PER_ATOM = 120.0
_FIXED_CATIONS = frozenset({"Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba", "Al"})
_SIMPLE_ANIONS = frozenset({"O", "F", "Cl", "Br", "I"})


@dataclass
class ChemistryResolution:
    """Resolved chemical identity and deterministic domain-rule diagnostics."""

    composition: Composition | None
    structure: Structure | None
    canonical_formula: str | None
    canonical_smiles: str | None
    issues: list[ValidationIssue]


def _has_dummy_species(comp: Composition) -> bool:
    for el in comp.elements:
        if isinstance(el, DummySpecies):
            return True
        if isinstance(el, Species) and isinstance(el.element, DummySpecies):
            return True
        if not isinstance(el, (Element, Species)):
            return True
    return False


def _all_metallic(comp: Composition) -> bool:
    return all(
        getattr(el, "is_metal", False) or getattr(el, "is_metalloid", False) for el in comp.elements
    )


def resolve_and_validate_chemistry(
    record: ExtractedRecord,
    canonical_value: float | None = None,
) -> ChemistryResolution:
    """Resolve formula/SMILES/structure and run deterministic chemical checks."""
    issues: list[ValidationIssue] = []
    composition: Composition | None = None
    structure: Structure | None = None
    canonical_formula: str | None = None
    canonical_smiles: str | None = None

    # 1. Resolve crystal structure if provided.
    if record.structure_dict is not None:
        try:
            structure = Structure.from_dict(record.structure_dict)
        except Exception as exc:
            issues.append(
                ValidationIssue(
                    stage=VerificationStage.DETERMINISTIC_CHEMISTRY,
                    severity=IssueSeverity.ERROR,
                    code="INVALID_STRUCTURE",
                    message=f"Could not parse structure_dict: {exc}",
                )
            )
    elif record.structure_cif is not None:
        try:
            structure = Structure.from_str(record.structure_cif, fmt="cif")
        except Exception as exc:
            issues.append(
                ValidationIssue(
                    stage=VerificationStage.DETERMINISTIC_CHEMISTRY,
                    severity=IssueSeverity.ERROR,
                    code="INVALID_STRUCTURE",
                    message=f"Could not parse structure_cif: {exc}",
                )
            )

    if structure is not None:
        composition = structure.composition
        canonical_formula = composition.reduced_formula
        if not math.isfinite(structure.volume) or structure.volume <= 0:
            issues.append(
                ValidationIssue(
                    stage=VerificationStage.DETERMINISTIC_CHEMISTRY,
                    severity=IssueSeverity.ERROR,
                    code="INVALID_CELL_VOLUME",
                    message=f"Crystal volume {structure.volume} is non-positive.",
                )
            )
        else:
            vol_per_atom = structure.volume / len(structure)
            if vol_per_atom < _MIN_VOL_PER_ATOM or vol_per_atom > _MAX_VOL_PER_ATOM:
                issues.append(
                    ValidationIssue(
                        stage=VerificationStage.DETERMINISTIC_CHEMISTRY,
                        severity=IssueSeverity.ERROR,
                        code="IMPLAUSIBLE_ATOMIC_VOLUME",
                        message=(
                            f"Volume per atom {vol_per_atom:.2f} Å^3/atom is outside"
                            f" [{_MIN_VOL_PER_ATOM}, {_MAX_VOL_PER_ATOM}]."
                        ),
                    )
                )

        if (
            record.property_type == PropertyType.DENSITY
            and canonical_value is not None
            and structure.density > 0
        ):
            rel_diff = abs(canonical_value - structure.density) / structure.density
            if rel_diff > 0.25:
                issues.append(
                    ValidationIssue(
                        stage=VerificationStage.DETERMINISTIC_CHEMISTRY,
                        severity=IssueSeverity.ERROR,
                        code="STRUCTURE_DENSITY_MISMATCH",
                        message=(
                            f"Extracted density {canonical_value:.3f} g/cm^3 disagrees with"
                            f" resolved crystal density {structure.density:.3f} g/cm^3"
                            f" ({rel_diff:.0%} difference)."
                        ),
                    )
                )

    # 2. Resolve and cross-check formula string.
    if record.formula:
        try:
            parsed_comp = Composition(record.formula)
            if (
                len(parsed_comp) == 0
                or _has_dummy_species(parsed_comp)
                or any(not math.isfinite(amt) or amt <= 0 for amt in parsed_comp.values())
            ):
                raise ValueError("Formula contains unknown, empty, or non-positive species.")
            if composition is not None and (
                parsed_comp.reduced_composition != composition.reduced_composition
            ):
                issues.append(
                    ValidationIssue(
                        stage=VerificationStage.DETERMINISTIC_CHEMISTRY,
                        severity=IssueSeverity.ERROR,
                        code="FORMULA_STRUCTURE_MISMATCH",
                        message=(
                            f"Extracted formula {record.formula!r} ({parsed_comp.reduced_formula})"
                            f" does not match resolved structure {composition.reduced_formula}."
                        ),
                    )
                )
            elif composition is None:
                composition = parsed_comp
                canonical_formula = parsed_comp.reduced_formula
        except Exception as exc:
            issues.append(
                ValidationIssue(
                    stage=VerificationStage.DETERMINISTIC_CHEMISTRY,
                    severity=IssueSeverity.ERROR,
                    code="INVALID_FORMULA",
                    message=f"Invalid chemical formula {record.formula!r}: {exc}",
                )
            )

    # 3. Resolve SMILES via RDKit if provided.
    if record.smiles:
        mol = Chem.MolFromSmiles(record.smiles)
        if mol is None:
            issues.append(
                ValidationIssue(
                    stage=VerificationStage.DETERMINISTIC_CHEMISTRY,
                    severity=IssueSeverity.ERROR,
                    code="INVALID_SMILES",
                    message=f"RDKit failed to parse/sanitize SMILES {record.smiles!r}.",
                )
            )
        else:
            canonical_smiles = Chem.MolToSmiles(mol)
            rdkit_formula = rdMolDescriptors.CalcMolFormula(mol)
            if composition is not None:
                try:
                    rdkit_comp = Composition(rdkit_formula)
                    if rdkit_comp.reduced_composition != composition.reduced_composition:
                        issues.append(
                            ValidationIssue(
                                stage=VerificationStage.DETERMINISTIC_CHEMISTRY,
                                severity=IssueSeverity.ERROR,
                                code="FORMULA_SMILES_MISMATCH",
                                message=(
                                    f"SMILES formula {rdkit_formula} disagrees with extracted"
                                    f" formula {composition.reduced_formula}."
                                ),
                            )
                        )
                except Exception:
                    pass
            else:
                try:
                    composition = Composition(rdkit_formula)
                    canonical_formula = composition.reduced_formula
                except Exception:
                    pass

    # 4. Oxidation-state charge-balance check for non-metallic inorganic compounds.
    if (
        composition is not None
        and record.smiles is None
        and 1 < len(composition.elements) <= 4
        and not _all_metallic(composition)
        and all(abs(v - round(v)) < 1e-3 for v in composition.values())
    ):
        try:
            guesses = composition.oxi_state_guesses(max_sites=-1)
            if not guesses:
                syms = {el.symbol for el in composition.elements}
                is_strict_ionic = len(syms) <= 3 and syms <= (_FIXED_CATIONS | _SIMPLE_ANIONS)
                has_both = bool(syms & _FIXED_CATIONS) and bool(syms & _SIMPLE_ANIONS)
                if is_strict_ionic and has_both:
                    issues.append(
                        ValidationIssue(
                            stage=VerificationStage.DETERMINISTIC_CHEMISTRY,
                            severity=IssueSeverity.ERROR,
                            code="OXIDATION_CHARGE_IMBALANCE",
                            message=(
                                f"Fixed-valence ionic stoichiometry {composition.reduced_formula}"
                                " fails oxidation-state charge balance."
                            ),
                        )
                    )
                else:
                    issues.append(
                        ValidationIssue(
                            stage=VerificationStage.DETERMINISTIC_CHEMISTRY,
                            severity=IssueSeverity.WARNING,
                            code="UNLIKELY_OXIDATION_STATES",
                            message=(
                                f"No common charge-balanced oxidation states found for"
                                f" {composition.reduced_formula}; verify stoichiometry."
                            ),
                        )
                    )
        except Exception:
            pass

    return ChemistryResolution(
        composition=composition,
        structure=structure,
        canonical_formula=canonical_formula,
        canonical_smiles=canonical_smiles,
        issues=issues,
    )
