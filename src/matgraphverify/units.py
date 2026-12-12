"""Scientific unit normalization and physical-range checking for materials properties."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pint

from matgraphverify.schemas import IssueSeverity, PropertyType, ValidationIssue, VerificationStage

_UREG = pint.UnitRegistry()
_UREG.define("atom = [particle_count]")

CANONICAL_UNITS: dict[PropertyType, str] = {
    PropertyType.BAND_GAP: "eV",
    PropertyType.FORMATION_ENERGY: "eV/atom",
    PropertyType.BULK_MODULUS: "GPa",
    PropertyType.DENSITY: "g/cm^3",
}

_PHYSICAL_BOUNDS: dict[PropertyType, tuple[float, float]] = {
    PropertyType.BAND_GAP: (0.0, 20.0),
    PropertyType.FORMATION_ENERGY: (-15.0, 5.0),
    PropertyType.BULK_MODULUS: (0.1, 1000.0),
    PropertyType.DENSITY: (0.05, 25.0),
}

_UNIT_ALIASES: dict[str, str] = {
    "ev": "eV",
    "mev": "meV",
    "ev/atom": "eV / atom",
    "mev/atom": "meV / atom",
    "gpa": "GPa",
    "mpa": "MPa",
    "kbar": "kilobar",
    "g/cc": "g / cm^3",
    "g/cm3": "g / cm^3",
    "g cm-3": "g / cm^3",
    "g/cm^3": "g / cm^3",
    "kg/m3": "kg / m^3",
    "kg/m^3": "kg / m^3",
    "kj/mol": "kJ / mol",
}


@dataclass(frozen=True)
class UnitNormalizationResult:
    """Result of normalizing an extracted numeric value and unit."""

    canonical_value: float | None
    canonical_unit: str
    issues: list[ValidationIssue]


def _normalize_unit_text(raw_unit: str) -> str:
    cleaned = " ".join(raw_unit.strip().split())
    return _UNIT_ALIASES.get(cleaned.lower(), cleaned)


def normalize_property_value(
    property_type: PropertyType,
    value: float,
    raw_unit: str,
    num_atoms_per_formula: float | None = None,
) -> UnitNormalizationResult:
    """Convert ``(value, raw_unit)`` to canonical property units and check physical bounds."""
    canonical_unit = CANONICAL_UNITS[property_type]
    issues: list[ValidationIssue] = []

    if not math.isfinite(value):
        issues.append(
            ValidationIssue(
                stage=VerificationStage.UNIT_NORMALIZATION,
                severity=IssueSeverity.ERROR,
                code="NON_FINITE_VALUE",
                message=f"Extracted value {value!r} for {property_type.value} is not finite.",
            )
        )
        return UnitNormalizationResult(None, canonical_unit, issues)

    unit_str = _normalize_unit_text(raw_unit)
    if not unit_str:
        issues.append(
            ValidationIssue(
                stage=VerificationStage.UNIT_NORMALIZATION,
                severity=IssueSeverity.ERROR,
                code="MISSING_UNIT",
                message=f"Missing unit for {property_type.value}.",
            )
        )
        return UnitNormalizationResult(None, canonical_unit, issues)

    try:
        qty = _UREG.Quantity(value, unit_str)
    except Exception as exc:
        issues.append(
            ValidationIssue(
                stage=VerificationStage.UNIT_NORMALIZATION,
                severity=IssueSeverity.ERROR,
                code="UNPARSABLE_UNIT",
                message=f"Could not parse unit {raw_unit!r}: {exc}",
            )
        )
        return UnitNormalizationResult(None, canonical_unit, issues)

    # Formation energy in eV/atom vs kJ/mol or eV/formula-unit
    canonical_val: float | None = None
    if property_type == PropertyType.FORMATION_ENERGY:
        target = _UREG.Quantity(1.0, "eV / atom")
        if qty.is_compatible_with(target):
            canonical_val = float(qty.to("eV / atom").magnitude)
        elif qty.is_compatible_with(_UREG.Quantity(1.0, "eV")):
            # Common literature omission: eV reported when eV/atom is intended,
            # or formula-unit energy if num_atoms_per_formula is known.
            ev_val = float(qty.to("eV").magnitude)
            if num_atoms_per_formula and num_atoms_per_formula > 1:
                issues.append(
                    ValidationIssue(
                        stage=VerificationStage.UNIT_NORMALIZATION,
                        severity=IssueSeverity.WARNING,
                        code="AMBIGUOUS_PER_ATOM_UNIT",
                        message=(
                            f"Unit {raw_unit!r} lacks '/atom'; treating as eV/atom without"
                            " dividing by formula size."
                        ),
                    )
                )
            canonical_val = ev_val
        elif qty.is_compatible_with(_UREG.Quantity(1.0, "kJ / mol")):
            # 1 eV/particle = 96.48533212 kJ/mol
            ev_per_fu = float((qty / _UREG.avogadro_constant).to("eV").magnitude)
            if num_atoms_per_formula and num_atoms_per_formula > 0:
                canonical_val = ev_per_fu / num_atoms_per_formula
            else:
                canonical_val = ev_per_fu
        else:
            issues.append(
                ValidationIssue(
                    stage=VerificationStage.UNIT_NORMALIZATION,
                    severity=IssueSeverity.ERROR,
                    code="UNIT_DIMENSION_MISMATCH",
                    message=(
                        f"Unit {raw_unit!r} is incompatible with {property_type.value}"
                        f" (expected {canonical_unit})."
                    ),
                )
            )
            return UnitNormalizationResult(None, canonical_unit, issues)
    else:
        target_unit = _UREG.Unit(canonical_unit)
        if not qty.is_compatible_with(target_unit):
            issues.append(
                ValidationIssue(
                    stage=VerificationStage.UNIT_NORMALIZATION,
                    severity=IssueSeverity.ERROR,
                    code="UNIT_DIMENSION_MISMATCH",
                    message=(
                        f"Unit {raw_unit!r} is incompatible with {property_type.value}"
                        f" (expected {canonical_unit})."
                    ),
                )
            )
            return UnitNormalizationResult(None, canonical_unit, issues)
        canonical_val = float(qty.to(target_unit).magnitude)

    low, high = _PHYSICAL_BOUNDS[property_type]
    if canonical_val < low or canonical_val > high:
        issues.append(
            ValidationIssue(
                stage=VerificationStage.UNIT_NORMALIZATION,
                severity=IssueSeverity.ERROR,
                code="INVALID_PHYSICAL_RANGE",
                message=(
                    f"Normalized {property_type.value}={canonical_val:.4g} {canonical_unit}"
                    f" falls outside physical bounds [{low}, {high}] {canonical_unit}."
                ),
            )
        )

    return UnitNormalizationResult(canonical_val, canonical_unit, issues)
