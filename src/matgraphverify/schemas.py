"""Canonical schemas for extracted materials property records and verification results."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class PropertyType(StrEnum):
    """Supported physical/chemical target properties in MatPhysBench v1."""

    BAND_GAP = "band_gap"
    FORMATION_ENERGY = "formation_energy_per_atom"
    BULK_MODULUS = "bulk_modulus"
    DENSITY = "density"


class MethodFidelity(StrEnum):
    """Measurement or computational level of theory associated with a value."""

    EXPERIMENTAL = "experimental"
    DFT_PBE = "dft_pbe"
    DFT_HSE06 = "dft_hse06"
    DFT_SCAN = "dft_scan"
    UNKNOWN = "unknown"


class IssueSeverity(StrEnum):
    """Severity level of a verification diagnostic."""

    ERROR = "error"
    WARNING = "warning"


class VerificationStage(StrEnum):
    """Pipeline stage that emitted a verification issue."""

    UNIT_NORMALIZATION = "unit_normalization"
    DETERMINISTIC_CHEMISTRY = "deterministic_chemistry"
    GNN_PLAUSIBILITY = "gnn_plausibility"


class ExtractedRecord(BaseModel):
    """Structured materials property extraction record with provenance."""

    record_id: str | None = None
    material_name: str
    formula: str | None = None
    smiles: str | None = None
    structure_cif: str | None = None
    structure_dict: dict[str, Any] | None = None
    space_group: str | None = None
    property_type: PropertyType
    value: float
    unit: str
    method_fidelity: MethodFidelity = MethodFidelity.UNKNOWN
    temperature_k: float | None = None
    pressure_gpa: float | None = None
    source_doi: str | None = None
    source_span: str | None = None


class ValidationIssue(BaseModel):
    """Single deterministic or GNN-based discrepancy detected in an extraction."""

    stage: VerificationStage
    severity: IssueSeverity
    code: str
    message: str
    z_score: float | None = None
    expected_interval: tuple[float, float] | None = None


class VerificationResult(BaseModel):
    """End-to-end verification outcome and closed-loop feedback diagnostic."""

    record_id: str | None = None
    is_plausible: bool
    anomaly_score: float = Field(
        description="Higher values indicate higher probability of extraction error."
    )
    canonical_value: float | None = None
    canonical_unit: str
    canonical_formula: str | None = None
    canonical_smiles: str | None = None
    gnn_prediction: float | None = None
    gnn_uncertainty: float | None = None
    expected_interval: tuple[float, float] | None = None
    issues: list[ValidationIssue] = Field(default_factory=list)
    feedback_prompt: str | None = None
