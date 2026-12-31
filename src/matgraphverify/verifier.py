"""Unified neuro-symbolic + GNN verification pipeline and feedback generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from matgraphverify.chemistry import ChemistryResolution, resolve_and_validate_chemistry
from matgraphverify.gnn import (
    CrystalPlausibilityGNN,
    FidelityConformalCalibrator,
    load_verifier_checkpoint,
)
from matgraphverify.graph import (
    GraphData,
    collate_graphs,
    composition_to_graph,
    smiles_to_graph,
    structure_to_graph,
)
from matgraphverify.schemas import (
    ExtractedRecord,
    IssueSeverity,
    MethodFidelity,
    PropertyType,
    ValidationIssue,
    VerificationResult,
    VerificationStage,
)
from matgraphverify.units import normalize_property_value


def build_feedback_prompt(
    record: ExtractedRecord,
    canonical_value: float | None,
    canonical_unit: str,
    issues: list[ValidationIssue],
    expected_interval: tuple[float, float] | None,
) -> str | None:
    """Generate actionable discrepancy diagnostics for closed-loop re-extraction."""
    if not issues:
        return None
    lines = [
        f"Verification flagged {len(issues)} issue(s) for extracted record "
        f"({record.material_name!r}, property={record.property_type.value}, "
        f"raw={record.value} {record.unit}, fidelity={record.method_fidelity.value}):"
    ]
    for issue in issues:
        lines.append(f"- [{issue.severity.value.upper()}][{issue.code}] {issue.message}")
    if expected_interval is not None and canonical_value is not None:
        low, high = expected_interval
        lines.append(
            f"Calibrated graph model expects {record.property_type.value} in "
            f"[{low:.3f}, {high:.3f}] {canonical_unit} "
            f"(got {canonical_value:.3f} {canonical_unit})."
        )
        # Provide targeted physical hypotheses to guide extractor self-correction.
        max_bound = max(abs(low), abs(high))
        is_scale_up = (
            abs(canonical_value) > max(max_bound * 8.0, 20.0)
            and low <= canonical_value / 1000.0 <= high
        )
        is_scale_down = (
            0 < abs(canonical_value) < max(abs(low) * 0.15, 0.05)
            and low <= canonical_value * 1000.0 <= high
        )
        if canonical_value != 0 and (is_scale_up or is_scale_down):
            lines.append(
                "Hypothesis: 1000x unit-prefix error "
                "(e.g., meV vs eV, MPa vs GPa, kg/m^3 vs g/cm^3)."
            )
        elif (
            record.property_type == PropertyType.BAND_GAP
            and record.method_fidelity == MethodFidelity.EXPERIMENTAL
            and canonical_value < low
        ):
            lines.append(
                "Hypothesis: DFT-PBE band gap may have been mislabeled as experimental, "
                "or value belongs to a different polymorph/row in the source table."
            )
        elif (
            record.property_type == PropertyType.BAND_GAP
            and record.method_fidelity == MethodFidelity.DFT_PBE
            and canonical_value > high
        ):
            lines.append(
                "Hypothesis: experimental or hybrid/HSE06 band gap may have been mislabeled as "
                "DFT-PBE, or value belongs to a different table row."
            )
        else:
            lines.append(
                "Hypothesis: value may be misattributed from an adjacent table row/column "
                "or linked to the wrong crystal polymorph."
            )
    lines.append(
        "Re-inspect the source span/table and return the corrected formula, unit, "
        "fidelity, and value."
    )
    return "\n".join(lines)


class MatGraphVerifier:
    """End-to-end verifier combining deterministic domain rules with a calibrated GNN."""

    def __init__(
        self,
        model: CrystalPlausibilityGNN | None = None,
        calibrator: FidelityConformalCalibrator | None = None,
        device: str | torch.device = "cpu",
        deterministic_error_score: float = 20.0,
        formula_predictor: Any | None = None,
    ) -> None:
        self.model = model
        self.calibrator = calibrator or FidelityConformalCalibrator()
        self.device = torch.device(device)
        self.deterministic_error_score = deterministic_error_score
        self.formula_predictor = formula_predictor
        if self.model is not None:
            self.model.to(self.device)
            self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        device: str | torch.device = "cpu",
    ) -> MatGraphVerifier:
        model, calibrator, _meta = load_verifier_checkpoint(Path(checkpoint_dir), device=device)
        return cls(model=model, calibrator=calibrator, device=device)

    @staticmethod
    def _build_graph(record: ExtractedRecord, chem: ChemistryResolution) -> GraphData | None:
        if chem.structure is not None:
            return structure_to_graph(chem.structure)
        if record.smiles and chem.canonical_smiles is not None:
            return smiles_to_graph(chem.canonical_smiles)
        if chem.composition is not None:
            return composition_to_graph(chem.composition)
        return None

    def _predict_raw(
        self,
        graph: GraphData,
        property_type: PropertyType,
    ) -> tuple[float, float] | None:
        if self.model is None or property_type not in self.model.properties:
            return None
        batch = collate_graphs([graph])
        batch.node_feats = batch.node_feats.to(self.device)
        batch.node_weights = batch.node_weights.to(self.device)
        batch.edge_index = batch.edge_index.to(self.device)
        batch.edge_attr = batch.edge_attr.to(self.device)
        batch.batch_index = batch.batch_index.to(self.device)
        with torch.no_grad():
            preds = self.model(batch)
            mean_t, sigma_t = preds[property_type]
            return float(mean_t.item()), float(sigma_t.item())

    def verify(
        self,
        record: ExtractedRecord,
        use_rules: bool = True,
        use_gnn: bool = True,
    ) -> VerificationResult:
        """Verify an ``ExtractedRecord`` and return structured issues + anomaly score."""
        issues: list[ValidationIssue] = []

        # Pre-resolve composition size for kJ/mol -> eV/atom if needed, then full chemistry.
        num_atoms: float | None = None
        chem = resolve_and_validate_chemistry(record, canonical_value=None)
        if chem.composition is not None:
            num_atoms = float(chem.composition.num_atoms)

        norm = normalize_property_value(
            record.property_type,
            record.value,
            record.unit,
            num_atoms_per_formula=num_atoms,
        )
        # Re-run structure-density cross-check once canonical_value is known.
        if use_rules:
            chem = resolve_and_validate_chemistry(record, canonical_value=norm.canonical_value)
            issues.extend(norm.issues)
            issues.extend(chem.issues)

        has_rule_error = any(i.severity == IssueSeverity.ERROR for i in issues)

        gnn_pred: float | None = None
        gnn_sigma: float | None = None
        expected_interval: tuple[float, float] | None = None
        gnn_z: float = 0.0

        if use_gnn and norm.canonical_value is not None:
            raw_pred: tuple[float, float] | None = None
            if self.model is not None:
                graph = self._build_graph(record, chem)
                if graph is not None:
                    raw_pred = self._predict_raw(graph, record.property_type)
            elif self.formula_predictor is not None and chem.composition is not None:
                raw_pred = self.formula_predictor.predict(chem.composition, record.property_type)

            if raw_pred is not None:
                raw_mean, raw_sigma = raw_pred
                gnn_pred, gnn_sigma, expected_interval, gnn_z, within_interval = (
                    self.calibrator.evaluate(
                        record.property_type,
                        record.method_fidelity,
                        norm.canonical_value,
                        raw_mean,
                        raw_sigma,
                    )
                )
                if not within_interval:
                    issues.append(
                        ValidationIssue(
                            stage=VerificationStage.GNN_PLAUSIBILITY,
                            severity=IssueSeverity.ERROR,
                            code="GNN_PLAUSIBILITY_OUTLIER",
                            message=(
                                f"Extracted {record.property_type.value}="
                                f"{norm.canonical_value:.3f} {norm.canonical_unit} lies "
                                f"outside calibrated GNN interval "
                                f"[{expected_interval[0]:.3f}, "
                                f"{expected_interval[1]:.3f}] {norm.canonical_unit} "
                                f"(z={gnn_z:.2f})."
                            ),
                            z_score=gnn_z,
                            expected_interval=expected_interval,
                        )
                    )

        has_any_error = any(i.severity == IssueSeverity.ERROR for i in issues)
        # Continuous anomaly score for ranking / AUROC evaluation:
        # deterministic rule errors get deterministic_error_score + z, GNN scores get z.
        anomaly_score = self.deterministic_error_score + gnn_z if has_rule_error else float(gnn_z)
        feedback = build_feedback_prompt(
            record,
            norm.canonical_value,
            norm.canonical_unit,
            issues,
            expected_interval,
        )
        return VerificationResult(
            record_id=record.record_id,
            is_plausible=not has_any_error,
            anomaly_score=anomaly_score,
            canonical_value=norm.canonical_value,
            canonical_unit=norm.canonical_unit,
            canonical_formula=chem.canonical_formula,
            canonical_smiles=chem.canonical_smiles,
            gnn_prediction=gnn_pred,
            gnn_uncertainty=gnn_sigma,
            expected_interval=expected_interval,
            issues=issues,
            feedback_prompt=feedback,
        )
