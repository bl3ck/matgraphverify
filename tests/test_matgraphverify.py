"""Tests for unit normalization, deterministic chemistry, graphs, GNN, and MatPhysBench."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from pymatgen.core import Composition, Lattice, Structure

from matgraphverify.agent_loop import build_literature_snippets, run_closed_loop_benchmark
from matgraphverify.benchmark import (
    build_matphysbench_v1,
    evaluate_composition_ridge_baseline,
    evaluate_conformal_coverage,
    evaluate_matphysbench,
    evaluate_modality_ablation,
    evaluate_operating_points,
)
from matgraphverify.chemistry import resolve_and_validate_chemistry
from matgraphverify.cli import main as cli_main
from matgraphverify.datasets import ExpBandGapSample, JarvisSample, split_by_reduced_formula
from matgraphverify.gnn import (
    CrystalPlausibilityGNN,
    FidelityConformalCalibrator,
    load_verifier_checkpoint,
    save_verifier_checkpoint,
)
from matgraphverify.graph import (
    EDGE_FEAT_DIM,
    ELEMENT_FEAT_DIM,
    collate_graphs,
    composition_to_graph,
    smiles_to_graph,
    structure_to_graph,
)
from matgraphverify.schemas import ExtractedRecord, MethodFidelity, PropertyType
from matgraphverify.server import load_app_state, make_handler
from matgraphverify.units import normalize_property_value
from matgraphverify.verifier import MatGraphVerifier


def _make_rocksalt_structure(cation: str = "Na", anion: str = "Cl", a: float = 5.64) -> Structure:
    return Structure(
        Lattice.cubic(a),
        [cation, anion],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )


def test_unit_normalization_and_bounds() -> None:
    res = normalize_property_value(PropertyType.BAND_GAP, 1500.0, "meV")
    assert res.canonical_value == pytest.approx(1.5)
    assert res.canonical_unit == "eV"
    assert not res.issues

    dens = normalize_property_value(PropertyType.DENSITY, 2330.0, "kg/m^3")
    assert dens.canonical_value == pytest.approx(2.33)
    assert dens.canonical_unit == "g/cm^3"
    assert not dens.issues

    bad_dim = normalize_property_value(PropertyType.BAND_GAP, 100.0, "GPa")
    assert bad_dim.canonical_value is None
    assert any(i.code == "UNIT_DIMENSION_MISMATCH" for i in bad_dim.issues)

    out_of_bounds = normalize_property_value(PropertyType.BAND_GAP, 1500.0, "eV")
    assert any(i.code == "INVALID_PHYSICAL_RANGE" for i in out_of_bounds.issues)

    non_finite = normalize_property_value(PropertyType.DENSITY, float("nan"), "g/cm^3")
    assert any(i.code == "NON_FINITE_VALUE" for i in non_finite.issues)


def test_chemistry_validation_pymatgen_and_rdkit() -> None:
    nacl = _make_rocksalt_structure("Na", "Cl", 5.64)
    good = ExtractedRecord(
        material_name="NaCl",
        formula="NaCl",
        structure_dict=nacl.as_dict(),
        property_type=PropertyType.DENSITY,
        value=float(nacl.density),
        unit="g/cm^3",
    )
    chem_ok = resolve_and_validate_chemistry(good, canonical_value=float(nacl.density))
    assert chem_ok.canonical_formula == "NaCl"
    assert not chem_ok.issues

    mismatch = ExtractedRecord(
        material_name="SiO2",
        formula="SiO2",
        structure_dict=nacl.as_dict(),
        property_type=PropertyType.DENSITY,
        value=float(nacl.density),
        unit="g/cm^3",
    )
    chem_mm = resolve_and_validate_chemistry(mismatch, canonical_value=float(nacl.density))
    assert any(i.code == "FORMULA_STRUCTURE_MISMATCH" for i in chem_mm.issues)

    bad_density = resolve_and_validate_chemistry(good, canonical_value=12.0)
    assert any(i.code == "STRUCTURE_DENSITY_MISMATCH" for i in bad_density.issues)

    bad_smiles = ExtractedRecord(
        material_name="broken",
        smiles="C1(C)(C)(C)(C)(C)C",
        property_type=PropertyType.BAND_GAP,
        value=2.0,
        unit="eV",
    )
    chem_smiles = resolve_and_validate_chemistry(bad_smiles, canonical_value=2.0)
    assert any(i.code == "INVALID_SMILES" for i in chem_smiles.issues)

    organic = ExtractedRecord(
        material_name="aspirin",
        formula="C9H8O4",
        smiles="CC(=O)OC1=CC=CC=C1C(=O)O",
        property_type=PropertyType.DENSITY,
        value=1.4,
        unit="g/cm^3",
    )
    chem_org = resolve_and_validate_chemistry(organic, canonical_value=1.4)
    assert not chem_org.issues
    assert chem_org.canonical_smiles is not None


def test_graph_builders_and_gnn_checkpoint_roundtrip(tmp_path: Path) -> None:
    s = _make_rocksalt_structure("Mg", "O", 4.21)
    g_crys = structure_to_graph(s)
    g_comp = composition_to_graph(Composition("MgO"))
    g_mol = smiles_to_graph("CCO")

    for g in (g_crys, g_comp, g_mol):
        assert g.node_feats.shape[1] == ELEMENT_FEAT_DIM
        assert g.edge_attr.shape[1] == EDGE_FEAT_DIM

    batch = collate_graphs([g_crys, g_comp, g_mol])
    model = CrystalPlausibilityGNN(hidden_dim=32, num_layers=2)
    model.set_target_stats({PropertyType.BAND_GAP: (2.0, 1.5)})
    model.eval()
    with torch.no_grad():
        out = model(batch)
    mean, sigma = out[PropertyType.BAND_GAP]
    assert mean.shape == (3,)
    assert sigma.shape == (3,)
    assert torch.all(sigma > 0)

    calibrator = FidelityConformalCalibrator()
    calibrator.fit_group(
        PropertyType.BAND_GAP,
        MethodFidelity.DFT_PBE,
        y_true=np.array([1.0, 2.0, 3.0, 4.0]),
        y_pred=np.array([1.1, 1.9, 3.1, 3.9]),
        sigma_pred=np.array([0.2, 0.2, 0.2, 0.2]),
    )
    save_verifier_checkpoint(tmp_path, model, calibrator, {"version": "test"})
    loaded_model, loaded_cal, meta = load_verifier_checkpoint(tmp_path)
    assert meta["version"] == "test"
    with torch.no_grad():
        out2 = loaded_model(batch)
    assert torch.allclose(out[PropertyType.BAND_GAP][0], out2[PropertyType.BAND_GAP][0], atol=1e-5)
    assert "band_gap:dft_pbe" in loaded_cal.to_dict()


def test_split_by_reduced_formula_has_zero_leakage() -> None:
    specs = [
        ("j1", "TiO2", "TiO2", "Ti", "O", 4.5, 4.2),
        ("j2", "Ti2O4", "TiO2", "Ti", "O", 4.6, 4.1),
        ("j3", "SiC", "SiC", "Si", "C", 4.3, 3.2),
        ("j4", "NaCl", "NaCl", "Na", "Cl", 5.6, 2.1),
        ("j5", "MgO", "MgO", "Mg", "O", 4.2, 3.5),
        ("j6", "GaAs", "GaAs", "Ga", "As", 5.6, 5.3),
    ]
    samples = [
        JarvisSample(jid, f, rf, _make_rocksalt_structure(a, b, lat), {PropertyType.DENSITY: rho})
        for jid, f, rf, a, b, lat, rho in specs
    ]
    tr, cal, te = split_by_reduced_formula(samples, train_frac=0.6, cal_frac=0.2, seed=7)
    tr_f = {s.reduced_formula for s in tr}
    cal_f = {s.reduced_formula for s in cal}
    te_f = {s.reduced_formula for s in te}
    assert tr_f.isdisjoint(cal_f)
    assert tr_f.isdisjoint(te_f)
    assert cal_f.isdisjoint(te_f)
    assert len(tr) + len(cal) + len(te) == len(samples)


def test_verifier_and_matphysbench_e2e(tmp_path: Path) -> None:
    # Construct small synthetic held-out benchmark and calibrated verifier.
    model = CrystalPlausibilityGNN(hidden_dim=32, num_layers=2)
    model.set_target_stats(
        {
            PropertyType.BAND_GAP: (1.0, 0.5),
            PropertyType.FORMATION_ENERGY: (-1.0, 0.5),
            PropertyType.BULK_MODULUS: (80.0, 20.0),
            PropertyType.DENSITY: (4.0, 1.0),
        }
    )
    calibrator = FidelityConformalCalibrator()
    for prop in PropertyType:
        calibrator.fit_group(
            prop,
            MethodFidelity.DFT_PBE,
            y_true=np.array([1.0, 1.0, 1.0]),
            y_pred=np.array([1.0, 1.0, 1.0]),
            sigma_pred=np.array([0.4, 0.4, 0.4]),
            min_sigma=0.3,
        )
    verifier = MatGraphVerifier(model=model, calibrator=calibrator)

    test_samples = [
        JarvisSample(
            f"j{i}",
            "MgO",
            "MgO",
            _make_rocksalt_structure("Mg", "O", 4.2),
            {
                PropertyType.BAND_GAP: 1.0,
                PropertyType.FORMATION_ENERGY: -1.0,
                PropertyType.BULK_MODULUS: 80.0,
                PropertyType.DENSITY: 3.58,
            },
        )
        for i in range(6)
    ] + [
        JarvisSample(
            "j_alt",
            "GaAs",
            "GaAs",
            _make_rocksalt_structure("Ga", "As", 5.65),
            {
                PropertyType.BAND_GAP: 4.5,
                PropertyType.FORMATION_ENERGY: -3.2,
                PropertyType.BULK_MODULUS: 250.0,
                PropertyType.DENSITY: 8.5,
            },
        )
    ]
    test_exp = [ExpBandGapSample("e1", "MgO", "MgO", 7.8)]
    cases = build_matphysbench_v1(test_samples, test_exp, max_clean=20, seed=42)
    assert len(cases) > 10

    ablation = evaluate_matphysbench(cases, verifier)
    assert set(ablation.keys()) == {"rules_only", "gnn_only", "matgraphverify"}
    assert ablation["matgraphverify"]["recall"] >= ablation["rules_only"]["recall"]

    # Smoke-test CLI verify command
    rec_file = tmp_path / "record.json"
    rec_file.write_text(
        json.dumps(
            ExtractedRecord(
                material_name="NaCl",
                formula="NaCl",
                property_type=PropertyType.BAND_GAP,
                value=8.5,
                unit="eV",
            ).model_dump(mode="json")
        ),
        encoding="utf-8",
    )
    assert cli_main(["verify", str(rec_file)]) == 0


def test_experimental_affine_calibration_and_feedback_hypotheses() -> None:
    cal = FidelityConformalCalibrator()
    y_pred = np.linspace(0.5, 4.0, 20)
    y_true = 1.4 * y_pred + 0.6
    sigma = np.full(20, 0.2)
    cp = cal.fit_group(
        PropertyType.BAND_GAP,
        MethodFidelity.EXPERIMENTAL,
        y_true=y_true,
        y_pred=y_pred,
        sigma_pred=sigma,
        fit_affine=True,
        min_sigma=0.2,
    )
    assert cp.scale > 1.2
    assert cp.bias > 0.3

    cal_pred, _, interval, _, within = cal.evaluate(
        PropertyType.BAND_GAP,
        MethodFidelity.EXPERIMENTAL,
        y_extracted=3.4,
        y_pred=2.0,
        sigma_pred=0.2,
    )
    assert cal_pred == pytest.approx(cp.scale * 2.0 + cp.bias, abs=1e-4)
    assert interval[0] <= 3.4 <= interval[1]
    assert within

    model = CrystalPlausibilityGNN(hidden_dim=32, num_layers=2)
    model.set_target_stats(
        {
            PropertyType.BAND_GAP: (2.0, 0.2),
            PropertyType.FORMATION_ENERGY: (-1.0, 0.5),
            PropertyType.BULK_MODULUS: (80.0, 20.0),
            PropertyType.DENSITY: (4.0, 1.0),
        }
    )
    verifier = MatGraphVerifier(model=model, calibrator=cal)

    # 1000x unit-prefix error hypothesis check (e.g., 2000 eV instead of 2 eV).
    rec_1000x = ExtractedRecord(
        material_name="MgO",
        formula="MgO",
        structure_dict=_make_rocksalt_structure("Mg", "O", 4.2).as_dict(),
        property_type=PropertyType.BAND_GAP,
        method_fidelity=MethodFidelity.EXPERIMENTAL,
        value=3400.0,
        unit="eV",
    )
    res_1000x = verifier.verify(rec_1000x)
    assert not res_1000x.is_plausible
    assert res_1000x.feedback_prompt is not None
    assert "1000x unit-prefix error" in res_1000x.feedback_prompt

    # Experimental fidelity vs PBE-like small value hypothesis check.
    rec_low_exp = ExtractedRecord(
        material_name="MgO",
        formula="MgO",
        structure_dict=_make_rocksalt_structure("Mg", "O", 4.2).as_dict(),
        property_type=PropertyType.BAND_GAP,
        method_fidelity=MethodFidelity.EXPERIMENTAL,
        value=0.1,
        unit="eV",
    )
    res_low = verifier.verify(rec_low_exp)
    assert not res_low.is_plausible
    assert res_low.feedback_prompt is not None
    assert "DFT-PBE band gap" in res_low.feedback_prompt


def test_cli_verify_with_checkpoint_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model = CrystalPlausibilityGNN(hidden_dim=32, num_layers=2)
    model.set_target_stats({p: (1.0, 0.5) for p in PropertyType})
    cal = FidelityConformalCalibrator()
    for p in PropertyType:
        cal.fit_group(
            p,
            MethodFidelity.DFT_PBE,
            y_true=np.array([1.0, 1.0, 1.0]),
            y_pred=np.array([1.0, 1.0, 1.0]),
            sigma_pred=np.array([0.4, 0.4, 0.4]),
            min_sigma=0.3,
        )
    ckpt_dir = tmp_path / "ckpt"
    save_verifier_checkpoint(ckpt_dir, model, cal)

    rec_file = tmp_path / "mgo.json"
    rec_file.write_text(
        json.dumps(
            ExtractedRecord(
                material_name="MgO",
                formula="MgO",
                property_type=PropertyType.BAND_GAP,
                method_fidelity=MethodFidelity.DFT_PBE,
                value=1.0,
                unit="eV",
            ).model_dump(mode="json")
        ),
        encoding="utf-8",
    )
    rc = cli_main(["verify", str(rec_file), "--checkpoint-dir", str(ckpt_dir)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert "is_plausible" in out
    assert out["canonical_value"] == pytest.approx(1.0)
    assert out["canonical_unit"] == "eV"
    assert out["expected_interval"] is not None
    assert out["gnn_prediction"] is not None


class _FakeSocket:
    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self.wbuf = io.BytesIO()

    def makefile(self, mode: str, *_args: object, **_kwargs: object) -> io.BytesIO:
        return self._rfile if "r" in mode else self.wbuf

    def sendall(self, data: bytes) -> None:
        self.wbuf.write(data)


def _call_handler(
    handler_cls: type,
    method: str,
    path: str,
    body: dict | None = None,
) -> tuple[int, bytes]:
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = (
        f"{method} {path} HTTP/1.1\r\n"
        f"Host: localhost\r\n"
        f"Content-Length: {len(raw_body)}\r\n"
        f"Content-Type: application/json\r\n\r\n"
    ).encode()
    sock = _FakeSocket(headers + raw_body)
    handler_cls(sock, ("127.0.0.1", 0), None)
    resp = sock.wbuf.getvalue()
    head, _, payload = resp.partition(b"\r\n\r\n")
    status = int(head.split(b" ", 2)[1])
    return status, payload


def test_ui_server_endpoints(tmp_path: Path) -> None:
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    (report_dir / "matphysbench_v1_results.json").write_text(
        json.dumps({"training": {"n_train": 10}, "benchmark": {}}),
        encoding="utf-8",
    )
    (report_dir / "paper_suite_results.json").write_text(
        json.dumps({"seeds": [42], "closed_loop": {"n_snippets": 10}}),
        encoding="utf-8",
    )
    sample_case = {
        "record": ExtractedRecord(
            record_id="case-0",
            material_name="MgO",
            formula="MgO",
            property_type=PropertyType.BAND_GAP,
            value=7.8,
            unit="eV",
            method_fidelity=MethodFidelity.EXPERIMENTAL,
        ).model_dump(mode="json"),
        "is_corrupted": False,
        "corruption_type": "clean",
        "ground_truth_value": 7.8,
        "ground_truth_unit": "eV",
    }
    (report_dir / "matphysbench_v1.jsonl").write_text(
        json.dumps(sample_case) + "\n",
        encoding="utf-8",
    )

    state = load_app_state(checkpoint_dir=None, report_dir=report_dir)
    handler_cls = make_handler(state)

    status, html = _call_handler(handler_cls, "GET", "/")
    assert status == 200
    assert b"MatGraphVerify" in html

    status, st_raw = _call_handler(handler_cls, "GET", "/api/state")
    assert status == 200
    st_json = json.loads(st_raw)
    assert len(st_json["cases_summary"]) == 1
    assert len(st_json["presets"]) >= 4
    assert st_json["throughput"]["mean_ms_per_record"] > 0
    assert st_json["paper_suite"]["closed_loop"]["n_snippets"] == 10

    status, case_raw = _call_handler(handler_cls, "GET", "/api/case/0")
    assert status == 200
    assert json.loads(case_raw)["record"]["material_name"] == "MgO"

    status, verify_raw = _call_handler(
        handler_cls,
        "POST",
        "/api/verify",
        body={"case_idx": 0, "overrides": {"value": 7800.0, "unit": "eV"}},
    )
    assert status == 200
    verify_json = json.loads(verify_raw)
    assert verify_json["result"]["is_plausible"] is False
    assert verify_json["result"]["feedback_prompt"] is not None
    assert verify_json["verify_ms"] >= 0
    assert len(verify_json["chemistry_summary"]["elements"]) == 2

    status, sample_raw = _call_handler(handler_cls, "GET", "/api/batch-sample")
    assert status == 200
    assert len(json.loads(sample_raw)["records"]) == 1

    status, batch_raw = _call_handler(
        handler_cls,
        "POST",
        "/api/verify-batch",
        body={
            "records": [
                sample_case["record"],
                {**sample_case["record"], "value": 7800.0, "unit": "eV"},
            ]
        },
    )
    assert status == 200
    batch_json = json.loads(batch_raw)
    assert batch_json["total"] == 2
    assert batch_json["flagged"] >= 1

    # Verify live PDF drop + extraction + Pass@2 retry endpoints
    status, spdf_raw = _call_handler(handler_cls, "GET", "/api/sample-pdf")
    assert status == 200
    spdf = json.loads(spdf_raw)
    assert len(base64.b64decode(spdf["pdf_base64"])) > 500

    status, vpdf_raw = _call_handler(
        handler_cls,
        "POST",
        "/api/verify-pdf",
        body={"filename": spdf["filename"], "pdf_base64": spdf["pdf_base64"]},
    )
    assert status == 200
    vpdf = json.loads(vpdf_raw)
    assert vpdf["num_pages"] == 1
    assert vpdf["total"] >= 5
    assert vpdf["flagged"] >= 2
    si_item = next(
        it
        for it in vpdf["items"]
        if it["record"]["formula"] == "Si" and it["record"]["value"] > 100
    )
    status, rpdf_raw = _call_handler(
        handler_cls,
        "POST",
        "/api/retry-pdf-item",
        body={"record": si_item["record"], "source_span": si_item["source_span"]},
    )
    assert status == 200
    rpdf = json.loads(rpdf_raw)
    assert rpdf["result"]["canonical_value"] == pytest.approx(1.12, abs=1e-3)
    assert rpdf["result"]["is_plausible"] is True


def test_two_regime_calibration_and_closed_loop_and_coverage() -> None:
    cal = FidelityConformalCalibrator()
    y_pred = np.concatenate([np.zeros(25), np.linspace(1.0, 4.0, 25)])
    y_true = np.concatenate([np.linspace(0.0, 1.0, 25), 1.4 * np.linspace(1.0, 4.0, 25) + 0.6])
    sigma = np.full(50, 0.25)
    cp = cal.fit_group(
        PropertyType.BAND_GAP,
        MethodFidelity.EXPERIMENTAL,
        y_true=y_true,
        y_pred=y_pred,
        sigma_pred=sigma,
        fit_affine=True,
        min_sigma=0.2,
        split_threshold=0.25,
    )
    assert cp.split_threshold == pytest.approx(0.25)
    assert cp.high_regime is not None
    # High-regime predicted wide-gap crystal rejects collapsed 0.05 eV experimental hallucination.
    _, _, interval, _, ok = cal.evaluate(
        PropertyType.BAND_GAP,
        MethodFidelity.EXPERIMENTAL,
        y_extracted=0.05,
        y_pred=3.0,
        sigma_pred=0.25,
    )
    assert interval[0] > 0.2
    assert not ok

    model = CrystalPlausibilityGNN(hidden_dim=32, num_layers=2)
    model.set_target_stats(
        {
            PropertyType.BAND_GAP: (2.0, 0.2),
            PropertyType.FORMATION_ENERGY: (-1.0, 0.5),
            PropertyType.BULK_MODULUS: (80.0, 20.0),
            PropertyType.DENSITY: (4.0, 1.0),
        }
    )
    for p in PropertyType:
        cal.fit_group(
            p,
            MethodFidelity.DFT_PBE,
            y_true=np.full(5, 2.0 if p == PropertyType.BAND_GAP else 4.0),
            y_pred=np.full(5, 2.0 if p == PropertyType.BAND_GAP else 4.0),
            sigma_pred=np.full(5, 0.3),
            min_sigma=0.2,
        )
    verifier = MatGraphVerifier(model=model, calibrator=cal)

    samples = [
        JarvisSample(
            f"s{i}",
            "MgO" if i % 2 == 0 else "GaAs",
            "MgO" if i % 2 == 0 else "GaAs",
            _make_rocksalt_structure(
                "Mg" if i % 2 == 0 else "Ga", "O" if i % 2 == 0 else "As", 4.3
            ),
            {
                PropertyType.BAND_GAP: 2.0 if i % 2 == 0 else 0.15,
                PropertyType.FORMATION_ENERGY: -1.0,
                PropertyType.BULK_MODULUS: 80.0 if i % 2 == 0 else 280.0,
                PropertyType.DENSITY: 3.6 if i % 2 == 0 else 5.3,
            },
        )
        for i in range(12)
    ]
    exp_samples = [ExpBandGapSample(f"e{i}", "MgO", "MgO", 7.8) for i in range(25)]

    cases = build_matphysbench_v1(samples, exp_samples[:4], max_clean=16, seed=42)
    mod_res = evaluate_modality_ablation(cases, verifier)
    assert set(mod_res.keys()) == {"with_3d_structure", "formula_only"}

    cov = evaluate_conformal_coverage(
        model=model,
        cal_samples=samples[:6],
        test_samples=samples[6:],
        cal_exp=exp_samples[:20],
        test_exp=exp_samples[20:],
    )
    assert "band_gap:experimental" in cov["curves"]

    snippets = build_literature_snippets(samples, exp_samples[:5], n_clean=4, n_noisy=12, seed=42)
    cl = run_closed_loop_benchmark(snippets, verifier)
    assert cl["pass_at_2_accuracy"] >= cl["pass_at_1_accuracy"]
    assert cl["clean_degradation_rate"] == 0.0

    ridge_res = evaluate_composition_ridge_baseline(
        train_samples=samples[:6],
        cal_samples=samples[6:9],
        test_samples=samples[9:],
        cases=cases,
        model=model,
    )
    assert "ridge_only" in ridge_res and "test_mae" in ridge_res

    op_pts = evaluate_operating_points(
        cases=cases,
        verifier=verifier,
        model=model,
        cal_samples=samples[:6],
        cal_exp=exp_samples[:20],
        alphas=(0.10, 0.05),
    )
    assert len(op_pts) == 2


def test_pdf_heuristic_skips_acronyms_dummy_species_and_parses_unicode_minus() -> None:
    from matgraphverify.pdf_ingest import _extract_candidates_heuristic

    pages = [
        "\n".join(
            [
                "Evaluation C reports MAE = 1.86 eV on HYP-60 and MBJ (MAE = 0.48 eV).",
                "bulk modulus reduced (MAE 7.88 -> 5.73 GPa, R2: 0.994).",
                "1. GaN structure (JVASP-30, wurtzite P63mc)",
                "formation energy \u22120.571 eV/atom.",
                "2. Query Al2O3 polymorphs returns R-3c corundum",
                "(\u2206Ehull = 0 eV) with bulk modulus (241 GPa) and bandgap (7.57 eV MBJ).",
                'wrong-property values ("Si has bandgap of 5 eV") fail.',
            ]
        )
    ]
    extracted = _extract_candidates_heuristic(pages, max_records=20)
    summary = [(it["record"]["formula"], it["record"]["value"]) for it in extracted]
    assert summary == [
        ("GaN", pytest.approx(-0.571)),
        ("Al2O3", pytest.approx(241.0)),
        ("Al2O3", pytest.approx(7.57)),
        ("Si", pytest.approx(5.0)),
    ]
