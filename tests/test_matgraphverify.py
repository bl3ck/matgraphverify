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


def test_ui_server_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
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
    (report_dir / "matphysbench_real_results.json").write_text(
        json.dumps({"n_annotated": 154, "n_papers": 22, "pass_at_1_accuracy": 0.70}),
        encoding="utf-8",
    )
    (report_dir / "llm_judge_gemini_results.json").write_text(
        json.dumps({"auroc": 0.9069, "records": [{"record_id": "drop-me"}]}),
        encoding="utf-8",
    )
    (report_dir / "llm_judge_multi_v1.json").write_text(
        json.dumps(
            {
                "n_cases": 720,
                "model_summaries": {"gemini-3.8-flash": {"auroc": 0.9795}},
                "records": [{"id": "drop"}],
            }
        ),
        encoding="utf-8",
    )
    (report_dir / "hybrid_cascade_results.json").write_text(
        json.dumps(
            {
                "matphysbench_real": {
                    "alpha_sweep": {"alpha_0.01": {"f1": 0.7347}},
                    "clean_fp_root_causes_alpha_0_05": {"total_clean": 108, "items": [{"drop": 1}]},
                    "hybrid_cascade": {"cascades": {"gemini-3.8-flash": {}}, "rows": [{"drop": 2}]},
                }
            }
        ),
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
    assert b'value="anthropic"' in html

    status, st_raw = _call_handler(handler_cls, "GET", "/api/state")
    assert status == 200
    from matgraphverify import __version__

    st_json = json.loads(st_raw)
    assert st_json["version"] == __version__
    assert st_json["version"].startswith("0.")
    assert len(st_json["cases_summary"]) == 1
    assert len(st_json["presets"]) >= 4
    assert st_json["throughput"]["mean_ms_per_record"] > 0
    assert st_json["paper_suite"]["closed_loop"]["n_snippets"] == 10
    assert st_json["real_results"]["n_annotated"] == 154
    assert st_json["llm_judge_v1"]["auroc"] == pytest.approx(0.9069)
    assert "records" not in st_json["llm_judge_v1"]
    multi_v1 = st_json["llm_judge_multi_v1"]
    assert multi_v1["model_summaries"]["gemini-3.8-flash"]["auroc"] == pytest.approx(0.9795)
    assert "records" not in multi_v1
    real_hc = st_json["hybrid_cascade"]["matphysbench_real"]
    assert real_hc["alpha_sweep"]["alpha_0.01"]["f1"] == pytest.approx(0.7347)
    assert "rows" not in real_hc["hybrid_cascade"]
    assert "items" not in real_hc["clean_fp_root_causes_alpha_0_05"]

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


def test_gemini_and_openai_provider_resolution_and_chat_meta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.request

    from matgraphverify.agent_loop import (
        OpenAICompatibleExtractor,
        has_llm_credentials,
        resolve_llm_config,
    )

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    assert not has_llm_credentials()

    monkeypatch.setenv("GEMINI_API_KEY", "gem-test-key")
    assert has_llm_credentials()
    prov, model, key, base_url = resolve_llm_config()
    assert prov == "gemini"
    assert model == "gemini-3.5-flash-lite"
    assert key == "gem-test-key"
    assert "generativelanguage.googleapis.com" in base_url

    prov_o, model_o, key_o, base_o = resolve_llm_config(
        provider="openai",
        api_key="oa-test-key",
    )
    assert prov_o == "openai"
    assert model_o == "gpt-4o-mini"
    assert key_o == "oa-test-key"
    assert base_o == "https://api.openai.com/v1"

    class _FakeResp:
        def __init__(self, body: dict[str, object]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    seen_urls: list[str] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _FakeResp:
        del timeout
        seen_urls.append(req.full_url)
        return _FakeResp(
            {
                "choices": [{"message": {"content": '```json\n{"ok": true, "value": 1.23}\n```'}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    ext = OpenAICompatibleExtractor()
    parsed, meta = ext._chat_json_with_meta("ping")
    assert parsed == {"ok": True, "value": 1.23}
    assert meta["prompt_tokens"] == 120
    assert meta["completion_tokens"] == 30
    assert meta["total_tokens"] == 150
    assert meta["latency_ms"] >= 0.0
    assert seen_urls == ["https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"]


def test_llm_judge_evaluation_pricing_errors_and_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.request

    from matgraphverify.agent_loop import OpenAICompatibleExtractor
    from matgraphverify.benchmark import BenchmarkCase, load_benchmark_cases, save_benchmark_cases
    from matgraphverify.llm_judge import evaluate_llm_judge

    monkeypatch.setenv("GEMINI_API_KEY", "gem-judge-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    cases = [
        BenchmarkCase(
            record=ExtractedRecord(
                record_id="clean-1",
                material_name="Si",
                formula="Si",
                property_type=PropertyType.BAND_GAP,
                value=1.12,
                unit="eV",
                method_fidelity=MethodFidelity.EXPERIMENTAL,
                source_span="Si measured optical gap = 1.12 eV.",
            ),
            is_corrupted=False,
            corruption_type="clean",
            ground_truth_value=1.12,
            ground_truth_unit="eV",
        ),
        BenchmarkCase(
            record=ExtractedRecord(
                record_id="corrupt-unit",
                material_name="Si",
                formula="Si",
                property_type=PropertyType.BAND_GAP,
                value=1120.0,
                unit="eV",
                method_fidelity=MethodFidelity.EXPERIMENTAL,
                source_span="Si measured optical gap = 1120 meV.",
            ),
            is_corrupted=True,
            corruption_type="dropped_si_prefix",
            ground_truth_value=1.12,
            ground_truth_unit="eV",
        ),
        BenchmarkCase(
            record=ExtractedRecord(
                record_id="corrupt-err",
                material_name="NaCl",
                formula="NaCl",
                property_type=PropertyType.BULK_MODULUS,
                value=440.0,
                unit="GPa",
                method_fidelity=MethodFidelity.DFT_PBE,
            ),
            is_corrupted=True,
            corruption_type="row_swap",
            ground_truth_value=24.0,
            ground_truth_unit="GPa",
        ),
    ]

    class _FakeResp:
        def __init__(self, payload: dict[str, object]) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _FakeResp:
        del timeout
        body = json.loads(req.data.decode("utf-8"))
        prompt = body["messages"][0]["content"]
        if '"record_id"' not in prompt and '"value": 440.0' in prompt:
            raise TimeoutError("simulated timeout")
        if '"value": 1120.0' in prompt:
            # Verify string "false" boolean coercion and NaN score recovery.
            return _FakeResp(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "is_plausible": "false",
                                        "anomaly_score": "nan",
                                        "suspected_issue": "unit_prefix",
                                        "reason": "1120 eV is unphysical for Si",
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 40},
                }
            )
        return _FakeResp(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "is_plausible": True,
                                    "anomaly_score": 0.05,
                                    "suspected_issue": "none",
                                    "reason": "Consistent",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 180, "completion_tokens": 25},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    ext = OpenAICompatibleExtractor(provider="gemini")
    verifier = MatGraphVerifier()
    report = evaluate_llm_judge(
        cases,
        ext,
        include_source_span=True,
        max_workers=2,
        verifier_for_comparison=verifier,
    )
    assert report["provider"] == "gemini"
    assert report["model"] == "gemini-3.5-flash-lite"
    assert report["n_cases"] == 3
    assert report["n_errors"] == 1
    assert report["false_positive_rate"] == 0.0
    assert report["per_type"]["dropped_si_prefix"]["flagged"] == 1
    assert report["total_prompt_tokens"] == 380
    assert report["estimated_cost_usd"] > 0.0
    assert "matgraphverify_comparison" in report

    # Roundtrip save/load helper check.
    tmp_file = tmp_path / "test_matphysbench_roundtrip.jsonl"
    save_benchmark_cases(cases, tmp_file)
    loaded = load_benchmark_cases(tmp_file)
    assert len(loaded) == 3
    assert loaded[1].corruption_type == "dropped_si_prefix"


def test_real_bench_arxiv_collect_merge_eval_and_judge_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import csv
    import urllib.request

    from matgraphverify.pdf_ingest import create_sample_paper_pdf
    from matgraphverify.real_bench import (
        collect_real_bench_claims,
        evaluate_real_bench,
        fetch_arxiv_pdf,
        load_real_claims,
        merge_annotations_csv,
        normalize_arxiv_id,
        real_claims_to_benchmark_cases,
        save_real_claims,
    )

    assert normalize_arxiv_id("arXiv:2512.11935") == "2512.11935"
    assert normalize_arxiv_id("https://arxiv.org/pdf/2512.11935v2.pdf") == "2512.11935v2"
    with pytest.raises(ValueError):
        normalize_arxiv_id("../bad/path")

    sample_pdf = create_sample_paper_pdf()
    fetch_calls = 0

    class _PdfResp:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> _PdfResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _PdfResp:
        nonlocal fetch_calls
        del timeout
        url = req.full_url
        if "arxiv.org/pdf/" in url:
            fetch_calls += 1
            return _PdfResp(sample_pdf)
        body = json.loads(req.data.decode("utf-8"))
        prompt = body["messages"][0]["content"]
        if "Previous extraction:" in prompt:
            # Pass@2 fix for corrupted Si gap (1500 eV -> 1.12 eV).
            return _PdfResp(
                json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "material_name": "Si",
                                            "formula": "Si",
                                            "property_type": "band_gap",
                                            "value": 1.12,
                                            "unit": "eV",
                                            "method_fidelity": "experimental",
                                        }
                                    )
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 90, "completion_tokens": 25},
                    }
                ).encode("utf-8")
            )
        return _PdfResp(
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "records": [
                                            {
                                                "material_name": "GaN",
                                                "formula": "GaN",
                                                "property_type": "band_gap",
                                                "value": 3.4,
                                                "unit": "eV",
                                                "method_fidelity": "experimental",
                                                "source_span": (
                                                    "Wurtzite GaN exhibits optical band gap 3.4 eV."
                                                ),
                                            },
                                            {
                                                "material_name": "Si",
                                                "formula": "Si",
                                                "property_type": "band_gap",
                                                "value": 1500.0,
                                                "unit": "eV",
                                                "method_fidelity": "experimental",
                                                "source_span": (
                                                    "Silicon shows measured band gap 1.12 eV."
                                                ),
                                            },
                                        ]
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 60},
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setenv("GEMINI_API_KEY", "gem-real-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    cache_dir = tmp_path / "pdf_cache"
    p1 = fetch_arxiv_pdf("arXiv:2512.11935", cache_dir=cache_dir)
    p2 = fetch_arxiv_pdf("2512.11935", cache_dir=cache_dir)
    assert p1 == p2 and fetch_calls == 1

    claims = collect_real_bench_claims(
        ["2512.11935"],
        MatGraphVerifier(),
        cache_dir=cache_dir,
        llm_config={"provider": "gemini"},
    )
    assert len(claims) == 2
    assert claims[0].pass1_verification.is_plausible
    assert not claims[1].pass1_verification.is_plausible
    assert claims[1].pass2_record is not None
    assert claims[1].pass2_record.value == pytest.approx(1.12)

    jsonl_path = tmp_path / "real_claims.jsonl"
    csv_path = tmp_path / "real_annotations.csv"
    save_real_claims(claims, jsonl_path, csv_path=csv_path)

    # Simulate human annotation of CSV sheet.
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
        fieldnames = list(rows[0].keys())
    rows[0].update(
        {
            "truth_is_valid_claim": "true",
            "truth_formula": "GaN",
            "truth_property_type": "band_gap",
            "truth_value": "3.4",
            "truth_unit": "eV",
            "truth_fidelity": "experimental",
            "error_category": "clean",
        }
    )
    rows[1].update(
        {
            "truth_is_valid_claim": "true",
            "truth_formula": "Si",
            "truth_property_type": "band_gap",
            "truth_value": "1120",
            "truth_unit": "meV",
            "truth_fidelity": "experimental",
            "error_category": "unit_prefix",
        }
    )
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    merged = merge_annotations_csv(jsonl_path, csv_path)
    assert len(merged) == 2
    reloaded = load_real_claims(jsonl_path)
    metrics = evaluate_real_bench(reloaded)
    assert metrics["n_annotated"] == 2
    assert metrics["pass_at_1_accuracy"] == pytest.approx(0.5)
    assert metrics["pass_at_2_accuracy"] == pytest.approx(1.0)
    assert metrics["clean_preservation_rate"] == pytest.approx(1.0)
    assert metrics["verifier_detection"]["recall"] == pytest.approx(1.0)
    assert metrics["verifier_detection"]["false_positive_rate"] == pytest.approx(0.0)

    bench_cases = real_claims_to_benchmark_cases(reloaded)
    assert len(bench_cases) == 2
    assert [c.is_corrupted for c in bench_cases] == [False, True]


def test_cli_real_bench_and_llm_judge_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import csv
    import urllib.request

    from matgraphverify.pdf_ingest import create_sample_paper_pdf

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(create_sample_paper_pdf())
    claims_jsonl = tmp_path / "claims.jsonl"
    claims_csv = tmp_path / "claims.csv"
    eval_json = tmp_path / "real_eval.json"

    rc_collect = cli_main(
        [
            "real-bench-collect",
            "--sources",
            str(pdf_path),
            "--output-jsonl",
            str(claims_jsonl),
            "--output-csv",
            str(claims_csv),
        ]
    )
    assert rc_collect == 0
    assert claims_jsonl.exists() and claims_csv.exists()

    with claims_csv.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
        fieldnames = list(rows[0].keys())
    assert len(rows) >= 1
    rows[0].update(
        {
            "truth_is_valid_claim": "true",
            "truth_formula": rows[0]["pass1_formula"],
            "truth_property_type": rows[0]["pass1_property_type"],
            "truth_value": rows[0]["pass1_value"],
            "truth_unit": rows[0]["pass1_unit"],
            "truth_fidelity": rows[0]["pass1_fidelity"],
            "error_category": "clean",
        }
    )
    with claims_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    rc_merge = cli_main(
        [
            "real-bench-merge",
            "--claims-jsonl",
            str(claims_jsonl),
            "--annotated-csv",
            str(claims_csv),
        ]
    )
    assert rc_merge == 0

    rc_eval = cli_main(
        [
            "real-bench-eval",
            "--claims-jsonl",
            str(claims_jsonl),
            "--output-json",
            str(eval_json),
        ]
    )
    assert rc_eval == 0
    assert json.loads(eval_json.read_text(encoding="utf-8"))["n_annotated"] == 1

    class _JudgeResp:
        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {"is_plausible": True, "anomaly_score": 0.1, "reason": "ok"}
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                }
            ).encode("utf-8")

        def __enter__(self) -> _JudgeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setenv("GEMINI_API_KEY", "gem-cli-key")
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=30.0: _JudgeResp())

    judge_out = tmp_path / "judge.json"
    rc_judge = cli_main(
        [
            "llm-judge-eval",
            "--input",
            str(claims_jsonl),
            "--provider",
            "gemini",
            "--output-json",
            str(judge_out),
            "--max-workers",
            "1",
        ]
    )
    assert rc_judge == 0
    judge_payload = json.loads(judge_out.read_text(encoding="utf-8"))
    assert judge_payload["model"] == "gemini-3.5-flash-lite"
    assert judge_payload["n_cases"] == 1


def test_real_bench_edge_cases_and_checkpoint_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import csv
    import urllib.request

    from matgraphverify.cli import _load_verifier
    from matgraphverify.pdf_ingest import create_sample_paper_pdf
    from matgraphverify.real_bench import (
        RealClaimRecord,
        collect_real_bench_claims,
        evaluate_real_bench,
        fetch_arxiv_pdf,
        merge_annotations_csv,
        save_real_claims,
    )

    class _HtmlResp:
        def read(self) -> bytes:
            return b"<html>not a pdf</html>"

        def __enter__(self) -> _HtmlResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=30.0: _HtmlResp())
    with pytest.raises(ValueError, match="PDF"):
        fetch_arxiv_pdf("2512.99999", cache_dir=tmp_path / "bad_cache")

    # Verify pretrained checkpoint loads via CLI helper when present on disk.
    ckpt_dir = Path("artifacts/checkpoint")
    if ckpt_dir.exists():
        loaded_verifier = _load_verifier(ckpt_dir)
        assert loaded_verifier.model is not None

    # Directory expansion works in collect_real_bench_claims (offline mode).
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "paper_a.pdf").write_bytes(create_sample_paper_pdf())
    dir_claims = collect_real_bench_claims([pdf_dir], MatGraphVerifier())
    assert len(dir_claims) >= 1

    # False-positive claim handling in merge + evaluate_real_bench.
    v = MatGraphVerifier()
    fp_rec = ExtractedRecord(
        record_id="fp-1",
        material_name="SiO2",
        formula="O2Si",
        property_type=PropertyType.BAND_GAP,
        value=0.48,
        unit="eV",
        method_fidelity=MethodFidelity.DFT_PBE,
        source_span="MBJ MAE = 0.48 eV on SiO2.",
    )
    fp_claim = RealClaimRecord(
        claim_id="fp-1",
        paper_id="test-paper",
        page=1,
        extractor_mode="offline-parser",
        source_span=fp_rec.source_span or "",
        pass1_record=fp_rec,
        pass1_verification=v.verify(fp_rec),
    )
    jsonl_p = tmp_path / "fp.jsonl"
    csv_p = tmp_path / "fp.csv"
    save_real_claims([fp_claim], jsonl_p, csv_path=csv_p)
    with csv_p.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
        fnames = list(rows[0].keys())
    rows[0].update(
        {
            "truth_is_valid_claim": "false",
            "error_category": "false_positive_metric",
        }
    )
    with csv_p.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fnames)
        writer.writeheader()
        writer.writerows(rows)

    merged = merge_annotations_csv(jsonl_p, csv_p)
    assert merged[0].truth_is_valid_claim is False
    summary = evaluate_real_bench(merged)
    assert summary["pass_at_1_accuracy"] == 0.0
    assert summary["per_category"]["false_positive_metric"]["count"] == 1


def test_revise_unwraps_list_json_and_handles_abstention(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    from matgraphverify.agent_loop import (
        LiteratureSnippet,
        OpenAICompatibleExtractor,
        RevisionAbstainedError,
    )

    monkeypatch.setenv("GEMINI_API_KEY", "gem-wrap-key")
    ext = OpenAICompatibleExtractor(provider="gemini")
    snip = LiteratureSnippet(
        snippet_id="s-wrap",
        material_name="Si",
        formula="Si",
        property_type=PropertyType.BAND_GAP,
        source_text="Si gap = 1.12 eV",
        corruption_mode="dropped_si_prefix",
        truth_formula="Si",
        truth_value=1.12,
        truth_unit="eV",
        truth_fidelity=MethodFidelity.EXPERIMENTAL,
    )
    prev = ExtractedRecord(
        record_id="s-wrap",
        material_name="Si",
        formula="Si",
        property_type=PropertyType.BAND_GAP,
        value=1120.0,
        unit="eV",
        method_fidelity=MethodFidelity.EXPERIMENTAL,
    )
    res = MatGraphVerifier().verify(prev)

    class _ListResp:
        def __init__(self, payload: object) -> None:
            msg = {"message": {"content": json.dumps(payload)}}
            self._raw = json.dumps({"choices": [msg]}).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _ListResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=30.0: _ListResp(
            [
                {
                    "material_name": "Si",
                    "formula": "Si",
                    "property_type": "band_gap",
                    "value": 1.12,
                    "unit": "eV",
                    "method_fidelity": "experimental",
                }
            ]
        ),
    )
    rev = ext.revise_with_feedback(snip, prev, res)
    assert rev.value == pytest.approx(1.12)

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=30.0: _ListResp({"is_valid_claim": False, "reason": "Debye temp"}),
    )
    with pytest.raises(RevisionAbstainedError, match="Debye temp"):
        ext.revise_with_feedback(snip, prev, res)


def test_load_dotenv_respects_existing_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    from matgraphverify.agent_loop import load_dotenv

    dotenv = tmp_path / ".env"
    dotenv.write_text(
        '# comment\nGEMINI_API_KEY="from-dotenv"\nexport OPENAI_API_KEY=from-dotenv-oa\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "already-set")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    count = load_dotenv(dotenv)
    assert count == 1
    assert os.environ["GEMINI_API_KEY"] == "from-dotenv"
    assert os.environ["OPENAI_API_KEY"] == "already-set"


def test_generate_real_and_judge_figure(tmp_path: Path) -> None:
    from matgraphverify.paper_eval import generate_real_and_judge_figure

    stub_v1 = {
        "auroc": 0.91,
        "auprc": 0.89,
        "f1": 0.87,
        "recall": 0.83,
        "per_type": {
            "row_swap_error": {"count": 10, "flagged": 4},
            "fidelity_conflation": {"count": 10, "flagged": 9},
        },
        "matgraphverify_comparison": {
            "auroc": 0.98,
            "auprc": 0.97,
            "f1": 0.90,
            "recall": 0.90,
            "per_type": {
                "row_swap_error": {"count": 10, "flagged": 9},
                "fidelity_conflation": {"count": 10, "flagged": 6},
            },
        },
    }
    stub_real = {
        "auroc": 0.79,
        "auprc": 0.64,
        "f1": 0.61,
        "recall": 0.59,
        "per_type": {
            "formula_ocr": {"count": 5, "flagged": 0},
            "symbolic_formula": {"count": 4, "flagged": 0},
            "non_target_property": {"count": 10, "flagged": 8},
            "total_or_cohesive_energy": {"count": 3, "flagged": 1},
        },
        "matgraphverify_comparison": {
            "auroc": 0.81,
            "auprc": 0.73,
            "f1": 0.62,
            "recall": 0.83,
            "per_type": {
                "formula_ocr": {"count": 5, "flagged": 5},
                "symbolic_formula": {"count": 4, "flagged": 4},
                "non_target_property": {"count": 10, "flagged": 8},
                "total_or_cohesive_energy": {"count": 3, "flagged": 3},
            },
        },
    }
    outs = generate_real_and_judge_figure(stub_v1, stub_real, tmp_path / "figs")
    assert len(outs) == 2
    assert all(p.exists() and p.stat().st_size > 0 for p in outs)

    multi_v1 = {
        "comparison": [
            {
                "verifier": "MatGraphVerify",
                "auroc": 0.980,
                "recall": 0.900,
                "per_type": {"row_swap_error": {"count": 80, "flagged": 78}},
            },
            {
                "verifier": "gpt-6-luna",
                "auroc": 0.977,
                "recall": 0.956,
                "per_type": {"row_swap_error": {"count": 80, "flagged": 69}},
            },
        ]
    }
    multi_real = {
        "comparison": [
            {
                "verifier": "MatGraphVerify",
                "per_type": {
                    "formula_ocr": {"count": 5, "flagged": 5},
                    "symbolic_formula": {"count": 4, "flagged": 4},
                    "fidelity_mismatch": {"count": 2, "flagged": 2},
                    "non_target_property": {"count": 28, "flagged": 24},
                    "total_or_cohesive_energy": {"count": 3, "flagged": 3},
                },
            },
            {
                "verifier": "claude-sonnet-5-6",
                "per_type": {
                    "formula_ocr": {"count": 5, "flagged": 1},
                    "symbolic_formula": {"count": 4, "flagged": 0},
                    "fidelity_mismatch": {"count": 2, "flagged": 1},
                    "non_target_property": {"count": 28, "flagged": 28},
                    "total_or_cohesive_energy": {"count": 3, "flagged": 3},
                },
            },
        ]
    }
    multi_outs = generate_real_and_judge_figure(multi_v1, multi_real, tmp_path / "multi_figs")
    assert len(multi_outs) == 2
    assert all(p.exists() and p.stat().st_size > 0 for p in multi_outs)


def test_crabnet_and_formula_only_baseline_suite() -> None:
    from matgraphverify.baselines import CrabNetRegressor, evaluate_formula_only_baselines

    crab = CrabNetRegressor(d_model=16, nhead=4, num_layers=1)
    m1, s1 = crab.predict_compositions([Composition("MgO"), Composition("TiO2")])
    assert m1.shape == (2,) and s1.shape == (2,) and np.all(s1 > 0.0)
    # Element ordering invariance via canonical sorted reduced composition.
    m_rev, _ = crab.predict_compositions([Composition("OMg")])
    assert np.isclose(m1[0], m_rev[0], atol=1e-6)

    def _make_sample(idx: int, formula: str, a: float, bg: float) -> JarvisSample:
        el = formula[:-1] if formula.endswith("O") else "Si"
        coords = [[0, 0, 0], [0.5, 0.5, 0.5]]
        lat = Lattice.cubic(a)
        species = [el, "O"] if el != "Si" else ["Si", "Si"]
        struct = Structure(lat, species, coords)
        return JarvisSample(
            jid=f"j-{idx}",
            formula=struct.composition.formula,
            reduced_formula=struct.composition.reduced_formula,
            structure=struct,
            targets={
                PropertyType.BAND_GAP: bg,
                PropertyType.FORMATION_ENERGY: -1.5,
                PropertyType.BULK_MODULUS: 140.0,
                PropertyType.DENSITY: float(struct.density),
            },
        )

    samples = [
        _make_sample(i, f, 4.1 + 0.05 * i, 0.5 + 0.4 * (i % 5))
        for i, f in enumerate(
            [
                "MgO",
                "CaO",
                "SrO",
                "BaO",
                "BeO",
                "ZnO",
                "CdO",
                "NiO",
                "CoO",
                "FeO",
                "MnO",
                "SiO",
            ]
        )
    ]
    exp_samples = [
        ExpBandGapSample(f"e-{i}", s.formula, s.reduced_formula, 1.0 + i * 0.15)
        for i, s in enumerate(samples[:10])
    ]
    gnn = CrystalPlausibilityGNN(hidden_dim=16, num_layers=1)
    gnn.set_target_stats(
        {
            PropertyType.BAND_GAP: (1.0, 0.5),
            PropertyType.FORMATION_ENERGY: (-1.5, 0.5),
            PropertyType.BULK_MODULUS: (140.0, 30.0),
            PropertyType.DENSITY: (4.0, 1.0),
        }
    )
    cases = build_matphysbench_v1(samples[8:], exp_samples[:2], max_clean=10, seed=42)
    res = evaluate_formula_only_baselines(
        train_samples=samples[:5],
        cal_samples=samples[5:8],
        test_samples=samples[8:],
        cal_exp=exp_samples[:5],
        cases=cases,
        gnn_model=gnn,
        seed=42,
        crabnet_epochs=2,
        crabnet_d_model=16,
        crabnet_layers=1,
        crabnet_batch_size=4,
    )
    assert set(res["test_mae"].keys()) == {
        "ridge",
        "crabnet",
        "crystal_gnn_formula",
        "crystal_gnn_3d",
    }
    assert set(res["verification"].keys()) == {
        "rules_only_formula",
        "ridge_only",
        "ridge_plus_rules",
        "crabnet_only",
        "crabnet_plus_rules",
        "gnn_formula_only",
        "gnn_formula_plus_rules",
    }


def test_multi_llm_judge_suite_and_thought_parsing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import urllib.error
    import urllib.request

    from matgraphverify.agent_loop import _strip_json_fences
    from matgraphverify.benchmark import BenchmarkCase, save_benchmark_cases
    from matgraphverify.llm_judge import resolve_token_pricing

    gemma_raw = (
        "<thought>Inspecting Si band gap: 1120 eV violates semiconductor scale.</thought>\n"
        '```json\n{"is_plausible": false, "anomaly_score": 0.96, '
        '"suspected_issue": "unit_scale", "reason": "1120 meV was misread as eV"}\n```'
    )
    assert json.loads(_strip_json_fences(gemma_raw))["is_plausible"] is False
    assert json.loads(_strip_json_fences('Analysis follows:\n{"ok": true, "n": 2}'))["n"] == 2
    assert json.loads(_strip_json_fences('{"ok": true, "n": 3}\nextra trailing text'))["n"] == 3

    assert resolve_token_pricing("gemini-3.8-flash") == (0.75, 3.75)
    assert resolve_token_pricing("gemini-3.1-pro-preview") == (2.00, 12.00)
    assert resolve_token_pricing("gemini-4-neon") == (3.00, 15.00)
    assert resolve_token_pricing("gemma-4-31b-it") == (0.00, 0.00)

    monkeypatch.setenv("GEMINI_API_KEY", "gem-multi-test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("time.sleep", lambda *_args, **_kwargs: None)

    cases = [
        BenchmarkCase(
            record=ExtractedRecord(
                record_id="clean-si",
                material_name="Si",
                formula="Si",
                property_type=PropertyType.BAND_GAP,
                value=1.12,
                unit="eV",
                method_fidelity=MethodFidelity.EXPERIMENTAL,
                source_span="Silicon optical band gap is 1.12 eV.",
            ),
            is_corrupted=False,
            corruption_type="clean",
            ground_truth_value=1.12,
            ground_truth_unit="eV",
        ),
        BenchmarkCase(
            record=ExtractedRecord(
                record_id="corrupt-unit",
                material_name="Si",
                formula="Si",
                property_type=PropertyType.BAND_GAP,
                value=1120.0,
                unit="eV",
                method_fidelity=MethodFidelity.EXPERIMENTAL,
                source_span="Silicon optical gap is 1120 meV.",
            ),
            is_corrupted=True,
            corruption_type="unit_scale_error",
            ground_truth_value=1.12,
            ground_truth_unit="eV",
        ),
        BenchmarkCase(
            record=ExtractedRecord(
                record_id="corrupt-swap",
                material_name="NaCl",
                formula="NaCl",
                property_type=PropertyType.BULK_MODULUS,
                value=442.0,
                unit="GPa",
                method_fidelity=MethodFidelity.DFT_PBE,
                source_span="Diamond bulk modulus 442 GPa vs NaCl.",
            ),
            is_corrupted=True,
            corruption_type="row_swap_error",
            ground_truth_value=24.0,
            ground_truth_unit="GPa",
        ),
    ]
    input_jsonl = tmp_path / "bench_cases.jsonl"
    save_benchmark_cases(cases, input_jsonl)

    class _FakeResp:
        def __init__(self, payload: dict[str, object]) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    call_counts: dict[str, int] = {}
    retried_once = False

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _FakeResp:
        nonlocal retried_once
        del timeout
        body = json.loads(req.data.decode("utf-8"))
        model = str(body["model"])
        prompt = str(body["messages"][0]["content"])
        call_counts[model] = call_counts.get(model, 0) + 1

        if model == "gemini-4-neon" and not retried_once:
            retried_once = True
            raise urllib.error.HTTPError(
                req.full_url,
                429,
                "Too Many Requests",
                {},  # type: ignore[arg-type]
                io.BytesIO(b"rate limited"),
            )

        is_unit = '"value": 1120.0' in prompt
        is_swap = '"value": 442.0' in prompt
        if is_unit or (
            is_swap and model in {"gemini-3.8-flash", "gemini-4-neon", "gemma-4-31b-it"}
        ):
            payload = {
                "is_plausible": False,
                "anomaly_score": 0.94,
                "suspected_issue": "physics_mismatch",
                "reason": "Implausible value for formula",
            }
        else:
            payload = {
                "is_plausible": True,
                "anomaly_score": 0.08,
                "suspected_issue": "none",
                "reason": "Plausible",
            }

        raw_content = json.dumps(payload)
        if model == "gemma-4-31b-it":
            raw_content = f"<thought>Checking crystal physics carefully.</thought>\n{raw_content}"
        return _FakeResp(
            {
                "choices": [{"message": {"content": raw_content}}],
                "usage": {"prompt_tokens": 250, "completion_tokens": 75},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    out_json = tmp_path / "multi_results.json"
    per_dir = tmp_path / "per_model"
    rc = cli_main(
        [
            "llm-judge-multi",
            "--input",
            str(input_jsonl),
            "--output-json",
            str(out_json),
            "--per-model-dir",
            str(per_dir),
            "--models",
            "gemini-3.5-flash-lite,gemini-3.8-flash,gemini-4-neon,gemma-4-31b-it",
            "--include-source-span",
            "--max-workers",
            "1",
        ]
    )
    assert rc == 0
    assert retried_once is True

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["dataset"] == "matphysbench_v1"
    assert data["n_cases"] == 3
    assert [row["verifier"] for row in data["comparison"]] == [
        "MatGraphVerify",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-4-neon",
        "gemma-4-31b-it",
    ]
    rows_by_name = {row["verifier"]: row for row in data["comparison"]}
    assert rows_by_name["gemini-3.5-flash-lite"]["recall"] == pytest.approx(0.5)
    assert rows_by_name["gemini-3.8-flash"]["recall"] == pytest.approx(1.0)
    assert (
        rows_by_name["gemini-4-neon"]["cost_per_1k_usd"]
        > (rows_by_name["gemini-3.5-flash-lite"]["cost_per_1k_usd"])
    )
    assert rows_by_name["gemma-4-31b-it"]["n_errors"] == 0
    assert rows_by_name["gemma-4-31b-it"]["recall"] == pytest.approx(1.0)
    assert len(list(per_dir.glob("*.json"))) == 4

    # Verify --reuse-existing skips redundant network calls.
    calls_before = dict(call_counts)
    rc_cached = cli_main(
        [
            "llm-judge-multi",
            "--input",
            str(input_jsonl),
            "--output-json",
            str(out_json),
            "--per-model-dir",
            str(per_dir),
            "--models",
            "gemini-3.5-flash-lite,gemini-3.8-flash,gemini-4-neon,gemma-4-31b-it",
            "--include-source-span",
            "--max-workers",
            "1",
            "--reuse-existing",
        ]
    )
    assert rc_cached == 0
    assert call_counts == calls_before


def test_anthropic_and_openai_reasoning_multi_provider_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import urllib.error
    import urllib.request

    from matgraphverify.agent_loop import (
        OpenAICompatibleExtractor,
        has_llm_credentials,
        resolve_llm_config,
    )
    from matgraphverify.benchmark import BenchmarkCase, save_benchmark_cases
    from matgraphverify.llm_judge import resolve_token_pricing

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-only-key")
    assert has_llm_credentials()
    assert resolve_llm_config(model="claude-sonnet-5-6") == (
        "anthropic",
        "claude-sonnet-5-6",
        "ant-only-key",
        "https://api.anthropic.com/v1",
    )

    monkeypatch.setenv("OPENAI_API_KEY", "oa-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    assert resolve_llm_config(model="gpt-6-luna") == (
        "openai",
        "gpt-6-luna",
        "oa-key",
        "https://api.openai.com/v1",
    )
    assert resolve_token_pricing("claude-haiku-5-5") == (0.10, 0.50)
    assert resolve_token_pricing("claude-sonnet-5-6") == (2.00, 10.00)
    assert resolve_token_pricing("gpt-6-luna") == (0.10, 0.50)
    assert resolve_token_pricing("gpt-6.2-sol") == (2.00, 10.00)

    monkeypatch.setattr("time.sleep", lambda *_args, **_kwargs: None)

    class _FakeResp:
        def __init__(self, payload: dict[str, object]) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    seen_urls: list[str] = []
    anthropic_overloaded_once = False
    sol_temp_rejected_once = False

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _FakeResp:
        nonlocal anthropic_overloaded_once, sol_temp_rejected_once
        del timeout
        seen_urls.append(req.full_url)
        headers = {k.lower(): v for k, v in req.header_items()}
        body = json.loads(req.data.decode("utf-8"))
        model = str(body["model"])

        if req.full_url == "https://api.anthropic.com/v1/messages":
            assert headers["x-api-key"] == "ant-only-key"
            assert headers["anthropic-version"] == "2023-06-01"
            assert body["max_tokens"] == 2048
            if not anthropic_overloaded_once:
                anthropic_overloaded_once = True
                raise urllib.error.HTTPError(
                    req.full_url,
                    529,
                    "Overloaded",
                    {},  # type: ignore[arg-type]
                    io.BytesIO(b"overloaded"),
                )
            prompt_text = str(body["messages"][0]["content"])
            plausible = '"value": 1120.0' not in prompt_text
            reply = json.dumps(
                {
                    "is_plausible": plausible,
                    "anomaly_score": 0.05 if plausible else 0.95,
                    "suspected_issue": "none" if plausible else "unit_scale",
                    "reason": "Checked",
                }
            )
            return _FakeResp(
                {
                    "content": [{"type": "text", "text": f"```json\n{reply}\n```"}],
                    "usage": {"input_tokens": 210, "output_tokens": 55},
                }
            )

        if model == "o4-mini":
            assert "temperature" not in body
        if model == "gpt-6.2-sol" and "temperature" in body and not sol_temp_rejected_once:
            sol_temp_rejected_once = True
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                {},  # type: ignore[arg-type]
                io.BytesIO(b'{"error": {"message": "Unsupported parameter: temperature"}}'),
            )

        prompt_text = str(body["messages"][0]["content"])
        plausible = '"value": 1120.0' not in prompt_text
        return _FakeResp(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "is_plausible": plausible,
                                    "anomaly_score": 0.05 if plausible else 0.92,
                                    "suspected_issue": "none" if plausible else "unit_scale",
                                    "reason": "Checked",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 45},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    # Verify OpenAI reasoning temperature fallback and o4-mini directly.
    sol_ext = OpenAICompatibleExtractor(model="gpt-6.2-sol")
    parsed_sol, _ = sol_ext._chat_json_with_meta('{"value": 1.12}')
    assert parsed_sol["is_plausible"] is True
    assert sol_temp_rejected_once is True

    o4_ext = OpenAICompatibleExtractor(model="o4-mini")
    parsed_o4, _ = o4_ext._chat_json_with_meta('{"value": 1.12}')
    assert parsed_o4["is_plausible"] is True

    cases = [
        BenchmarkCase(
            record=ExtractedRecord(
                record_id="clean-1",
                material_name="Si",
                formula="Si",
                property_type=PropertyType.BAND_GAP,
                value=1.12,
                unit="eV",
                method_fidelity=MethodFidelity.EXPERIMENTAL,
            ),
            is_corrupted=False,
            corruption_type="clean",
            ground_truth_value=1.12,
            ground_truth_unit="eV",
        ),
        BenchmarkCase(
            record=ExtractedRecord(
                record_id="corrupt-1",
                material_name="Si",
                formula="Si",
                property_type=PropertyType.BAND_GAP,
                value=1120.0,
                unit="eV",
                method_fidelity=MethodFidelity.EXPERIMENTAL,
            ),
            is_corrupted=True,
            corruption_type="unit_scale_error",
            ground_truth_value=1.12,
            ground_truth_unit="eV",
        ),
    ]
    in_jsonl = tmp_path / "mixed_cases.jsonl"
    save_benchmark_cases(cases, in_jsonl)
    out_json = tmp_path / "mixed_results.json"
    per_dir = tmp_path / "mixed_per_model"

    rc = cli_main(
        [
            "llm-judge-multi",
            "--input",
            str(in_jsonl),
            "--output-json",
            str(out_json),
            "--per-model-dir",
            str(per_dir),
            "--models",
            "gemini-3.8-flash,gpt-6-luna,claude-haiku-5-5",
            "--max-workers",
            "1",
        ]
    )
    assert rc == 0
    assert anthropic_overloaded_once is True

    report = json.loads(out_json.read_text(encoding="utf-8"))
    by_model = {row["verifier"]: row for row in report["comparison"]}
    assert by_model["gemini-3.8-flash"]["provider"] == "gemini"
    assert by_model["gpt-6-luna"]["provider"] == "openai"
    assert by_model["claude-haiku-5-5"]["provider"] == "anthropic"
    assert by_model["claude-haiku-5-5"]["n_errors"] == 0
    assert by_model["claude-haiku-5-5"]["recall"] == pytest.approx(1.0)
    assert by_model["claude-haiku-5-5"]["estimated_cost_usd"] > 0.0
    assert "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions" in seen_urls
    assert "https://api.openai.com/v1/chat/completions" in seen_urls
    assert "https://api.anthropic.com/v1/messages" in seen_urls


def test_wilson_and_stratified_bootstrap_cis() -> None:
    from matgraphverify.llm_judge import (
        stratified_bootstrap_auc_cis,
        wilson_confidence_interval,
    )

    ci_all = wilson_confidence_interval(5, 5)
    assert ci_all["estimate"] == pytest.approx(1.0)
    assert ci_all["low"] == pytest.approx(0.5655085, rel=1e-4)
    assert ci_all["high"] == pytest.approx(1.0)

    ci_zero = wilson_confidence_interval(0, 4)
    assert ci_zero["estimate"] == pytest.approx(0.0)
    assert ci_zero["low"] == pytest.approx(0.0)
    assert ci_zero["high"] == pytest.approx(0.4899, rel=1e-3)

    ci_mid = wilson_confidence_interval(38, 46)
    assert ci_mid["low"] < ci_mid["estimate"] < ci_mid["high"]
    assert ci_mid["low"] >= 0.0 and ci_mid["high"] <= 1.0

    with pytest.raises(ValueError, match="total must be positive"):
        wilson_confidence_interval(0, 0)
    with pytest.raises(ValueError, match="successes must satisfy"):
        wilson_confidence_interval(6, 5)

    y_true = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    y_score = [0.05, 0.12, 0.25, 0.40, 0.30, 0.60, 0.72, 0.85, 0.91, 0.98]
    boot1 = stratified_bootstrap_auc_cis(y_true, y_score, n_bootstrap=200, seed=42)
    boot2 = stratified_bootstrap_auc_cis(y_true, y_score, n_bootstrap=200, seed=42)
    assert boot1 == boot2
    assert boot1["auroc"]["estimate"] == pytest.approx(1.0)
    assert boot1["auroc"]["low"] == pytest.approx(1.0)
    assert boot1["auroc"]["high"] == pytest.approx(1.0)
    assert boot1["auprc"]["low"] <= boot1["auprc"]["estimate"] <= boot1["auprc"]["high"]

    with pytest.raises(ValueError, match="Both positive and negative"):
        stratified_bootstrap_auc_cis([0, 0, 0], [0.1, 0.2, 0.3], n_bootstrap=50)


def test_evaluate_hybrid_cascade_policies_local(tmp_path: Path) -> None:
    from matgraphverify.benchmark import BenchmarkCase
    from matgraphverify.llm_judge import evaluate_hybrid_cascade

    model = CrystalPlausibilityGNN(hidden_dim=16, num_layers=1)
    model.set_target_stats(
        {
            PropertyType.BAND_GAP: (1.0, 0.5),
            PropertyType.FORMATION_ENERGY: (-1.0, 0.5),
            PropertyType.BULK_MODULUS: (80.0, 20.0),
            PropertyType.DENSITY: (4.0, 1.0),
        }
    )
    cal = FidelityConformalCalibrator()
    for prop in PropertyType:
        cal.fit_group(
            prop,
            MethodFidelity.DFT_PBE,
            y_true=np.array([1.0, 1.0, 1.0]),
            y_pred=np.array([1.0, 1.0, 1.0]),
            sigma_pred=np.array([0.4, 0.4, 0.4]),
            min_sigma=0.3,
        )
    verifier = MatGraphVerifier(model=model, calibrator=cal)

    cases = [
        # Clean case passed by both MGV and LLM
        BenchmarkCase(
            record=ExtractedRecord(
                record_id="c-clean-ok",
                material_name="Si",
                formula="Si",
                property_type=PropertyType.BAND_GAP,
                value=1.0,
                unit="eV",
                method_fidelity=MethodFidelity.DFT_PBE,
            ),
            is_corrupted=False,
            corruption_type="clean",
            ground_truth_value=1.0,
            ground_truth_unit="eV",
        ),
        # Clean case falsely flagged by GNN (high gap) but accepted by LLM
        BenchmarkCase(
            record=ExtractedRecord(
                record_id="c-clean-gnn-fp",
                material_name="C",
                formula="C",
                property_type=PropertyType.BAND_GAP,
                value=5.4,
                unit="eV",
                method_fidelity=MethodFidelity.DFT_PBE,
            ),
            is_corrupted=False,
            corruption_type="clean",
            ground_truth_value=5.4,
            ground_truth_unit="eV",
        ),
        # Hard deterministic rule error (formula OCR) missed by LLM
        BenchmarkCase(
            record=ExtractedRecord(
                record_id="c-err-ocr",
                material_name="C-H",
                formula="C-H",
                property_type=PropertyType.BAND_GAP,
                value=2.0,
                unit="eV",
                method_fidelity=MethodFidelity.DFT_PBE,
            ),
            is_corrupted=True,
            corruption_type="formula_ocr",
            ground_truth_value=2.0,
            ground_truth_unit="eV",
        ),
        # Prose wrong_property_type error missed by MGV, caught by LLM
        BenchmarkCase(
            record=ExtractedRecord(
                record_id="c-err-wrongprop",
                material_name="Si",
                formula="Si",
                property_type=PropertyType.BAND_GAP,
                value=1.1,
                unit="eV",
                method_fidelity=MethodFidelity.DFT_PBE,
            ),
            is_corrupted=True,
            corruption_type="wrong_property_type",
            ground_truth_value=1.1,
            ground_truth_unit="eV",
        ),
    ]

    cached_report = {
        "model": "mock-judge",
        "cost_per_1k_usd": 1.0,
        "mean_latency_ms": 1000.0,
        "records": [
            {
                "record_id": "c-clean-ok",
                "judge_plausible": True,
                "judge_anomaly_score": 0.05,
                "latency_ms": 800.0,
            },
            {
                "record_id": "c-clean-gnn-fp",
                "judge_plausible": True,
                "judge_anomaly_score": 0.10,
                "latency_ms": 900.0,
            },
            {
                "record_id": "c-err-ocr",
                "judge_plausible": True,
                "judge_anomaly_score": 0.20,
                "latency_ms": 1100.0,
            },
            {
                "record_id": "c-err-wrongprop",
                "judge_plausible": False,
                "judge_anomaly_score": 0.95,
                "latency_ms": 1200.0,
            },
        ],
    }
    report_path = tmp_path / "cached_judge.json"
    report_path.write_text(json.dumps(cached_report), encoding="utf-8")

    res = evaluate_hybrid_cascade(
        cases,
        verifier,
        {"mock-judge": report_path},
        n_bootstrap=100,
        bootstrap_seed=42,
    )
    assert res["n_cases"] == 4
    assert res["flag_breakdown"]["hard_deterministic_error"] == 1
    assert res["flag_breakdown"]["soft_error_only"] == 1

    # det_lock_llm_fallback locks c-err-ocr locally (75% routed) and catches c-err-wrongprop via LLM
    fb = res["cascades"]["mock-judge"]["det_lock_llm_fallback"]
    assert fb["routed_to_llm_count"] == 3
    assert fb["routed_to_llm_pct"] == pytest.approx(75.0)
    assert fb["effective_cost_per_1k_usd"] == pytest.approx(0.75)
    assert fb["recall"] == pytest.approx(1.0)
    assert fb["false_positive_rate"] == pytest.approx(0.0)
    assert fb["per_type"]["formula_ocr"]["rate"] == pytest.approx(1.0)
    assert fb["per_type"]["wrong_property_type"]["rate"] == pytest.approx(1.0)

    # det_lock_flag_escalation routes only soft GNN flag (25% routed) and clears Clean FP
    esc = res["cascades"]["mock-judge"]["det_lock_flag_escalation"]
    assert esc["routed_to_llm_count"] == 1
    assert esc["routed_to_llm_pct"] == pytest.approx(25.0)
    assert esc["effective_cost_per_1k_usd"] == pytest.approx(0.25)
    assert esc["false_positive_rate"] == pytest.approx(0.0)
    assert esc["per_type"]["formula_ocr"]["rate"] == pytest.approx(1.0)

    # Mismatched record_ids must raise cleanly
    bad_report = dict(cached_report)
    bad_report["records"] = list(reversed(cached_report["records"]))
    with pytest.raises(ValueError, match="Record ID alignment mismatch"):
        evaluate_hybrid_cascade(cases, verifier, {"mock-judge": bad_report}, n_bootstrap=50)
