"""Tests for multi-turn MatPhysEnv, Socratic hints, reward shaping, and env-eval CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from matgraphverify.agent_env import (
    EnvTask,
    HeuristicSocraticPolicy,
    LLMSocraticPolicy,
    MatPhysEnv,
    build_socratic_hints,
    compute_verifier_reward,
    evaluate_action_truth,
    evaluate_agent_env,
)
from matgraphverify.agent_loop import build_literature_snippets
from matgraphverify.cli import main as cli_main
from matgraphverify.datasets import JarvisSample
from matgraphverify.gnn import (
    CrystalPlausibilityGNN,
    FidelityConformalCalibrator,
    save_verifier_checkpoint,
)
from matgraphverify.graph import structure_to_graph
from matgraphverify.real_bench import RealClaimRecord
from matgraphverify.schemas import (
    ExtractedRecord,
    MethodFidelity,
    PropertyType,
    ValidationIssue,
    VerificationResult,
    VerificationStage,
)
from matgraphverify.verifier import MatGraphVerifier


def _make_nacl_struct(cation: str = "Na", anion: str = "Cl", a: float = 5.64) -> Structure:
    return Structure(Lattice.cubic(a), [cation, anion], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])


def _make_trained_dummy_verifier() -> MatGraphVerifier:
    model = CrystalPlausibilityGNN(hidden_dim=16, num_layers=2)
    struct = _make_nacl_struct()
    targets = {
        PropertyType.BAND_GAP: (4.5, 0.5),
        PropertyType.FORMATION_ENERGY: (-2.0, 0.5),
        PropertyType.BULK_MODULUS: (25.0, 2.0),
        PropertyType.DENSITY: (float(struct.density), 0.2),
    }
    model.set_target_stats(targets)
    cal = FidelityConformalCalibrator()
    g = structure_to_graph(struct)
    for prop, (target, scale) in targets.items():
        y_true = np.full(5, target)
        y_pred = np.array([target - 0.1, target - 0.05, target, target + 0.05, target + 0.1])
        sigma_pred = np.full(5, max(0.1, scale))
        for fid in (MethodFidelity.DFT_PBE, MethodFidelity.EXPERIMENTAL, MethodFidelity.UNKNOWN):
            cal.fit_group(prop, fid, y_true=y_true, y_pred=y_pred, sigma_pred=sigma_pred)
    assert g.node_feats.shape[0] == 2
    return MatGraphVerifier(model=model, calibrator=cal)


def test_matphys_env_lifecycle_parse_penalties_and_abstain() -> None:
    verifier = MatGraphVerifier()
    struct = _make_nacl_struct()
    task = EnvTask(
        task_id="nacl-1",
        source_span="Measured density of NaCl is 2.16 g/cm^3 (DFT-PBE).",
        material_name="NaCl",
        property_type=PropertyType.DENSITY,
        corruption_mode="dropped_si_prefix",
        structure_dict=struct.as_dict(),
        truth_formula="NaCl",
        truth_value=float(struct.density),
        truth_unit="g/cm^3",
        truth_fidelity=MethodFidelity.DFT_PBE,
    )
    env = MatPhysEnv(verifier=verifier, max_turns=3, hint_mode="progressive")

    # Step before reset fails cleanly.
    with pytest.raises(RuntimeError, match="reset"):
        env.step("{}")

    obs0 = env.reset(task)
    assert obs0.turn == 0
    assert not obs0.done
    assert "2.16" in obs0.source_span

    # Turn 1: malformed JSON receives schema penalty and preserves episode.
    obs1 = env.step("not valid json {{{")
    assert obs1.turn == 1
    assert not obs1.done
    assert obs1.verifier_reward == pytest.approx(-0.5)
    assert obs1.error is not None

    # Turn 2: physically bad value receives Tier 2 hypothesis + positive partial schema score.
    obs2 = env.step(
        {
            "material_name": "NaCl",
            "formula": "NaCl",
            "property_type": "density",
            "value": 2165.0,
            "unit": "g/cm^3",
            "method_fidelity": "dft_pbe",
        }
    )
    assert obs2.turn == 2
    assert not obs2.done
    assert obs2.socratic_hints
    assert obs2.socratic_hints[0].tier == 2
    assert obs2.verifier_reward > obs1.verifier_reward
    assert "hypothesis" in obs2.socratic_hints[0].model_dump()

    # Turn 3: repaired record terminates cleanly with full verifier reward.
    obs3 = env.step(
        json.dumps(
            {
                "material_name": "NaCl",
                "formula": "NaCl",
                "property_type": "density",
                "value": float(struct.density),
                "unit": "g/cm^3",
                "method_fidelity": "dft_pbe",
            }
        )
    )
    assert obs3.turn == 3
    assert obs3.done
    assert obs3.terminated
    assert obs3.verifier_reward == pytest.approx(1.0)
    assert evaluate_action_truth(
        ExtractedRecord(
            material_name="NaCl",
            formula="NaCl",
            property_type=PropertyType.DENSITY,
            value=float(struct.density),
            unit="g/cm^3",
            method_fidelity=MethodFidelity.DFT_PBE,
        ),
        task,
    )

    # Abstention closes non-target claim episode cleanly.
    invalid_task = EnvTask(
        task_id="invalid-1",
        source_span="Simulation temperature was 300 K.",
        material_name="Si",
        property_type=PropertyType.BAND_GAP,
        corruption_mode="non_target_property",
        is_valid_claim=False,
    )
    env.reset(invalid_task)
    obs_abs = env.step({"is_valid_claim": False, "reason": "temperature only"})
    assert obs_abs.done
    assert obs_abs.terminated
    assert obs_abs.abstained
    assert evaluate_action_truth(None, invalid_task, abstained=True) is True


def test_progressive_socratic_hints_do_not_leak_truth() -> None:
    res = VerificationResult(
        record_id="x",
        is_plausible=False,
        anomaly_score=6.0,
        canonical_value=1120.0,
        canonical_unit="eV",
        canonical_formula="Si",
        expected_interval=(0.5, 1.8),
        issues=[
            ValidationIssue(
                stage=VerificationStage.UNIT_NORMALIZATION,
                severity="error",
                code="INVALID_PHYSICAL_RANGE",
                message="Value 1120.000 eV exceeds physical range.",
            ),
            ValidationIssue(
                stage=VerificationStage.GNN_PLAUSIBILITY,
                severity="error",
                code="GNN_PLAUSIBILITY_OUTLIER",
                message="Outside calibrated range.",
                z_score=12.5,
                expected_interval=(0.5, 1.8),
            ),
        ],
        feedback_prompt="Calibrated graph model expects [0.500, 1.800] eV.",
    )
    tier1 = build_socratic_hints(res, tier=1)
    assert all(h.tier == 1 and h.hypothesis is None for h in tier1)
    assert "SI prefix" in tier1[0].question

    tier2 = build_socratic_hints(res, tier=2)
    assert all(h.tier == 2 and h.hypothesis is not None for h in tier2)
    assert "[0.500, 1.800]" in (tier2[1].hypothesis or "")

    r_pass, _ = compute_verifier_reward(
        VerificationResult(
            is_plausible=True,
            anomaly_score=0.2,
            canonical_value=1.12,
            canonical_unit="eV",
            expected_interval=(0.5, 1.8),
        )
    )
    r_fail, _ = compute_verifier_reward(res)
    assert r_pass > r_fail


def test_evaluate_agent_env_controlled_real_and_socratic_export(tmp_path: Path) -> None:
    samples = []
    for i, el in enumerate(["Na", "K", "Li", "Rb"]):
        s = _make_nacl_struct(cation=el)
        samples.append(
            JarvisSample(
                jid=f"j-{i}",
                formula=f"{el}Cl",
                reduced_formula=f"{el}Cl",
                structure=s,
                targets={
                    PropertyType.BAND_GAP: 4.5,
                    PropertyType.DENSITY: float(s.density),
                    PropertyType.BULK_MODULUS: 25.0,
                    PropertyType.FORMATION_ENERGY: -2.0,
                },
            )
        )
    snippets = build_literature_snippets(samples, [], n_clean=1, n_noisy=4, seed=42)
    snip_map = {s.snippet_id: s for s in snippets}
    tasks = [EnvTask.from_snippet(s) for s in snippets]

    # Add a RealClaimRecord task with a recoverable 1000x SI prefix slip.
    real_claim = RealClaimRecord(
        claim_id="real-prefix-1",
        paper_id="arxiv:0000.00001",
        page=2,
        extractor_mode="llm:test",
        source_span="Optical measurements report Silicon band_gap = 1120 meV.",
        pass1_record=ExtractedRecord(
            record_id="real-prefix-1",
            material_name="Si",
            formula="Si",
            property_type=PropertyType.BAND_GAP,
            value=1120.0,
            unit="eV",
            method_fidelity=MethodFidelity.EXPERIMENTAL,
        ),
        pass1_verification=VerificationResult(
            is_plausible=False, anomaly_score=20.0, canonical_unit="eV"
        ),
        truth_is_valid_claim=True,
        truth_formula="Si",
        truth_property_type=PropertyType.BAND_GAP,
        truth_value=1.12,
        truth_unit="eV",
        truth_fidelity=MethodFidelity.EXPERIMENTAL,
        error_category="unit_prefix",
    )
    tasks.append(EnvTask.from_real_claim(real_claim))

    verifier = _make_trained_dummy_verifier()
    socratic_out = tmp_path / "socratic.jsonl"
    report = evaluate_agent_env(
        tasks,
        verifier,
        policy_factory=HeuristicSocraticPolicy,
        snippets_by_id=snip_map,
        max_turns=3,
        hint_mode="progressive",
        export_socratic_jsonl=socratic_out,
    )

    assert report["n_episodes"] == len(tasks)
    assert report["pass_at_k_accuracy"] >= report["pass_at_1_accuracy"]
    assert report["clean_degradation_rate"] == pytest.approx(0.0)
    assert report["n_socratic_examples"] >= 1
    assert socratic_out.exists()
    first_ex = json.loads(socratic_out.read_text(encoding="utf-8").splitlines()[0])
    assert len(first_ex["messages"]) >= 5
    assert len(first_ex["messages"]) % 2 == 1
    assert first_ex["messages"][0]["role"] == "system"
    assert first_ex["messages"][-1]["role"] == "assistant"

    # CLI integration on JSONL source using a saved synthetic checkpoint.
    ckpt_dir = tmp_path / "ckpt"
    assert verifier.model is not None
    save_verifier_checkpoint(ckpt_dir, verifier.model, verifier.calibrator, {"targets": {}})
    task_jsonl = tmp_path / "tasks.jsonl"
    task_jsonl.write_text("\n".join(t.model_dump_json() for t in [tasks[-1]]) + "\n")
    out_json = tmp_path / "env_eval.json"
    rc = cli_main(
        [
            "env-eval",
            "--source",
            "jsonl",
            "--input",
            str(task_jsonl),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["n_episodes"] == 1
    assert saved["pass_at_k_accuracy"] == pytest.approx(1.0)


def test_llm_socratic_policy_uses_feedback_prompt() -> None:
    captured_prompts: list[str] = []

    class _DummyExtractor:
        def _chat_json(self, prompt: str) -> dict[str, Any]:
            captured_prompts.append(prompt)
            if len(captured_prompts) == 1:
                return {
                    "material_name": "Si",
                    "formula": "Si",
                    "property_type": "band_gap",
                    "value": 1120.0,
                    "unit": "eV",
                    "method_fidelity": "experimental",
                }
            return {
                "material_name": "Si",
                "formula": "Si",
                "property_type": "band_gap",
                "value": 1120.0,
                "unit": "meV",
                "method_fidelity": "experimental",
            }

    task = EnvTask(
        task_id="llm-1",
        source_span="Experimental band gap of Si is 1120 meV.",
        material_name="Si",
        property_type=PropertyType.BAND_GAP,
        corruption_mode="unit_prefix",
        truth_formula="Si",
        truth_value=1.12,
        truth_unit="eV",
        truth_fidelity=MethodFidelity.EXPERIMENTAL,
    )
    verifier = MatGraphVerifier()
    report = evaluate_agent_env(
        [task],
        verifier,
        policy_factory=lambda: LLMSocraticPolicy(_DummyExtractor()),  # type: ignore[arg-type]
        max_turns=3,
        hint_mode="progressive",
    )
    assert report["pass_at_1_accuracy"] == pytest.approx(0.0)
    assert report["pass_at_k_accuracy"] == pytest.approx(1.0)
    assert "Verifier Socratic feedback" in captured_prompts[1]
