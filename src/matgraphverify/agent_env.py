"""Multi-turn verifiable agent environment and Socratic Pass@K evaluation harness."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field
from pymatgen.core import Composition

from matgraphverify.agent_loop import (
    LiteratureSnippet,
    NoisyTableExtractor,
    OpenAICompatibleExtractor,
    RevisionAbstainedError,
    _strip_json_fences,
    _unwrap_record_dict,
)
from matgraphverify.real_bench import RealClaimRecord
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
from matgraphverify.verifier import MatGraphVerifier

_SOCRATIC_QUESTIONS_BY_CODE: dict[str, str] = {
    "UNIT_DIMENSION_MISMATCH": (
        "The unit dimension does not match the physical property. "
        "Re-read the source text and verify the exact physical unit symbol."
    ),
    "INVALID_PHYSICAL_RANGE": (
        "The normalized numeric value falls outside valid physical bounds. "
        "Check whether an SI prefix (such as meV vs eV, MPa vs GPa, or kg/m^3 vs g/cm^3) "
        "was dropped or shifted during extraction."
    ),
    "INVALID_FORMULA": (
        "The chemical formula failed composition parsing. Inspect stoichiometry tokens and "
        "subscripts in the source title or table header for OCR mistakes."
    ),
    "OXIDATION_CHARGE_IMBALANCE": (
        "The extracted formula has an implausible oxidation balance. Re-check stoichiometry "
        "subscripts in the source text for OCR corruption."
    ),
    "UNLIKELY_OXIDATION_STATES": (
        "Assigned oxidation states look chemically unusual. Double-check the chemical formula "
        "against the source passage."
    ),
    "FORMULA_STRUCTURE_MISMATCH": (
        "The extracted formula disagrees with the crystal structure composition. Verify which "
        "compound row is being reported."
    ),
    "STRUCTURE_DENSITY_MISMATCH": (
        "The density differs sharply from the theoretical crystal density. Check density units "
        "(g/cm^3 vs kg/m^3) and verify the target material row."
    ),
    "INVALID_SMILES": (
        "The SMILES string failed valence/sanitization checks. Verify molecular connectivity "
        "or omit invalid OCR fragments."
    ),
    "GNN_PLAUSIBILITY_OUTLIER": (
        "The value falls outside the model's calibrated physical expectation for this material "
        "and method fidelity. Re-inspect the source for unit prefixes, DFT vs experimental labels, "
        "or adjacent table row swaps."
    ),
}


class SocraticHint(BaseModel):
    """Single Socratic verification cue derived from a physical or chemistry check."""

    tier: int
    stage: VerificationStage | str
    code: str
    question: str
    hypothesis: str | None = None


class StepObservation(BaseModel):
    """Leak-free agent observation returned by ``MatPhysEnv.reset`` and ``step``."""

    task_id: str
    turn: int
    max_turns: int
    done: bool
    terminated: bool
    truncated: bool
    source_span: str
    material_hint: str
    property_type: PropertyType
    verification: VerificationResult | None = None
    socratic_hints: list[SocraticHint] = Field(default_factory=list)
    feedback_prompt: str | None = None
    verifier_reward: float = 0.0
    verifier_reward_breakdown: dict[str, float] = Field(default_factory=dict)
    abstained: bool = False
    error: str | None = None


class EnvTask(BaseModel):
    """Unified verification task from controlled ``MatPhysBench`` or ``MatPhysBench-Real``."""

    task_id: str
    source_span: str
    material_name: str
    property_type: PropertyType
    corruption_mode: str = "unknown"
    is_valid_claim: bool = True
    structure_dict: dict[str, Any] | None = None
    truth_formula: str | None = None
    truth_value: float | None = None
    truth_unit: str | None = None
    truth_fidelity: MethodFidelity = MethodFidelity.UNKNOWN
    initial_record: ExtractedRecord | None = None

    @classmethod
    def from_snippet(cls, snippet: LiteratureSnippet) -> EnvTask:
        """Convert a controlled ``LiteratureSnippet`` into an ``EnvTask``."""
        return cls(
            task_id=snippet.snippet_id,
            source_span=snippet.source_text,
            material_name=snippet.material_name,
            property_type=snippet.property_type,
            corruption_mode=snippet.corruption_mode,
            is_valid_claim=True,
            structure_dict=snippet.structure_dict,
            truth_formula=snippet.truth_formula,
            truth_value=snippet.truth_value,
            truth_unit=snippet.truth_unit,
            truth_fidelity=snippet.truth_fidelity,
        )

    @classmethod
    def from_real_claim(cls, claim: RealClaimRecord) -> EnvTask:
        """Convert an annotated ``RealClaimRecord`` into an ``EnvTask``."""
        mode = claim.error_category or ("clean" if claim.truth_is_valid_claim else "invalid")
        if claim.truth_is_valid_claim is False:
            mode = claim.error_category or "invalid_non_target"
        prop = claim.truth_property_type or claim.pass1_record.property_type
        return cls(
            task_id=claim.claim_id,
            source_span=claim.source_span,
            material_name=claim.pass1_record.material_name,
            property_type=prop,
            corruption_mode=mode,
            is_valid_claim=claim.truth_is_valid_claim is not False,
            structure_dict=claim.pass1_record.structure_dict,
            truth_formula=claim.truth_formula or claim.pass1_record.formula,
            truth_value=claim.truth_value,
            truth_unit=claim.truth_unit or claim.pass1_record.unit,
            truth_fidelity=claim.truth_fidelity or claim.pass1_record.method_fidelity,
            initial_record=claim.pass1_record,
        )


class TrajectoryStep(BaseModel):
    """Single logged turn in a ``MatPhysEnv`` rollout episode."""

    turn: int
    action: ExtractedRecord | None = None
    raw_action: str | dict[str, Any] | None = None
    parsed_ok: bool
    abstained: bool = False
    verifier_plausible: bool = False
    verifier_reward: float
    verifier_reward_breakdown: dict[str, float] = Field(default_factory=dict)
    exact_match: bool = False
    socratic_hints: list[SocraticHint] = Field(default_factory=list)
    feedback_prompt: str | None = None


class EpisodeResult(BaseModel):
    """Complete episode outcome separating verifier signals from ground-truth accuracy."""

    task_id: str
    corruption_mode: str
    turns_used: int
    pass1_exact: bool
    final_exact: bool
    pass1_verifier_reward: float
    final_verifier_reward: float
    reward_delta: float
    clean_degraded: bool
    terminated_plausible: bool
    abstained: bool
    steps: list[TrajectoryStep] = Field(default_factory=list)


class SocraticExample(BaseModel):
    """Chat-format multi-turn repair sample exported for Socratic SFT / RL post-training."""

    task_id: str
    corruption_mode: str
    reward_pass1: float
    reward_final: float
    reward_delta: float
    final_exact: bool
    messages: list[dict[str, str]]


def _canonical_formula(raw: str | None) -> str:
    text = (raw or "").strip()
    if not text:
        return ""
    try:
        return Composition(text).reduced_formula
    except Exception:
        return text


def evaluate_action_truth(
    record: ExtractedRecord | None,
    task: EnvTask,
    *,
    abstained: bool = False,
) -> bool:
    """Evaluate exact extraction correctness against held-out ``EnvTask`` truth."""
    if task.is_valid_claim is False:
        return bool(abstained)
    if abstained or record is None or task.truth_value is None:
        return False
    if record.property_type != task.property_type:
        return False

    truth_formula = _canonical_formula(task.truth_formula or task.material_name)
    rec_formula = _canonical_formula(record.formula or record.material_name)
    if truth_formula and rec_formula != truth_formula:
        return False

    if (
        task.truth_fidelity != MethodFidelity.UNKNOWN
        and record.method_fidelity != task.truth_fidelity
    ):
        return False

    truth_unit = task.truth_unit or record.unit
    norm_rec = normalize_property_value(record.property_type, record.value, record.unit)
    norm_truth = normalize_property_value(task.property_type, task.truth_value, truth_unit)
    if norm_rec.canonical_value is None or norm_truth.canonical_value is None:
        return False

    tol = max(0.05, 0.05 * abs(norm_truth.canonical_value))
    return abs(norm_rec.canonical_value - norm_truth.canonical_value) <= tol


def _issue_hypothesis(issue: ValidationIssue, result: VerificationResult) -> str | None:
    if result.expected_interval is None or result.canonical_value is None:
        return issue.message
    low, high = result.expected_interval
    z_txt = f", z={issue.z_score:.2f}" if issue.z_score is not None else ""
    return (
        f"{issue.message} Expected calibrated range [{low:.3f}, {high:.3f}] "
        f"{result.canonical_unit} "
        f"(got {result.canonical_value:.3f} {result.canonical_unit}{z_txt})."
    )


def build_socratic_hints(
    result: VerificationResult,
    *,
    tier: int = 1,
) -> list[SocraticHint]:
    """Build progressive Socratic verification hints from a ``VerificationResult``."""
    if result.is_plausible and not result.issues:
        return []
    hints: list[SocraticHint] = []
    seen_codes: set[str] = set()
    for issue in result.issues:
        if issue.code in seen_codes:
            continue
        seen_codes.add(issue.code)
        question = _SOCRATIC_QUESTIONS_BY_CODE.get(
            issue.code,
            f"Verify why check {issue.code} raised a concern against the source passage.",
        )
        hypothesis = _issue_hypothesis(issue, result) if tier >= 2 else None
        hints.append(
            SocraticHint(
                tier=tier,
                stage=issue.stage,
                code=issue.code,
                question=question,
                hypothesis=hypothesis,
            )
        )
    return hints


def format_socratic_feedback(
    hints: Sequence[SocraticHint],
    verifier_feedback: str | None,
    *,
    tier: int,
) -> str | None:
    """Format Socratic hints (and full verifier feedback at tier >= 2) into agent text."""
    if not hints and not verifier_feedback:
        return None
    if tier == 1:
        lines = [
            "Socratic check (Pass@1 did not pass physical verification). "
            "Review these questions before inspecting the full diagnostic:"
        ]
        for idx, hint in enumerate(hints, start=1):
            lines.append(f"{idx}. [{hint.code}] {hint.question}")
        lines.append(
            "Re-read the source text and return one corrected JSON object "
            '(or {"is_valid_claim": false, "reason": "..."} if no target claim exists).'
        )
        return "\n".join(lines)

    parts = ["Deeper verification diagnostic:"]
    for idx, hint in enumerate(hints, start=1):
        detail = hint.hypothesis or hint.question
        parts.append(f"{idx}. [{hint.code}] {detail}")
    if verifier_feedback:
        parts.append("")
        parts.append(verifier_feedback)
    return "\n".join(parts)


def compute_verifier_reward(
    result: VerificationResult | None,
    *,
    parsed_ok: bool = True,
    abstained: bool = False,
) -> tuple[float, dict[str, float]]:
    """Compute leak-free deterministic + conformal verifier reward in ``[-0.5, 1.0]``.

    The score relies strictly on physical/chemical checks and conformal GNN calibration
    (never inspecting held-out ground-truth labels).
    """
    if not parsed_ok:
        return -0.5, {"schema_valid": -0.5, "rules_pass": 0.0, "gnn_plausible": 0.0}

    if abstained:
        breakdown = {"schema_valid": 0.15, "rules_pass": 0.10, "gnn_plausible": 0.0}
        return round(sum(breakdown.values()), 6), breakdown

    assert result is not None
    schema_score = 0.15
    rule_errors = [
        issue
        for issue in result.issues
        if issue.severity == IssueSeverity.ERROR
        and issue.stage
        in {VerificationStage.UNIT_NORMALIZATION, VerificationStage.DETERMINISTIC_CHEMISTRY}
    ]
    rules_score = max(0.0, 0.35 - 0.175 * len(rule_errors))

    gnn_issues = [
        issue
        for issue in result.issues
        if issue.stage == VerificationStage.GNN_PLAUSIBILITY and issue.z_score is not None
    ]
    if result.expected_interval is None:
        # Rules-only mode (no loaded GNN checkpoint or missing structure/composition).
        gnn_score = 0.50 if not rule_errors and result.is_plausible else 0.0
    elif result.is_plausible and not gnn_issues:
        gnn_score = 0.50
    else:
        z_val = max((abs(i.z_score or 0.0) for i in gnn_issues), default=4.0)
        gnn_score = 0.50 * math.exp(-max(0.0, z_val - 2.0) / 4.0)
        if rule_errors:
            gnn_score *= 0.25

    total = round(schema_score + rules_score + gnn_score, 6)
    return total, {
        "schema_valid": round(schema_score, 6),
        "rules_pass": round(rules_score, 6),
        "gnn_plausible": round(gnn_score, 6),
    }


def _parse_agent_action(
    action: ExtractedRecord | dict[str, Any] | str,
    task: EnvTask,
) -> tuple[ExtractedRecord | None, bool, str | None]:
    """Parse structured record, raw dict, or JSON string into ``(record, abstained, err)``."""
    if isinstance(action, ExtractedRecord):
        return action, False, None

    try:
        if isinstance(action, str):
            parsed = json.loads(_strip_json_fences(action))
        elif isinstance(action, dict):
            parsed = dict(action)
        else:
            return None, False, f"Unsupported action type: {type(action).__name__}"

        raw = _unwrap_record_dict(parsed)
        if raw.get("is_valid_claim") is False or raw.get("abstain") is True:
            return None, True, None

        raw.setdefault("material_name", task.material_name)
        raw.setdefault("property_type", task.property_type.value)
        raw["record_id"] = task.task_id
        raw["source_span"] = task.source_span
        rec = ExtractedRecord.model_validate(raw)
        return rec, False, None
    except Exception as exc:
        return None, False, str(exc)


class MatPhysEnv:
    """Multi-turn verifiable environment over materials literature extraction tasks."""

    def __init__(
        self,
        verifier: MatGraphVerifier,
        *,
        max_turns: int = 3,
        hint_mode: Literal["progressive", "full"] = "progressive",
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self.verifier = verifier
        self.max_turns = max_turns
        self.hint_mode = hint_mode
        self._task: EnvTask | None = None
        self._turn = 0
        self._done = False
        self._last_obs: StepObservation | None = None

    @property
    def current_task(self) -> EnvTask | None:
        return self._task

    def reset(self, task: EnvTask) -> StepObservation:
        """Start a fresh multi-turn verification episode for ``task``."""
        self._task = task
        self._turn = 0
        self._done = False
        obs = StepObservation(
            task_id=task.task_id,
            turn=0,
            max_turns=self.max_turns,
            done=False,
            terminated=False,
            truncated=False,
            source_span=task.source_span,
            material_hint=task.material_name,
            property_type=task.property_type,
        )
        self._last_obs = obs
        return obs

    def _enrich_structure_context(
        self,
        rec: ExtractedRecord,
        task: EnvTask,
    ) -> ExtractedRecord:
        if rec.structure_dict is not None or task.structure_dict is None:
            return rec
        if _canonical_formula(rec.formula or rec.material_name) == _canonical_formula(
            task.material_name
        ):
            return rec.model_copy(update={"structure_dict": task.structure_dict})
        return rec

    def step(self, action: ExtractedRecord | dict[str, Any] | str) -> StepObservation:
        """Apply an agent extraction action, verify physically, and emit Socratic hints."""
        if self._task is None:
            raise RuntimeError("Call reset(task) before step(action).")
        if self._done:
            raise RuntimeError("Episode already finished; call reset(task) to start a new episode.")

        task = self._task
        self._turn += 1
        rec, abstained, parse_err = _parse_agent_action(action, task)

        if parse_err is not None:
            reward, breakdown = compute_verifier_reward(None, parsed_ok=False)
            truncated = self._turn >= self.max_turns
            self._done = truncated
            obs = StepObservation(
                task_id=task.task_id,
                turn=self._turn,
                max_turns=self.max_turns,
                done=self._done,
                terminated=False,
                truncated=truncated,
                source_span=task.source_span,
                material_hint=task.material_name,
                property_type=task.property_type,
                verifier_reward=reward,
                verifier_reward_breakdown=breakdown,
                error=parse_err,
                feedback_prompt=(
                    f"Action could not be parsed into a valid ExtractedRecord JSON: {parse_err}. "
                    "Return one valid JSON object."
                ),
            )
            self._last_obs = obs
            return obs

        if abstained:
            reward, breakdown = compute_verifier_reward(None, parsed_ok=True, abstained=True)
            self._done = True
            obs = StepObservation(
                task_id=task.task_id,
                turn=self._turn,
                max_turns=self.max_turns,
                done=True,
                terminated=True,
                truncated=False,
                source_span=task.source_span,
                material_hint=task.material_name,
                property_type=task.property_type,
                verifier_reward=reward,
                verifier_reward_breakdown=breakdown,
                abstained=True,
            )
            self._last_obs = obs
            return obs

        assert rec is not None
        verified_rec = self._enrich_structure_context(rec, task)
        res = self.verifier.verify(verified_rec)
        reward, breakdown = compute_verifier_reward(res, parsed_ok=True, abstained=False)

        tier = 2 if (self.hint_mode == "full" or self._turn >= 2) else 1
        hints = build_socratic_hints(res, tier=tier)
        feedback = format_socratic_feedback(hints, res.feedback_prompt, tier=tier)

        terminated = bool(res.is_plausible and not res.issues)
        truncated = not terminated and self._turn >= self.max_turns
        self._done = terminated or truncated

        obs = StepObservation(
            task_id=task.task_id,
            turn=self._turn,
            max_turns=self.max_turns,
            done=self._done,
            terminated=terminated,
            truncated=truncated,
            source_span=task.source_span,
            material_hint=task.material_name,
            property_type=task.property_type,
            verification=res,
            socratic_hints=hints if not self._done else [],
            feedback_prompt=feedback if not self._done else None,
            verifier_reward=reward,
            verifier_reward_breakdown=breakdown,
        )
        self._last_obs = obs
        return obs


class AgentPolicy(Protocol):
    """Multi-turn extraction policy operating solely from leak-free ``StepObservation``."""

    def act(
        self,
        obs: StepObservation,
        previous_action: ExtractedRecord | None = None,
    ) -> ExtractedRecord | dict[str, Any] | str: ...


class HeuristicSocraticPolicy:
    """Deterministic multi-turn policy driven purely by Socratic hints and source spans."""

    def __init__(self, extractor: NoisyTableExtractor | None = None) -> None:
        self.extractor = extractor or NoisyTableExtractor()
        self._snippets: dict[str, LiteratureSnippet] = {}
        self._initial_records: dict[str, ExtractedRecord] = {}

    def bind_task(self, task: EnvTask, snippet: LiteratureSnippet | None = None) -> None:
        """Bind initial extraction fixture (real Pass@1 replay or synthetic Pass@1 noise)."""
        if snippet is not None:
            self._snippets[task.task_id] = snippet
        elif task.initial_record is not None:
            self._initial_records[task.task_id] = task.initial_record

    def act(
        self,
        obs: StepObservation,
        previous_action: ExtractedRecord | None = None,
    ) -> ExtractedRecord | dict[str, Any] | str:
        if obs.turn == 0:
            if obs.task_id in self._initial_records:
                return self._initial_records[obs.task_id]
            snip = self._snippets[obs.task_id]
            return self.extractor.extract_initial(snip)

        assert previous_action is not None
        if obs.verification is None:
            return previous_action

        # At tier 1 (progressive Socratic hint without numeric interval), resolve explicit cue
        # errors from the Socratic question + source span first (SI prefix / OCR subscripts).
        if obs.socratic_hints and obs.socratic_hints[0].tier == 1:
            codes = {h.code for h in obs.socratic_hints}
            updates: dict[str, Any] = {}
            text = obs.source_span
            if codes & {"INVALID_PHYSICAL_RANGE", "STRUCTURE_DENSITY_MISMATCH"}:
                if "meV" in text and previous_action.unit == "eV":
                    updates["unit"] = "meV"
                elif "MPa" in text and previous_action.unit == "GPa":
                    updates["unit"] = "MPa"
                elif "kg/m^3" in text and previous_action.unit == "g/cm^3":
                    updates["unit"] = "kg/m^3"
            if (
                codes
                & {
                    "INVALID_FORMULA",
                    "OXIDATION_CHARGE_IMBALANCE",
                    "UNLIKELY_OXIDATION_STATES",
                    "FORMULA_STRUCTURE_MISMATCH",
                }
                and obs.material_hint in text
                and previous_action.formula != obs.material_hint
            ):
                updates["formula"] = obs.material_hint
            if updates:
                return previous_action.model_copy(update=updates)

        # At tier >= 2 (deep hypothesis + expected interval) or unmatched issues, delegate cleanly
        # to feedback-guided source re-inspection using only verification + source_span.
        if obs.task_id in self._snippets:
            return self.extractor.revise_with_feedback(
                self._snippets[obs.task_id],
                previous_action,
                obs.verification,
            )

        # Generic real-claim heuristic recovery on tier >= 2 when source span contains clear unit.
        fb = obs.feedback_prompt or ""
        if (
            "1000x unit-prefix error" in fb
            and previous_action.unit == "eV"
            and "meV" in obs.source_span
        ):
            return previous_action.model_copy(update={"unit": "meV"})
        return previous_action


class LLMSocraticPolicy:
    """Multi-turn LLM policy translating ``StepObservation`` feedback into revisions."""

    def __init__(self, extractor: OpenAICompatibleExtractor) -> None:
        self.extractor = extractor

    def act(
        self,
        obs: StepObservation,
        previous_action: ExtractedRecord | None = None,
    ) -> ExtractedRecord | dict[str, Any] | str:
        allowed_props = ", ".join(p.value for p in PropertyType)
        allowed_fids = ", ".join(f.value for f in MethodFidelity)
        if obs.turn == 0 or previous_action is None:
            prompt = (
                "Extract a single flat JSON object (not an array) with keys: material_name, "
                f"formula, property_type ('{obs.property_type.value}'), value (number), unit, "
                "method_fidelity ('experimental'|'dft_pbe'|'dft_hse06'|'dft_scan'|'unknown') "
                f"from this text:\n\n{obs.source_span}"
            )
            return self.extractor._chat_json(prompt)

        prompt = (
            f"Previous extraction:\n{previous_action.model_dump_json()}\n\n"
            f"Verifier Socratic feedback:\n{obs.feedback_prompt or ''}\n\n"
            "Re-read the source text carefully and return strictly ONE flat JSON object "
            "(not a JSON array) with keys: material_name, formula, property_type "
            f"(strictly one of: {allowed_props}), value (float), unit, method_fidelity "
            f"(strictly one of: {allowed_fids}).\n"
            "If the text is not a valid claim for these properties, return "
            '{"is_valid_claim": false, "reason": "<brief>"}.\n\n'
            f"Source text:\n{obs.source_span}"
        )
        return self.extractor._chat_json(prompt)


def episode_to_socratic_example(
    task: EnvTask,
    episode: EpisodeResult,
) -> SocraticExample | None:
    """Convert an episode that experienced a repair attempt into a Socratic SFT sample."""
    if len(episode.steps) < 2 or episode.steps[0].action is None:
        return None
    final_step = episode.steps[-1]
    if final_step.action is None and not final_step.abstained:
        return None

    if final_step.action is not None:
        final_assistant = final_step.action.model_dump_json(
            exclude={"structure_dict"}, exclude_none=True
        )
    else:
        final_assistant = json.dumps({"is_valid_claim": False})

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a scientific extraction agent that responds to physical verification "
                "feedback by carefully re-inspecting the source text."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Extract {task.property_type.value} for {task.material_name} as JSON from:\n"
                f"{task.source_span}"
            ),
        },
    ]
    for step in episode.steps[:-1]:
        asst_content = (
            step.action.model_dump_json(exclude={"structure_dict"}, exclude_none=True)
            if step.action is not None
            else json.dumps(step.raw_action)
        )
        messages.append({"role": "assistant", "content": asst_content})
        messages.append({"role": "user", "content": step.feedback_prompt or ""})
    messages.append({"role": "assistant", "content": final_assistant})
    return SocraticExample(
        task_id=task.task_id,
        corruption_mode=episode.corruption_mode,
        reward_pass1=episode.pass1_verifier_reward,
        reward_final=episode.final_verifier_reward,
        reward_delta=episode.reward_delta,
        final_exact=episode.final_exact,
        messages=messages,
    )


def run_env_episode(
    env: MatPhysEnv,
    task: EnvTask,
    policy: AgentPolicy,
    *,
    snippet: LiteratureSnippet | None = None,
) -> EpisodeResult:
    """Execute one full episode in ``MatPhysEnv`` and compute final evaluation metrics."""
    if isinstance(policy, HeuristicSocraticPolicy):
        policy.bind_task(task, snippet=snippet)

    obs = env.reset(task)
    steps: list[TrajectoryStep] = []
    prev_record: ExtractedRecord | None = None

    while not obs.done:
        try:
            action = policy.act(obs, prev_record)
        except RevisionAbstainedError:
            action = {"is_valid_claim": False, "reason": "abstained"}

        rec, abstained, parse_err = _parse_agent_action(action, task)
        obs = env.step(action)
        exact = evaluate_action_truth(rec if parse_err is None else None, task, abstained=abstained)
        steps.append(
            TrajectoryStep(
                turn=obs.turn,
                action=rec,
                raw_action=action.model_dump() if isinstance(action, ExtractedRecord) else action,
                parsed_ok=parse_err is None,
                abstained=abstained,
                verifier_plausible=bool(obs.verification and obs.verification.is_plausible),
                verifier_reward=obs.verifier_reward,
                verifier_reward_breakdown=obs.verifier_reward_breakdown,
                exact_match=exact,
                socratic_hints=obs.socratic_hints,
                feedback_prompt=obs.feedback_prompt,
            )
        )
        if rec is not None:
            prev_record = rec

    pass1 = steps[0]
    final = steps[-1]
    clean_degraded = task.corruption_mode == "clean" and pass1.exact_match and not final.exact_match
    return EpisodeResult(
        task_id=task.task_id,
        corruption_mode=task.corruption_mode,
        turns_used=len(steps),
        pass1_exact=pass1.exact_match,
        final_exact=final.exact_match,
        pass1_verifier_reward=pass1.verifier_reward,
        final_verifier_reward=final.verifier_reward,
        reward_delta=round(final.verifier_reward - pass1.verifier_reward, 6),
        clean_degraded=clean_degraded,
        terminated_plausible=obs.terminated,
        abstained=final.abstained,
        steps=steps,
    )


def evaluate_agent_env(
    tasks: Sequence[EnvTask],
    verifier: MatGraphVerifier,
    *,
    policy_factory: Callable[[], AgentPolicy] | None = None,
    snippets_by_id: dict[str, LiteratureSnippet] | None = None,
    max_turns: int = 3,
    hint_mode: Literal["progressive", "full"] = "progressive",
    export_socratic_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Run multi-turn ``MatPhysEnv`` evaluation across tasks and aggregate metrics."""
    env = MatPhysEnv(verifier=verifier, max_turns=max_turns, hint_mode=hint_mode)
    make_policy = policy_factory or HeuristicSocraticPolicy
    snip_map = snippets_by_id or {}

    episodes: list[EpisodeResult] = []
    socratic_examples: list[SocraticExample] = []
    per_mode: dict[str, dict[str, Any]] = {}

    for task in tasks:
        ep = run_env_episode(
            env,
            task,
            make_policy(),
            snippet=snip_map.get(task.task_id),
        )
        episodes.append(ep)
        ex = episode_to_socratic_example(task, ep)
        if ex is not None:
            socratic_examples.append(ex)

        bucket = per_mode.setdefault(
            ep.corruption_mode,
            {
                "count": 0,
                "pass1_correct": 0,
                "final_correct": 0,
                "total_turns": 0,
                "sum_reward_delta": 0.0,
            },
        )
        bucket["count"] += 1
        bucket["pass1_correct"] += int(ep.pass1_exact)
        bucket["final_correct"] += int(ep.final_exact)
        bucket["total_turns"] += ep.turns_used
        bucket["sum_reward_delta"] += ep.reward_delta

    if export_socratic_jsonl is not None:
        export_socratic_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with export_socratic_jsonl.open("w", encoding="utf-8") as fh:
            for sample in socratic_examples:
                fh.write(sample.model_dump_json() + "\n")

    n_total = max(len(episodes), 1)
    n_clean = sum(1 for e in episodes if e.corruption_mode == "clean")
    clean_degraded = sum(1 for e in episodes if e.clean_degraded)
    pass1_ok = sum(1 for e in episodes if e.pass1_exact)
    final_ok = sum(1 for e in episodes if e.final_exact)

    for stats in per_mode.values():
        cnt = max(stats["count"], 1)
        stats["pass1_acc"] = stats["pass1_correct"] / cnt
        stats["final_acc"] = stats["final_correct"] / cnt
        stats["mean_turns"] = stats["total_turns"] / cnt
        stats["mean_reward_delta"] = round(stats["sum_reward_delta"] / cnt, 6)

    return {
        "n_episodes": len(episodes),
        "max_turns": max_turns,
        "hint_mode": hint_mode,
        "pass_at_1_accuracy": pass1_ok / n_total,
        "pass_at_k_accuracy": final_ok / n_total,
        "recovery_gain": (final_ok - pass1_ok) / n_total,
        "clean_degradation_rate": clean_degraded / max(n_clean, 1),
        "mean_turns": sum(e.turns_used for e in episodes) / n_total,
        "mean_pass1_verifier_reward": round(
            sum(e.pass1_verifier_reward for e in episodes) / n_total, 6
        ),
        "mean_final_verifier_reward": round(
            sum(e.final_verifier_reward for e in episodes) / n_total, 6
        ),
        "n_socratic_examples": len(socratic_examples),
        "per_mode": per_mode,
        "episodes": [ep.model_dump() for ep in episodes],
    }
