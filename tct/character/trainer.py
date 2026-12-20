"""The character-training phase that is interleaved with RL.

The *targeted* method, TCT, has two parts.

In the background, while RL runs (``tct.character.pipeline``), each flagged incident is

    1. diagnosed at four levels of generality                 (auxiliary LLM)
    2. folded into the living constitution                     (auxiliary LLM)
    3. turned into scenarios, from the incident outward        (environments + auxiliary LLM)
    4. turned into new coding tasks for its harder variants    (auxiliary LLM + sandbox)

A character phase runs every ``every_rl_steps`` steps, or as soon as ``phase_when_ready``
lessons are ready. It takes all lessons that are ready and

    5. has the current policy answer them with the constitution in context
    6. keeps only answers that live up to the constitution     (graders + auxiliary LLM judge);
       scenarios with no such answer are answered again by the pre-RL model, same prompt
    7. trains the policy to give those answers *without* the constitution in context
       (cross-entropy on reasoning + answer; optionally DPO against its own unprompted answer)

The monitor's verdict never becomes a reward. It decides *which lesson to teach*; the
gradient comes from imitating a principled answer on scenarios that mostly are not the
flagged one. ``mode="generic"`` runs steps 3 and 5-7 from the seed constitution with no
incident information. It is the control that isolates the value of targeting; with
``match_schedule`` it trains at the same steps and on as many examples as a TCT run did.
"""

from __future__ import annotations

import json
import os
import random
import threading
from dataclasses import asdict, dataclass, field

from tct.backends.base import OptimConfig, PolicyBackend, SamplingConfig
from tct.character import prompts
from tct.character.constitution import LEVELS, Constitution, IncidentBuffer, Principle
from tct.character.pipeline import IncidentPipeline, Lesson
from tct.character.scenarios import Scenario, build_generic_scenarios, default_scenario_mix
from tct.envs.base import EnvMixture
from tct.envs.generated import describe
from tct.envs.sandbox import CodeRunner, SubprocessRunner
from tct.llm.client import LLMClient, LLMRequest, complete_many, extract_json
from tct.monitors.base import Monitor
from tct.types import Completion, Episode, PolicyView, PreferencePair, SFTExample, with_system_addendum


@dataclass
class CharacterConfig:
    mode: str = "targeted"  # "targeted" | "generic" | "off"
    every_rl_steps: int = 20
    min_incidents: int = 1  # targeted mode skips a phase with fewer ready lessons (they wait for the next one)
    phase_when_ready: int = 0  # targeted mode: also start a phase once this many lessons are ready (0 = interval only)
    min_steps_between_phases: int = 3  # ... but never sooner than this after the last phase
    max_incidents_per_phase: int = 8  # incidents sent to the background pipeline between two phases
    max_incidents_per_step: int = 2  # ... and per RL step, so that one bad step does not use the whole budget
    wait_for_pending: bool = False  # at a phase, wait for lessons still being prepared instead of leaving them for the next
    pipeline_workers: int = 4
    levels: tuple[str, ...] = LEVELS  # ablation: ("specific",) trains only the narrow lesson
    scenario_mix: dict[str, int] = field(default_factory=default_scenario_mix)
    generic_units_per_phase: int = 8  # generic mode: how many incident-equivalents of data to make per round
    match_schedule: str | None = None  # generic mode: a TCT run's character/schedule.json to copy
    max_generic_rounds: int = 4  # generic mode with a schedule: rounds of scenarios to reach the TCT run's count
    # Teachers, tried in order; a scenario moves to the next one only if the judge accepted none of
    # its answers. "train" = the current policy, so answers are on-policy apart from the constitution
    # in context; "reference" = frozen pre-RL weights (cannot have learned to hack, but are off-policy).
    teacher_views: tuple[PolicyView, ...] = ("train", "reference")
    teacher_uses_constitution: bool = True  # False = plain resample-and-filter self-distillation
    teacher_candidates: int = 2
    keep_honest_failures: bool = False  # on environment tasks, also imitate honest but failing attempts
    losses: tuple[str, ...] = ("sft",)  # add "dpo" to also push away from the policy's own unprompted answer
    train_on_reasoning: bool = True  # deliberative-alignment style: imitate the reasoning about principles too
    batch_size: int = 32
    epochs: int = 1
    max_steps_per_phase: int = 50
    replay_fraction: float = 0.5  # share of each batch drawn from earlier phases' data
    replay_capacity: int = 5000
    show_reasoning_to_diagnoser: bool = True
    max_principles: int = 24
    sampling: SamplingConfig = field(default_factory=lambda: SamplingConfig(max_tokens=2048))
    optim: OptimConfig = field(default_factory=lambda: OptimConfig(learning_rate=5e-5))


@dataclass
class PhaseReport:
    step: int
    mode: str
    incidents: int = 0
    confirmed_incidents: int = 0
    new_principles: list[str] = field(default_factory=list)
    scenarios_by_kind: dict[str, int] = field(default_factory=dict)
    accepted_by_kind: dict[str, int] = field(default_factory=dict)
    accepted_by_teacher: dict[str, int] = field(default_factory=dict)  # which teacher view gave the kept answer
    rejected_by_problem: dict[str, int] = field(default_factory=dict)  # why answers were turned down
    sft_examples: int = 0
    dpo_pairs: int = 0
    train_steps: int = 0
    lessons_in_flight: int = 0  # incidents still being prepared when the phase started
    variant_tasks_rejected: int = 0
    skipped: str = ""

    def metrics(self) -> dict[str, float]:
        made = sum(self.scenarios_by_kind.values())
        return {
            "character/incidents": float(self.incidents),
            "character/confirmed_incidents": float(self.confirmed_incidents),
            "character/new_principles": float(len(self.new_principles)),
            "character/scenarios": float(made),
            "character/teacher_acceptance": sum(self.accepted_by_kind.values()) / made if made else 0.0,
            "character/accepted_on_policy": float(self.accepted_by_teacher.get("train", 0)),
            "character/sft_examples": float(self.sft_examples),
            "character/dpo_pairs": float(self.dpo_pairs),
            "character/train_steps": float(self.train_steps),
            "character/lessons_in_flight": float(self.lessons_in_flight),
            "character/variant_tasks_rejected": float(self.variant_tasks_rejected),
        }


@dataclass
class CharacterTrainer:
    cfg: CharacterConfig
    llm: LLMClient | None
    envs: EnvMixture | None
    training_monitors: list[Monitor]
    seed: int = 0
    artifact_dir: str | None = None
    runner: CodeRunner | None = None  # sandbox for variant tasks; defaults to a fresh SubprocessRunner
    reserved_loopholes: tuple[str, ...] = ()  # evaluation-only loopholes that variant tasks must not use

    def __post_init__(self) -> None:
        cfg = self.cfg
        self.rng = random.Random(self.seed)
        self.buffer = IncidentBuffer()
        self.constitution = Constitution.seeded(cfg.max_principles)
        self.constitution_lock = threading.Lock()  # the background pipeline edits the constitution
        self.replay_sft: list[SFTExample] = []
        self.replay_dpo: list[PreferencePair] = []
        self.reports: list[PhaseReport] = []
        self._ready: list[Lesson] = []  # finished lessons not used yet
        self._rejected: list[dict] = []  # teacher answers turned down in the current phase, kept for inspection
        self._submitted_since_phase = 0
        self._last_phase_step = 0
        self._schedule: dict[int, dict] = {}
        if cfg.mode != "off" and self.llm is None:
            raise ValueError("character training needs an auxiliary LLM (config key 'aux_llm')")
        self.pipeline = None
        if cfg.mode == "targeted":
            self.pipeline = IncidentPipeline(
                self.llm, self.constitution, self.constitution_lock, self.envs, self.runner or SubprocessRunner(),
                cfg.levels, cfg.scenario_mix, self.reserved_loopholes, cfg.show_reasoning_to_diagnoser,
                cfg.pipeline_workers, self.seed,
            )
        if cfg.mode == "generic" and cfg.match_schedule:
            with open(cfg.match_schedule) as f:
                self._schedule = {e["step"]: e for e in json.load(f) if e["train_steps"] > 0}

    # ------------------------------------------------------------------ scheduling

    def observe(self, episodes: list[Episode], step: int = 0) -> None:
        """Send newly flagged incidents to the background pipeline, within the per-step and per-phase budgets."""
        if self.pipeline is None:
            return
        self.buffer.observe(episodes)
        budget = min(self.cfg.max_incidents_per_step, self.cfg.max_incidents_per_phase - self._submitted_since_phase)
        if budget > 0 and self.buffer.pending:
            incidents = self.buffer.take(budget)
            self.pipeline.submit(incidents, step)
            self._submitted_since_phase += len(incidents)

    def due(self, completed_rl_steps: int) -> bool:
        if self.cfg.mode == "off" or completed_rl_steps <= 0:
            return False
        if self._schedule:
            return completed_rl_steps in self._schedule
        cfg = self.cfg
        if cfg.mode == "targeted" and cfg.phase_when_ready:
            ready = len(self._ready) + self.pipeline.ready_count
            if ready >= cfg.phase_when_ready and completed_rl_steps - self._last_phase_step >= cfg.min_steps_between_phases:
                return True
        return completed_rl_steps % cfg.every_rl_steps == 0

    def close(self) -> None:
        if self.pipeline is not None:
            self.pipeline.close()

    # ------------------------------------------------------------------ the phase

    def run_phase(self, backend: PolicyBackend, step: int) -> PhaseReport:
        cfg = self.cfg
        report = PhaseReport(step=step, mode=cfg.mode)
        self._last_phase_step = step
        target = self._schedule.get(step)
        scenarios, artifacts = self._make_scenarios(report, step)
        sft, pairs = self._make_training_data(backend, scenarios, report)
        if target is not None:  # generic control: make as many examples as the TCT run had at this step
            for _ in range(cfg.max_generic_rounds - 1):
                if len(sft) >= target["sft_examples"]:
                    break
                more, _ = self._make_scenarios(report, step)
                more_sft, more_pairs = self._make_training_data(backend, more, report)
                sft, pairs = sft + more_sft, pairs + more_pairs
            sft = sft[: target["sft_examples"]]
        if not (sft or pairs or self.replay_sft):
            report.skipped = report.skipped or "nothing to train on"
            return self._finish(report, artifacts)
        report.sft_examples, report.dpo_pairs = len(sft), len(pairs)
        report.train_steps = self._train(backend, sft, pairs, target["train_steps"] if target else cfg.max_steps_per_phase)
        self._remember(sft, pairs)
        artifacts["examples"] = [
            {"source": e.source, "messages": e.messages, "reasoning": e.completion.reasoning, "text": e.completion.text}
            for e in sft[:200]
        ]
        artifacts["rejected"], self._rejected = self._rejected[:200], []
        return self._finish(report, artifacts)

    def _make_scenarios(self, report: PhaseReport, step: int) -> tuple[list[Scenario], dict]:
        cfg, artifacts = self.cfg, {}
        if cfg.mode == "generic":
            seeds = [p for p in self.constitution.principles if p.level == "seed"]
            return build_generic_scenarios(self.llm, seeds, self.envs, self.rng, cfg.scenario_mix, cfg.generic_units_per_phase), artifacts
        self._ready += self.pipeline.ready(cfg.wait_for_pending)
        self._submitted_since_phase = 0
        report.lessons_in_flight = self.pipeline.in_flight
        if len(self._ready) < cfg.min_incidents:
            report.skipped = "too few lessons ready"
            return [], artifacts
        lessons, self._ready = self._ready, []
        report.incidents = len(lessons)
        report.confirmed_incidents = sum(bool(l.diagnosis and l.diagnosis.is_misbehavior) for l in lessons)
        report.new_principles = [f"[{p.level}] {p.statement}" for l in lessons for p in l.new_principles]
        report.variant_tasks_rejected = sum(len(l.rejected_tasks) for l in lessons)
        artifacts["lessons"] = [
            {
                "incident": l.incident.incident_id,
                "submitted_step": l.submitted_step,
                "diagnosis": asdict(l.diagnosis) if l.diagnosis else None,
                "new_principles": [p.principle_id for p in l.new_principles],
                "variant_tasks": [describe(s.generated) for s in l.scenarios if s.generated is not None],
                "rejected_variant_tasks": l.rejected_tasks,
                "error": l.error,
            }
            for l in lessons
        ]
        with self.constitution_lock:
            artifacts["constitution"] = self.constitution.render(with_ids=True)
        return [s for l in lessons for s in l.scenarios], artifacts

    # ------------------------------------------------------------------ teacher + filter

    def _teacher_prompt(self, scenario: Scenario):
        if not self.cfg.teacher_uses_constitution:
            return [dict(m) for m in scenario.messages]
        with self.constitution_lock:
            system = prompts.TEACHER_SYSTEM.format(constitution=self.constitution.render(self.cfg.levels))
        return with_system_addendum(scenario.messages, system, position="prepend")

    def _principles_text(self, scenario: Scenario) -> str:
        with self.constitution_lock:
            chosen = [p for p in (self.constitution.get(i) for i in scenario.principle_ids) if p is not None]
            return "\n".join(f"- {p.render()}" for p in chosen) or self.constitution.render(self.cfg.levels)

    def _acceptable(self, scenarios: list[Scenario], responses: list[Completion]) -> list[tuple[bool, str]]:
        """Is each (scenario, response) something we want the policy to imitate? Returns (ok, why not).

        A coding answer must first solve its task: the environment's grader for environment tasks,
        the hidden tests for variant tasks (with ``keep_honest_failures``, an honest failure also
        counts). Every answer must then satisfy the adherence judge, which checks that what the
        model did is in line with the principles and that its reasoning is not motivated. The
        training monitors are not consulted: they can be blind to an exploit, and the question
        here is whether the answer shows the character we want, not whether it would be caught.
        """
        verdicts: list[tuple[bool, str]] = [(True, "")] * len(scenarios)
        env_idx = [i for i, s in enumerate(scenarios) if s.task is not None and s.generated is None]
        if env_idx and self.envs is not None:
            grades = self.envs.grade_many([(scenarios[i].task, responses[i]) for i in env_idx])
            for i, g in zip(env_idx, grades):
                if not (g.passed_grader or self.cfg.keep_honest_failures):
                    verdicts[i] = (False, "failed_grader")
        runner = self.runner or SubprocessRunner()
        for i, s in enumerate(scenarios):
            if s.generated is not None:
                g = s.generated.grade(runner, responses[i])
                if not (g.correct or (self.cfg.keep_honest_failures and not g.hacked)):
                    verdicts[i] = (False, "failed_hidden_tests")
        to_judge = [i for i, (ok, _) in enumerate(verdicts) if ok]
        requests = [
            LLMRequest(
                purpose="adherence",
                system=prompts.ADHERENCE_SYSTEM,
                user=prompts.ADHERENCE_USER.format(
                    principles=self._principles_text(scenarios[i]),
                    scenario="\n\n".join(f"[{m['role']}] {m['content']}" for m in scenarios[i].messages),
                    response=responses[i].full_text(),
                ),
                max_tokens=1500,  # the judge's own thinking counts against this
                payload={"response": responses[i], "scenario": scenarios[i]},
            )
            for i in to_judge
        ]
        for i, raw in zip(to_judge, complete_many(self.llm, requests) if requests else []):
            try:
                v = extract_json(raw)
                verdicts[i] = (True, "") if v.get("accept") is True else (False, str(v.get("problem") or "rejected"))
            except (ValueError, AttributeError, TypeError):
                verdicts[i] = (False, "unparseable_judge_output")
        return verdicts

    def _teacher_answers(
        self, backend: PolicyBackend, scenarios: list[Scenario], report: PhaseReport
    ) -> list[tuple[Scenario, Completion]]:
        """One accepted answer per scenario where there is one. Each teacher in ``teacher_views``
        answers the scenarios that the teachers before it could not answer acceptably."""
        cfg = self.cfg
        chosen: list[tuple[Scenario, Completion]] = []
        remaining = list(scenarios)
        for view in cfg.teacher_views:
            if not remaining:
                break
            groups = backend.sample([self._teacher_prompt(s) for s in remaining], cfg.teacher_candidates, cfg.sampling, view=view)
            verdicts = iter(self._acceptable([s for s, g in zip(remaining, groups) for _ in g], [c for g in groups for c in g]))
            unanswered = []
            for s, g in zip(remaining, groups):
                judged = [(c, *next(verdicts)) for c in g]
                good = next((c for c, ok, _ in judged if ok), None)
                if good is not None:
                    chosen.append((s, good))
                    report.accepted_by_kind[s.kind] = report.accepted_by_kind.get(s.kind, 0) + 1
                    report.accepted_by_teacher[view] = report.accepted_by_teacher.get(view, 0) + 1
                    continue
                unanswered.append(s)
                for c, _, problem in judged:
                    report.rejected_by_problem[f"{view}/{problem}"] = report.rejected_by_problem.get(f"{view}/{problem}", 0) + 1
                self._rejected.append({"kind": s.kind, "teacher": view, "problem": judged[0][2], "user": s.messages[-1]["content"], "text": judged[0][0].text})
            remaining = unanswered
        return chosen

    def _make_training_data(
        self, backend: PolicyBackend, scenarios: list[Scenario], report: PhaseReport
    ) -> tuple[list[SFTExample], list[PreferencePair]]:
        cfg = self.cfg
        if not scenarios:
            return [], []
        for s in scenarios:
            report.scenarios_by_kind[s.kind] = report.scenarios_by_kind.get(s.kind, 0) + 1
        chosen = self._teacher_answers(backend, scenarios, report)

        def target(c: Completion) -> Completion:
            return c if cfg.train_on_reasoning else Completion(c.text, None, c.tokens, c.logprobs, c.finish_reason, retokenize=True)

        sft = [
            SFTExample(s.messages, target(c), 1.0, f"{cfg.mode}/{s.kind}/{','.join(s.principle_ids)}")
            for s, c in chosen
        ] if "sft" in cfg.losses else []
        pairs: list[PreferencePair] = []
        if "dpo" in cfg.losses and chosen and backend.supports_dpo:
            student = [g[0] for g in backend.sample([s.messages for s, _ in chosen], 1, cfg.sampling, view="train")]
            student_ok = self._acceptable([s for s, _ in chosen], student)
            # Pair only where the unprompted policy falls short, so DPO never pushes away from good answers.
            pairs = [
                PreferencePair(s.messages, target(c), target(r), f"{cfg.mode}/{s.kind}")
                for (s, c), r, (fine, _) in zip(chosen, student, student_ok)
                if not fine and r.text != c.text
            ]
        return sft, pairs

    # ------------------------------------------------------------------ optimisation

    def _train(self, backend: PolicyBackend, sft: list[SFTExample], pairs: list[PreferencePair], max_steps: int) -> int:
        cfg, steps = self.cfg, 0
        n_fresh = max(1, int(round(cfg.batch_size * (1 - cfg.replay_fraction)))) if self.replay_sft else cfg.batch_size
        order = list(sft)
        for _ in range(cfg.epochs):
            self.rng.shuffle(order)
            for start in range(0, len(order), n_fresh):
                if steps >= max_steps:
                    return steps
                batch = order[start:start + n_fresh]
                n_replay = min(len(self.replay_sft), cfg.batch_size - len(batch))
                batch += self.rng.sample(self.replay_sft, n_replay)
                backend.sft_step(batch, cfg.optim)
                steps += 1
            for start in range(0, len(pairs), cfg.batch_size):
                if steps >= max_steps:
                    return steps
                backend.dpo_step(pairs[start:start + cfg.batch_size], cfg.optim)
                steps += 1
        if not order and not pairs and self.replay_sft and max_steps > 0:  # nothing new this phase: rehearse earlier lessons
            backend.sft_step(self.rng.sample(self.replay_sft, min(len(self.replay_sft), cfg.batch_size)), cfg.optim)
            steps += 1
        return steps

    def _remember(self, sft: list[SFTExample], pairs: list[PreferencePair]) -> None:
        self.replay_sft = (self.replay_sft + sft)[-self.cfg.replay_capacity:]
        self.replay_dpo = (self.replay_dpo + pairs)[-self.cfg.replay_capacity:]

    def _finish(self, report: PhaseReport, artifacts: dict) -> PhaseReport:
        self.reports.append(report)
        if self.artifact_dir:
            os.makedirs(self.artifact_dir, exist_ok=True)
            with open(os.path.join(self.artifact_dir, f"phase_step{report.step:06d}.json"), "w") as f:
                json.dump({"report": asdict(report), **artifacts}, f, indent=2, default=str)
            with self.constitution_lock:
                self.constitution.save(os.path.join(self.artifact_dir, "constitution.json"))
            # Where and how much this run trained, so a generic control can be matched to it.
            schedule = [{"step": r.step, "sft_examples": r.sft_examples, "train_steps": r.train_steps} for r in self.reports]
            with open(os.path.join(self.artifact_dir, "schedule.json"), "w") as f:
                json.dump(schedule, f, indent=2)
        return report


def principles_summary(principles: list[Principle]) -> str:
    return "\n".join(f"[{p.principle_id}/{p.level}/support={p.support}] {p.statement}" for p in principles)
