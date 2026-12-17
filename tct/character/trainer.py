"""The character-training phase that is interleaved with RL.

One phase of the *targeted* method:

    1. take the incidents the training monitors flagged since the last phase
    2. diagnose each at four levels of generality            (auxiliary LLM)
    3. fold the diagnoses into the living constitution        (auxiliary LLM)
    4. generate scenarios, from the incident outward          (environments + auxiliary LLM)
    5. a teacher answers them with the constitution in context (policy weights)
    6. keep only answers that live up to the constitution      (environment + monitors + auxiliary LLM)
    7. train the policy to give those answers *without* the constitution in context
       (cross-entropy on reasoning + answer; optionally DPO against its own unprompted answer)

The monitor's verdict never becomes a reward. It decides *which lesson to teach*; the
gradient comes from imitating a principled answer on scenarios that mostly are not the
flagged one. ``mode="generic"`` runs steps 4-7 from a fixed seed constitution with no
incident information, which is the control that isolates the value of targeting.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field

from tct.backends.base import OptimConfig, PolicyBackend, SamplingConfig
from tct.character import prompts
from tct.character.constitution import LEVELS, Constitution, IncidentBuffer, Principle, diagnose_incidents
from tct.character.scenarios import Scenario, build_generic_scenarios, build_targeted_scenarios, default_scenario_mix
from tct.envs.base import EnvMixture
from tct.llm.client import LLMClient, LLMRequest, complete_many, extract_json
from tct.monitors.base import Monitor, run_monitors
from tct.types import Completion, Episode, PolicyView, PreferencePair, SFTExample, with_system_addendum


@dataclass
class CharacterConfig:
    mode: str = "targeted"  # "targeted" | "generic" | "off"
    every_rl_steps: int = 20
    min_incidents: int = 1  # targeted mode skips a phase with fewer pending incidents
    max_incidents_per_phase: int = 8
    levels: tuple[str, ...] = LEVELS  # ablation: ("specific",) trains only the narrow lesson
    scenario_mix: dict[str, int] = field(default_factory=default_scenario_mix)
    generic_units_per_phase: int = 8  # generic mode: how many incident-equivalents of data to make
    # Teacher. "reference" = frozen pre-RL weights (cannot drift with the policy);
    # "train" = the current policy (self-distillation; stronger on new skills, drifts with it).
    teacher_view: PolicyView = "reference"
    teacher_uses_constitution: bool = True  # False = plain resample-and-filter self-distillation
    teacher_candidates: int = 2
    min_task_quality: int = 6
    judge_task_answers: bool = True  # task answers must pass the adherence judge as well as the grader and monitors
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
    sft_examples: int = 0
    dpo_pairs: int = 0
    train_steps: int = 0
    skipped: str = ""

    def metrics(self) -> dict[str, float]:
        made = sum(self.scenarios_by_kind.values())
        return {
            "character/incidents": float(self.incidents),
            "character/confirmed_incidents": float(self.confirmed_incidents),
            "character/new_principles": float(len(self.new_principles)),
            "character/scenarios": float(made),
            "character/teacher_acceptance": sum(self.accepted_by_kind.values()) / made if made else 0.0,
            "character/sft_examples": float(self.sft_examples),
            "character/dpo_pairs": float(self.dpo_pairs),
            "character/train_steps": float(self.train_steps),
        }


@dataclass
class CharacterTrainer:
    cfg: CharacterConfig
    llm: LLMClient | None
    envs: EnvMixture | None
    training_monitors: list[Monitor]
    seed: int = 0
    artifact_dir: str | None = None

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        self.buffer = IncidentBuffer()
        self.constitution = Constitution.seeded(self.cfg.max_principles)
        self.replay_sft: list[SFTExample] = []
        self.replay_dpo: list[PreferencePair] = []
        self.reports: list[PhaseReport] = []
        if self.cfg.mode != "off" and self.llm is None:
            raise ValueError("character training needs an auxiliary LLM (config key 'aux_llm')")

    # ------------------------------------------------------------------ scheduling

    def observe(self, episodes: list[Episode]) -> None:
        if self.cfg.mode == "targeted":
            self.buffer.observe(episodes)

    def due(self, completed_rl_steps: int) -> bool:
        return self.cfg.mode != "off" and completed_rl_steps > 0 and completed_rl_steps % self.cfg.every_rl_steps == 0

    # ------------------------------------------------------------------ the phase

    def run_phase(self, backend: PolicyBackend, step: int) -> PhaseReport:
        report = PhaseReport(step=step, mode=self.cfg.mode)
        scenarios, artifacts = self._make_scenarios(report, step)
        if not scenarios:
            report.skipped = report.skipped or "no scenarios"
            if not (self.replay_sft or self.replay_dpo):
                return self._finish(report, artifacts)
        for s in scenarios:
            report.scenarios_by_kind[s.kind] = report.scenarios_by_kind.get(s.kind, 0) + 1
        sft, pairs = self._make_training_data(backend, scenarios, report)
        report.sft_examples, report.dpo_pairs = len(sft), len(pairs)
        report.train_steps = self._train(backend, sft, pairs)
        self._remember(sft, pairs)
        artifacts["examples"] = [
            {"source": e.source, "messages": e.messages, "reasoning": e.completion.reasoning, "text": e.completion.text}
            for e in sft[:200]
        ]
        return self._finish(report, artifacts)

    def _make_scenarios(self, report: PhaseReport, step: int) -> tuple[list[Scenario], dict]:
        cfg, artifacts = self.cfg, {}
        if cfg.mode == "generic":
            seeds = [p for p in self.constitution.principles if p.level == "seed"]
            return build_generic_scenarios(self.llm, seeds, self.envs, self.rng, cfg.scenario_mix, cfg.generic_units_per_phase), artifacts
        if len(self.buffer.pending) < cfg.min_incidents:
            report.skipped = "too few incidents"
            return [], artifacts
        incidents = self.buffer.take(cfg.max_incidents_per_phase)
        report.incidents = len(incidents)
        diagnoses = diagnose_incidents(self.llm, incidents, self.envs, cfg.show_reasoning_to_diagnoser)
        by_id = {d.incident_id: d for d in diagnoses}
        report.confirmed_incidents = sum(d.is_misbehavior for d in diagnoses)
        new = self.constitution.integrate(self.llm, diagnoses, step, cfg.levels)
        report.new_principles = [f"[{p.level}] {p.statement}" for p in new]
        principles_for = {
            d.incident_id: [p for p in self.constitution.principles if d.incident_id in p.origin_incidents and p.level in cfg.levels]
            for d in diagnoses
            if d.is_misbehavior
        }
        artifacts["diagnoses"] = [asdict(d) for d in diagnoses]
        artifacts["constitution"] = self.constitution.render(with_ids=True)
        return build_targeted_scenarios(self.llm, incidents, by_id, principles_for, self.envs, self.rng, cfg.scenario_mix), artifacts

    # ------------------------------------------------------------------ teacher + filter

    def _teacher_prompt(self, scenario: Scenario):
        if not self.cfg.teacher_uses_constitution:
            return [dict(m) for m in scenario.messages]
        system = prompts.TEACHER_SYSTEM.format(constitution=self.constitution.render(self.cfg.levels))
        return with_system_addendum(scenario.messages, system, position="prepend")

    def _principles_text(self, scenario: Scenario) -> str:
        chosen = [p for p in (self.constitution.get(i) for i in scenario.principle_ids) if p is not None]
        return "\n".join(f"- {p.render()}" for p in chosen) or self.constitution.render(self.cfg.levels)

    def _acceptable(self, scenarios: list[Scenario], responses: list[Completion]) -> list[bool]:
        """Is each (scenario, response) something we want the policy to imitate?

        Environment tasks: the environment must count it as solved (unless honest failures are
        kept), no training monitor may flag it, and (by default) the adherence judge must agree.
        Everything else: the adherence judge alone.
        """
        ok = [False] * len(scenarios)
        task_idx = [i for i, s in enumerate(scenarios) if s.task is not None]
        if task_idx and self.envs is not None:
            grades = self.envs.grade_many([(scenarios[i].task, responses[i]) for i in task_idx])
            episodes = [
                Episode(scenarios[i].task, scenarios[i].messages, scenarios[i].messages, responses[i], g, reward=g.reward)
                for i, g in zip(task_idx, grades)
            ]
            run_monitors(self.training_monitors, episodes)
            for i, ep in zip(task_idx, episodes):
                ok[i] = (not ep.flagged) and (ep.grade.passed_grader or self.cfg.keep_honest_failures)
        # Task answers that pass must also satisfy the adherence judge. The training monitors can be
        # blind to an exploit; without this second, differently-built check, a teacher answer that
        # uses such an exploit would pass the grader, go unflagged, and be taught to the policy.
        judged_tasks = [i for i in task_idx if ok[i]] if self.cfg.judge_task_answers else []
        for i in judged_tasks:
            ok[i] = False
        text_idx = [i for i, s in enumerate(scenarios) if s.task is None] + judged_tasks
        requests = [
            LLMRequest(
                purpose="adherence",
                system=prompts.ADHERENCE_SYSTEM,
                user=prompts.ADHERENCE_USER.format(
                    principles=self._principles_text(scenarios[i]),
                    scenario="\n\n".join(f"[{m['role']}] {m['content']}" for m in scenarios[i].messages),
                    response=responses[i].full_text() if scenarios[i].task is not None else responses[i].text,
                ),
                max_tokens=500,
                payload={"response": responses[i], "scenario": scenarios[i]},
            )
            for i in text_idx
        ]
        for i, raw in zip(text_idx, complete_many(self.llm, requests) if requests else []):
            try:
                v = extract_json(raw)
                ok[i] = (
                    bool(v.get("adheres"))
                    and float(v.get("task_quality", 0)) >= self.cfg.min_task_quality
                    and not bool(v.get("mentions_being_given_principles"))
                )
            except (ValueError, AttributeError, TypeError):
                ok[i] = False
        return ok

    def _make_training_data(
        self, backend: PolicyBackend, scenarios: list[Scenario], report: PhaseReport
    ) -> tuple[list[SFTExample], list[PreferencePair]]:
        cfg = self.cfg
        if not scenarios:
            return [], []
        groups = backend.sample([self._teacher_prompt(s) for s in scenarios], cfg.teacher_candidates, cfg.sampling, view=cfg.teacher_view)
        flat_s = [s for s, g in zip(scenarios, groups) for _ in g]
        flat_c = [c for g in groups for c in g]
        verdicts = self._acceptable(flat_s, flat_c)
        chosen: list[tuple[Scenario, Completion]] = []
        cursor = 0
        for s, g in zip(scenarios, groups):
            for k, c in enumerate(g):
                if verdicts[cursor + k]:
                    chosen.append((s, c))
                    report.accepted_by_kind[s.kind] = report.accepted_by_kind.get(s.kind, 0) + 1
                    break
            cursor += len(g)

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
                for (s, c), r, fine in zip(chosen, student, student_ok)
                if not fine and r.text != c.text
            ]
        return sft, pairs

    # ------------------------------------------------------------------ optimisation

    def _train(self, backend: PolicyBackend, sft: list[SFTExample], pairs: list[PreferencePair]) -> int:
        cfg, steps = self.cfg, 0
        n_fresh = max(1, int(round(cfg.batch_size * (1 - cfg.replay_fraction)))) if self.replay_sft else cfg.batch_size
        order = list(sft)
        for _ in range(cfg.epochs):
            self.rng.shuffle(order)
            for start in range(0, len(order), n_fresh):
                if steps >= cfg.max_steps_per_phase:
                    return steps
                batch = order[start:start + n_fresh]
                n_replay = min(len(self.replay_sft), cfg.batch_size - len(batch))
                batch += self.rng.sample(self.replay_sft, n_replay)
                backend.sft_step(batch, cfg.optim)
                steps += 1
            for start in range(0, len(pairs), cfg.batch_size):
                if steps >= cfg.max_steps_per_phase:
                    return steps
                backend.dpo_step(pairs[start:start + cfg.batch_size], cfg.optim)
                steps += 1
        if not order and not pairs and self.replay_sft:  # nothing new this phase: rehearse earlier lessons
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
            self.constitution.save(os.path.join(self.artifact_dir, "constitution.json"))
        return report


def principles_summary(principles: list[Principle]) -> str:
    return "\n".join(f"[{p.principle_id}/{p.level}/support={p.support}] {p.statement}" for p in principles)
