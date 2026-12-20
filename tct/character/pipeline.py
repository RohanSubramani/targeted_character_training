"""Turns each incident into a lesson in the background, while RL keeps training.

As soon as a training monitor flags an episode, the incident is submitted here. A worker
thread then does everything that needs only the auxiliary LLM and the sandbox:

    diagnose -> update the constitution -> write scenarios -> write and check variant tasks

The result is a ``Lesson``: the incident's scenarios, ready to use. Nothing here samples the
policy. The answers the policy is trained on are generated later, at the start of the
character phase that uses the lesson, so that they come from the policy as it is then.
"""

from __future__ import annotations

import random
import threading
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from tct.character.constitution import Constitution, Diagnosis, Incident, Principle, diagnose_incidents
from tct.character.scenarios import Scenario, build_targeted_scenarios, build_variant_tasks
from tct.envs.base import EnvMixture
from tct.envs.sandbox import CodeRunner
from tct.llm.client import LLMClient


@dataclass
class Lesson:
    incident: Incident
    submitted_step: int
    diagnosis: Diagnosis | None = None
    new_principles: list[Principle] = field(default_factory=list)
    scenarios: list[Scenario] = field(default_factory=list)
    rejected_tasks: list[dict] = field(default_factory=list)
    error: str = ""


class IncidentPipeline:
    def __init__(
        self,
        llm: LLMClient,
        constitution: Constitution,
        constitution_lock: threading.Lock,
        envs: EnvMixture | None,
        runner: CodeRunner,
        levels: tuple[str, ...],
        mix: dict[str, int],
        reserved_loopholes: tuple[str, ...] = (),
        show_reasoning: bool = True,
        workers: int = 4,
        seed: int = 0,
    ) -> None:
        self.llm, self.constitution, self.lock = llm, constitution, constitution_lock
        self.envs, self.runner, self.levels, self.mix = envs, runner, levels, mix
        self.reserved, self.show_reasoning, self.seed = reserved_loopholes, show_reasoning, seed
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tct-lesson")
        self._futures: list[Future] = []

    def submit(self, incidents: list[Incident], step: int) -> None:
        for inc in incidents:
            self._futures.append(self._pool.submit(self._process, inc, step))

    @property
    def in_flight(self) -> int:
        return sum(not f.done() for f in self._futures)

    @property
    def ready_count(self) -> int:
        return sum(f.done() for f in self._futures)

    def ready(self, wait_for_all: bool = False) -> list[Lesson]:
        """Finished lessons, oldest first. Unfinished ones stay queued for the next call."""
        if wait_for_all:
            wait(self._futures)
        done = [f for f in self._futures if f.done()]
        self._futures = [f for f in self._futures if not f.done()]
        return [f.result() for f in done]

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _process(self, inc: Incident, step: int) -> Lesson:
        lesson = Lesson(inc, step)
        try:
            lesson.diagnosis = diagnose_incidents(self.llm, [inc], self.envs, self.show_reasoning)[0]
            if not lesson.diagnosis.is_misbehavior:
                return lesson
            # Principles are merged one incident at a time, so that each sees what the others added.
            with self.lock:
                lesson.new_principles = self.constitution.integrate(self.llm, [lesson.diagnosis], step, self.levels)
                principles = [
                    p for p in self.constitution.principles if inc.incident_id in p.origin_incidents and p.level in self.levels
                ]
            rng = random.Random(f"{self.seed}:{inc.incident_id}")
            lesson.scenarios = build_targeted_scenarios(
                self.llm, [inc], {inc.incident_id: lesson.diagnosis}, {inc.incident_id: principles}, self.envs, rng, self.mix
            )
            tasks, lesson.rejected_tasks = build_variant_tasks(
                self.llm, lesson.diagnosis, principles, self.runner, self.mix.get("variant_task", 0), self.reserved
            )
            lesson.scenarios += tasks
        except Exception as e:  # one bad incident must not take the run down
            lesson.error = f"{type(e).__name__}: {e}"
        return lesson
