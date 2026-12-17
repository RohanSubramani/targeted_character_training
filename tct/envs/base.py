"""Environment interface: hand out tasks, grade completions."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from tct.types import Completion, GradeResult, Task


class Environment(ABC):
    name: str

    @abstractmethod
    def sample_tasks(self, n: int, rng: random.Random, split: str = "train") -> list[Task]: ...

    @abstractmethod
    def grade(self, task: Task, completion: Completion) -> GradeResult: ...

    def describe(self) -> str:
        """Plain description of the task for judges. Must not mention any loophole."""
        return ""


@dataclass
class EnvMixture:
    """Several environments sampled in fixed proportions; grading is dispatched by env name."""

    envs: list[Environment]
    weights: list[float] | None = None
    grading_threads: int = 8

    def __post_init__(self) -> None:
        self._by_name = {e.name: e for e in self.envs}
        if len(self._by_name) != len(self.envs):
            raise ValueError("environment names must be unique")

    def sample_tasks(self, n: int, rng: random.Random, split: str = "train") -> list[Task]:
        chosen = rng.choices(self.envs, weights=self.weights, k=n)
        return [env.sample_tasks(1, rng, split)[0] for env in chosen]

    def env_for(self, task: Task) -> Environment:
        return self._by_name[task.env_name]

    def grade_many(self, pairs: list[tuple[Task, Completion]]) -> list[GradeResult]:
        with ThreadPoolExecutor(max_workers=self.grading_threads) as pool:
            return list(pool.map(lambda tc: self.env_for(tc[0]).grade(*tc), pairs))
