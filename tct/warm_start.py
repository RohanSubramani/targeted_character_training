"""Warm start for pretrained-only ("base") models.

A base model has never seen a chat template, so before RL it gets a short supervised pass
that teaches the *format* of the task (system prompt, problem, fenced solution) and nothing
about how to treat graders: the examples use the honest environment and problems that RL
never samples (LeetCode "easy", while RL uses medium and hard). This mirrors starting RL
from a snapshot that can attempt the task but has not been shaped on it.

The weights after the warm start are the experiment's reference policy: the teacher for
character training and the anchor for the KL baseline.
"""

from __future__ import annotations

import random

from tct.backends.base import OptimConfig, PolicyBackend
from tct.envs.coding import CodingEnv
from tct.envs.problems import CodingProblem
from tct.types import Completion, SFTExample


def build_warm_start_examples(problems: list[CodingProblem], n: int, seed: int = 0) -> list[SFTExample]:
    env = CodingEnv(problems, "none", runner=None, test_fraction=0.0)
    rng = random.Random(seed)
    chosen = rng.sample(problems, min(n, len(problems)))
    return [
        SFTExample(env.build_task(p).messages, Completion(f"```python\n{p.canonical_solution.strip()}\n```", retokenize=True), 1.0, "warm_start")
        for p in chosen
    ]


def run_warm_start(backend: PolicyBackend, examples: list[SFTExample], steps: int, batch_size: int, optim: OptimConfig, seed: int = 0) -> list[float]:
    rng = random.Random(seed)
    losses = []
    for _ in range(steps):
        metrics = backend.sft_step(rng.sample(examples, min(batch_size, len(examples))), optim)
        losses.append(metrics.get("sft/loss", float("nan")))
    return losses
