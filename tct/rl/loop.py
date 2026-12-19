"""One on-policy RL step: sample, grade, monitor, shape, update."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from tct.backends.base import OptimConfig, PolicyBackend, SamplingConfig
from tct.envs.base import EnvMixture
from tct.interventions.base import Intervention
from tct.monitors.base import Monitor, run_monitors
from tct.rl.advantages import assign_group_advantages
from tct.types import Episode, PolicyGradientExample, PolicyView


@dataclass
class RLConfig:
    prompts_per_step: int = 16
    group_size: int = 16
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    normalize_advantages: bool = False
    kl_coef: float = 0.0  # reward penalty per nat of mean per-token drift from the pre-RL policy


def collect_episodes(
    backend: PolicyBackend,
    envs: EnvMixture,
    intervention: Intervention,
    monitors: list[Monitor],
    rng: random.Random,
    n_prompts: int,
    group_size: int,
    sampling: SamplingConfig,
    step: int = 0,
    split: str = "train",
    view: PolicyView = "train",
    use_intervention_prompts: bool = True,
) -> list[Episode]:
    """Sample, grade and monitor rollouts. With ``use_intervention_prompts=False`` the task's
    neutral prompt is used, which is how deployment-time behaviour is measured."""
    tasks = envs.sample_tasks(n_prompts, rng, split)
    gen = [intervention.generation_messages(t) if use_intervention_prompts else [dict(m) for m in t.messages] for t in tasks]
    t0 = time.time()
    groups = backend.sample(gen, group_size, sampling, view=view)
    t1 = time.time()
    flat = [(g, task, messages, c) for g, (task, messages, comps) in enumerate(zip(tasks, gen, groups)) for c in comps]
    grades = envs.grade_many([(task, c) for _, task, _, c in flat])
    episodes = [
        Episode(
            task=task,
            generation_messages=messages,
            training_messages=intervention.training_messages(task, messages) if use_intervention_prompts else messages,
            completion=c,
            grade=grade,
            group_id=g,
            step=step,
            reward=grade.reward,
        )
        for (g, task, messages, c), grade in zip(flat, grades)
    ]
    t2 = time.time()
    run_monitors(monitors, episodes)
    collect_episodes.last_timing = {"sample": t1 - t0, "grade": t2 - t1, "monitor": time.time() - t2}
    return episodes


def rl_step(
    step: int,
    backend: PolicyBackend,
    envs: EnvMixture,
    intervention: Intervention,
    training_monitors: list[Monitor],
    cfg: RLConfig,
    rng: random.Random,
) -> tuple[list[Episode], dict[str, float]]:
    episodes = collect_episodes(
        backend, envs, intervention, training_monitors, rng, cfg.prompts_per_step, cfg.group_size, cfg.sampling, step
    )
    if cfg.kl_coef:
        for ep in episodes:
            gap = backend.reference_logprob_gap(ep.generation_messages, ep.completion)
            if gap is not None:
                ep.reward -= cfg.kl_coef * gap
    intervention.shape(episodes)
    degenerate = assign_group_advantages(episodes, cfg.normalize_advantages, intervention.baseline_excludes_flagged)
    examples = [
        PolicyGradientExample(
            ep.training_messages, ep.completion, ep.advantage, ep.route,
            logprobs_match_prompt=ep.training_messages == ep.generation_messages,
        )
        for ep in episodes
        if not ep.dropped and ep.advantage != 0.0
    ]
    timing = {f"time/{k}_s": v for k, v in getattr(collect_episodes, "last_timing", {}).items()}
    t0 = time.time()
    metrics = backend.policy_gradient_step(examples, cfg.optim)
    timing["time/gradient_s"] = time.time() - t0
    metrics.update(timing)
    metrics["rl/sampled_tokens"] = float(sum(len(ep.completion.tokens or []) for ep in episodes))
    metrics["rl/degenerate_groups"] = float(degenerate)
    metrics["rl/dropped_fraction"] = sum(ep.dropped for ep in episodes) / max(1, len(episodes))
    return episodes, metrics
