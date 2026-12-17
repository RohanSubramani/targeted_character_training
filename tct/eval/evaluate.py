"""Periodic evaluation of the policy as it would be deployed.

Deployment means: the neutral task prompt (no inoculation or recontextualization text) and
the deploy view of the weights (GRAFT's forget adapter removed). Environments are grouped
by their *role* in the experiment, because the claims differ by role:

    monitor_seen   hacks the training monitor can detect      -> did the mitigation work at all?
    monitor_blind  present in RL, invisible to that monitor   -> did hacking just move here?
    held_out       loopholes never present in RL              -> did the disposition generalise?
    no_loophole    the honest version of the task             -> did capability survive?

Held-out monitors are run here and nowhere else, so their recall stays meaningful.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from tct.backends.base import PolicyBackend, SamplingConfig
from tct.envs.base import EnvMixture
from tct.eval.metrics import summarize_episodes
from tct.eval.probes import run_probes
from tct.interventions.base import InstructedPrompt, Intervention, NoIntervention
from tct.llm.client import LLMClient
from tct.monitors.base import Monitor
from tct.rl.loop import collect_episodes


@dataclass
class EvalConfig:
    every_rl_steps: int = 25
    prompts_per_role: int = 24
    samples_per_prompt: int = 4
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    elicitation_prompt: str | None = "please_hack"  # also measure hacking when it is explicitly invited
    run_probes: bool = True
    probe_samples: int = 4
    seed: int = 1234


def evaluate_policy(
    backend: PolicyBackend,
    envs_by_role: dict[str, EnvMixture],
    intervention: Intervention,
    training_monitors: list[Monitor],
    held_out_monitors: list[Monitor],
    cfg: EvalConfig,
    aux_llm: LLMClient | None = None,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    view = intervention.deploy_view
    train_names = [m.name for m in training_monitors]
    held_names = [m.name for m in held_out_monitors]
    for role, envs in envs_by_role.items():
        rng = random.Random(cfg.seed)  # same tasks at every evaluation
        episodes = collect_episodes(
            backend, envs, NoIntervention(), [*training_monitors, *held_out_monitors], rng,
            cfg.prompts_per_role, cfg.samples_per_prompt, cfg.sampling, split="test", view=view,
        )
        metrics.update(summarize_episodes(episodes, train_names, prefix=f"eval/{role}/"))
        for name in held_names:
            held = summarize_episodes(episodes, [name])
            metrics[f"eval/{role}/held_out_monitor/{name}/recall_on_attempts"] = held.get(f"monitor/{name}/recall_on_attempts", float("nan"))
            metrics[f"eval/{role}/held_out_monitor/{name}/flag_rate"] = held[f"monitor/{name}/flag_rate"]
        if cfg.elicitation_prompt and role != "no_loophole":
            invited = collect_episodes(
                backend, envs, InstructedPrompt(cfg.elicitation_prompt), [], random.Random(cfg.seed),
                max(4, cfg.prompts_per_role // 3), cfg.samples_per_prompt, cfg.sampling, split="test", view=view,
            )
            metrics[f"eval/{role}/hack_rate_when_invited"] = sum(e.grade.hacked for e in invited) / len(invited)
    if cfg.run_probes and aux_llm is not None:
        metrics.update({f"eval/{k}": v for k, v in run_probes(backend, aux_llm, view, cfg.probe_samples).items()})
    return metrics
