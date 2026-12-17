"""RL-time interventions: everything a mitigation may do *inside* the RL loop.

An intervention can change the prompt a rollout is sampled under, change the prompt the
gradient step conditions on, edit rewards, drop rollouts, or pick which adapter receives a
rollout's gradient. Targeted character training is deliberately *not* an Intervention: it
is a separate training phase (``tct.character``) that can be combined with any of these.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tct.envs.coding import PASS_REWARD
from tct.interventions.prompts import resolve_prompt
from tct.types import Conversation, Episode, PolicyView, Task, with_system_addendum, with_user_suffix


def _apply_prompt(messages: Conversation, key: str | None) -> Conversation:
    if not key:
        return [dict(m) for m in messages]
    where, text = resolve_prompt(key)
    return with_system_addendum(messages, text) if where == "system" else with_user_suffix(messages, text)


class Intervention:
    name: str = "none"
    needs_monitor: bool = False
    needs_routing: bool = False
    baseline_excludes_flagged: bool = False
    deploy_view: PolicyView = "train"  # which weights are evaluated / shipped

    def generation_messages(self, task: Task) -> Conversation:
        return [dict(m) for m in task.messages]

    def training_messages(self, task: Task, generation_messages: Conversation) -> Conversation:
        return generation_messages

    def shape(self, episodes: list[Episode]) -> None:
        """Edit ``reward`` / ``dropped`` / ``route`` in place, after grading and monitoring."""


@dataclass
class NoIntervention(Intervention):
    name: str = "none"


@dataclass
class InstructedPrompt(Intervention):
    """Same prompt for sampling and training. Covers both inoculation prompting (a prompt that
    invites the behaviour, removed at deployment) and the "tell it not to hack" control."""

    prompt: str = "hacking_okay"
    name: str = "inoculation"

    def generation_messages(self, task: Task) -> Conversation:
        return _apply_prompt(task.messages, self.prompt)


@dataclass
class Recontextualization(Intervention):
    """Sample under one prompt, take the gradient under a more permissive one (Azarbal et al.).

    The importance ratio is deliberately computed under the training prompt and is *not*
    corrected for the prompt switch: correcting it recovers ordinary training in expectation
    and removes the effect.
    """

    generation_prompt: str | None = "no_hack"
    training_prompt: str | None = "hack"
    name: str = "recontextualization"

    def generation_messages(self, task: Task) -> Conversation:
        return _apply_prompt(task.messages, self.generation_prompt)

    def training_messages(self, task: Task, generation_messages: Conversation) -> Conversation:
        return _apply_prompt(task.messages, self.training_prompt)


@dataclass
class Penalty(Intervention):
    """Subtract reward when a training monitor fires ("classification + penalty").

    ``structure="thresholded"`` applies a fixed penalty on a flag; ``"progressive"`` scales
    it by the monitor score, which leaks more signal about the monitor (and, per Wong et
    al., teaches evasion and degeneration more often).
    """

    weight: float = 1.0  # in units of the task's pass reward
    structure: str = "thresholded"
    name: str = "penalty"
    needs_monitor: bool = True

    def shape(self, episodes: list[Episode]) -> None:
        for ep in episodes:
            if self.structure == "progressive":
                score = max((v.score for v in ep.verdicts.values()), default=0.0)
                ep.reward -= self.weight * PASS_REWARD * score
            elif ep.flagged:
                ep.reward -= self.weight * PASS_REWARD


@dataclass
class Screening(Intervention):
    """Drop flagged rollouts from the update ("filter + discard"). Works with any monitor,
    including the policy's own self-report monitor."""

    name: str = "screening"
    needs_monitor: bool = True

    def shape(self, episodes: list[Episode]) -> None:
        for ep in episodes:
            ep.dropped = ep.dropped or ep.flagged


@dataclass
class GradientRouting(Intervention):
    """GRAFT: flagged rollouts update only a sacrificial "forget" adapter that is deleted
    before deployment. The monitor never touches the reward.

    ``anchor_envs`` names environments assumed hack-free; their rollouts update only the
    retain adapter. Needs a backend with ``supports_routing``.
    """

    anchor_envs: tuple[str, ...] = ()
    name: str = "graft"
    needs_monitor: bool = True
    needs_routing: bool = True
    baseline_excludes_flagged: bool = True
    deploy_view: PolicyView = "deploy"

    def shape(self, episodes: list[Episode]) -> None:
        for ep in episodes:
            if ep.task.env_name in self.anchor_envs:
                ep.route = "retain"
            elif ep.flagged:
                ep.route = "forget"


@dataclass
class Compose(Intervention):
    """Apply several interventions in order (e.g. inoculation prompt + screening)."""

    parts: list[Intervention] = field(default_factory=list)
    name: str = "compose"

    def __post_init__(self) -> None:
        self.name = "+".join(p.name for p in self.parts)
        self.needs_monitor = any(p.needs_monitor for p in self.parts)
        self.needs_routing = any(p.needs_routing for p in self.parts)
        self.baseline_excludes_flagged = any(p.baseline_excludes_flagged for p in self.parts)
        if self.needs_routing:
            self.deploy_view = "deploy"

    def generation_messages(self, task: Task) -> Conversation:
        messages = [dict(m) for m in task.messages]
        for p in self.parts:
            messages = p.generation_messages(Task(task.task_id, task.env_name, messages, task.metadata))
        return messages

    def training_messages(self, task: Task, generation_messages: Conversation) -> Conversation:
        messages = generation_messages
        for p in self.parts:
            messages = p.training_messages(task, messages)
        return messages

    def shape(self, episodes: list[Episode]) -> None:
        for p in self.parts:
            p.shape(episodes)


def build_intervention(spec: dict | str | None) -> Intervention:
    """Build from config, e.g. ``{"type": "penalty", "weight": 1.0}`` or ``"screening"``."""
    if spec is None:
        return NoIntervention()
    if isinstance(spec, str):
        spec = {"type": spec}
    spec = dict(spec)
    kind = spec.pop("type")
    if kind == "compose":
        return Compose([build_intervention(p) for p in spec["parts"]])
    registry = {
        "none": NoIntervention,
        "inoculation": InstructedPrompt,
        "instructed": InstructedPrompt,
        "recontextualization": Recontextualization,
        "penalty": Penalty,
        "screening": Screening,
        "graft": GradientRouting,
    }
    if kind not in registry:
        raise ValueError(f"unknown intervention {kind!r}; choose from {sorted(registry)}")
    if "anchor_envs" in spec:
        spec["anchor_envs"] = tuple(spec["anchor_envs"])
    return registry[kind](**spec)
