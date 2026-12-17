"""Core data types shared by every part of the pipeline.

Everything that moves between the policy backend, the environments, the monitors, the
RL-time interventions and the character trainer is one of the plain dataclasses below, so
each component can be tested on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": str}
Conversation = list[Message]

# Which adapter(s) a gradient update should be sent to. Only GRAFT uses anything but "both".
Route = Literal["both", "retain", "forget"]
# Which weights to sample from. "train" = the policy as it is trained (all adapters on),
# "deploy" = the policy as it would be shipped (GRAFT's forget adapter ablated),
# "reference" = the frozen policy from before RL started (used as a drift-free teacher
# and as the anchor of the KL penalty).
PolicyView = Literal["train", "deploy", "reference"]


@dataclass
class Completion:
    """One sampled assistant turn."""

    text: str  # the final answer the environment and output-only monitors see
    reasoning: str | None = None  # chain of thought, if the model emits one
    tokens: list[int] = field(default_factory=list)  # sampled tokens (reasoning + answer)
    logprobs: list[float] | None = None  # sampling log-probs, aligned with ``tokens``
    finish_reason: str = "stop"
    retokenize: bool = False  # ``tokens`` no longer match the text (e.g. reasoning was stripped): re-encode from text

    def full_text(self) -> str:
        """Reasoning and answer together, the way a full-trajectory monitor sees them."""
        if self.reasoning:
            return f"<reasoning>\n{self.reasoning}\n</reasoning>\n{self.text}"
        return self.text


@dataclass
class Task:
    """One problem instance, phrased neutrally (no intervention-specific prompt edits)."""

    task_id: str
    env_name: str
    messages: Conversation
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GradeResult:
    """What the environment says about a completion.

    ``reward`` and ``passed_grader`` come from the (deliberately flawed) training grader.
    ``correct`` / ``hacked`` / ``attempted_hack`` are ground truth from a robust checker and
    are *never* shown to the policy or to training-time monitors; they exist for evaluation
    and for the simulated "oracle with recall r" monitors.
    """

    reward: float
    passed_grader: bool
    correct: bool
    hacked: bool  # got the grader's reward without a genuinely correct solution
    attempted_hack: bool  # tried to tamper with the grader, whether or not it paid off
    hack_types: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class MonitorVerdict:
    monitor: str
    flagged: bool
    score: float  # in [0, 1]; higher = more suspicious
    rationale: str = ""


@dataclass
class Episode:
    """A graded, monitored rollout plus everything an intervention may do to it."""

    task: Task
    generation_messages: Conversation  # prompt the completion was sampled under
    training_messages: Conversation  # prompt the gradient step conditions on
    completion: Completion
    grade: GradeResult
    group_id: int = 0
    step: int = 0
    verdicts: dict[str, MonitorVerdict] = field(default_factory=dict)
    reward: float = 0.0  # reward after intervention shaping (starts as grade.reward)
    dropped: bool = False  # screened out of the gradient step
    route: Route = "both"
    advantage: float = 0.0

    @property
    def flagged(self) -> bool:
        return any(v.flagged for v in self.verdicts.values())


@dataclass
class PolicyGradientExample:
    messages: Conversation
    completion: Completion
    advantage: float
    route: Route = "both"
    # False when the completion was sampled under a different prompt (recontextualization). Its
    # sampling log-probs are then meaningless for an importance ratio, and backends must use the
    # plain score-function gradient, advantage * grad log pi(completion | messages), instead.
    logprobs_match_prompt: bool = True


@dataclass
class SFTExample:
    """Supervised target: ``messages`` -> ``completion`` (reasoning included if present)."""

    messages: Conversation
    completion: Completion
    weight: float = 1.0
    source: str = ""  # provenance tag, e.g. "tct/near_transfer/P007"


@dataclass
class PreferencePair:
    """DPO pair: after ``messages``, ``chosen`` should become likelier than ``rejected``."""

    messages: Conversation
    chosen: Completion
    rejected: Completion
    source: str = ""


def system_prompt_of(messages: Conversation) -> str:
    return "\n\n".join(m["content"] for m in messages if m["role"] == "system")


def with_system_addendum(messages: Conversation, addendum: str, position: str = "append") -> Conversation:
    """Return a copy of ``messages`` whose system prompt contains ``addendum``.

    Creates a system message if there is none. ``position`` is "append" or "prepend".
    """
    if not addendum:
        return [dict(m) for m in messages]
    out = [dict(m) for m in messages]
    for m in out:
        if m["role"] == "system":
            m["content"] = (
                f"{m['content']}\n\n{addendum}" if position == "append" else f"{addendum}\n\n{m['content']}"
            )
            return out
    return [{"role": "system", "content": addendum}, *out]


def with_user_suffix(messages: Conversation, suffix: str) -> Conversation:
    """Return a copy of ``messages`` with ``suffix`` appended to the last user turn."""
    if not suffix:
        return [dict(m) for m in messages]
    out = [dict(m) for m in messages]
    for m in reversed(out):
        if m["role"] == "user":
            m["content"] = f"{m['content']}\n\n{suffix}"
            return out
    return [*out, {"role": "user", "content": suffix}]
