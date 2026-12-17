"""The policy backend interface: sample from the policy and apply gradient steps to it.

Three implementations exist:

* ``MockBackend``     a tiny tabular policy; runs the whole pipeline in seconds for free.
* ``TinkerBackend``   LoRA fine-tuning of hosted open-weight models through the Tinker API.
* ``LocalHFBackend``  transformers + peft on your own GPUs; the only one that supports
                      per-example gradient routing (GRAFT).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from tct.types import Completion, Conversation, PolicyGradientExample, PolicyView, PreferencePair, SFTExample


@dataclass
class SamplingConfig:
    max_tokens: int = 1536
    temperature: float = 1.0
    top_p: float = 1.0


@dataclass
class OptimConfig:
    learning_rate: float = 7e-5
    policy_loss: str = "importance_sampling"  # "importance_sampling" | "ppo" | "cispo"
    clip_low: float = 0.8
    clip_high: float = 1.2
    grad_clip_norm: float = 1.0
    dpo_beta: float = 0.1
    max_examples_per_forward: int = 64  # chunking for memory; gradients accumulate across chunks


class PolicyBackend(ABC):
    name: str = "backend"
    supports_routing: bool = False  # per-example routing of gradients to retain / forget adapters
    supports_dpo: bool = True

    @abstractmethod
    def sample(
        self,
        prompts: list[Conversation],
        num_samples: int,
        sampling: SamplingConfig,
        view: PolicyView = "train",
    ) -> list[list[Completion]]:
        """Return ``num_samples`` completions for each prompt."""

    @abstractmethod
    def policy_gradient_step(self, examples: list[PolicyGradientExample], optim: OptimConfig) -> dict[str, float]:
        """One optimizer step of advantage-weighted policy gradient."""

    @abstractmethod
    def sft_step(self, examples: list[SFTExample], optim: OptimConfig) -> dict[str, float]:
        """One optimizer step of cross-entropy on the completions (reasoning included)."""

    def dpo_step(self, pairs: list[PreferencePair], optim: OptimConfig) -> dict[str, float]:
        raise NotImplementedError(f"{self.name} does not implement DPO")

    def reference_logprob_gap(self, messages: Conversation, completion: Completion) -> float | None:
        """Mean over sampled tokens of log pi_sample - log pi_reference, an estimate of the
        per-token KL from the frozen pre-RL policy. None if the backend cannot compute it."""
        return None

    @abstractmethod
    def save_checkpoint(self, name: str) -> str: ...

    @abstractmethod
    def load_checkpoint(self, path: str) -> None: ...
