"""Loss functions written on per-token log-probabilities.

Both real backends reduce to "give me differentiable log-probs of the target tokens", so
the objective maths lives here once and is unit-tested without a model. Every function
returns a scalar to *minimise*.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tct.rl.routing import route_coefficients  # noqa: F401  (re-exported)


def policy_gradient_loss(
    new_logprobs: torch.Tensor,
    sampling_logprobs: torch.Tensor,
    advantage: float | torch.Tensor,
    kind: str = "importance_sampling",
    clip_low: float = 0.8,
    clip_high: float = 1.2,
) -> torch.Tensor:
    """Surrogate objective for one sampled sequence (sum over its tokens).

    ``importance_sampling``: -A * exp(new - old); at new == old its gradient is plain REINFORCE.
    ``ppo``:                 the clipped surrogate.
    ``cispo``:               clipped, detached ratio as a weight on the log-prob, so clipping
                             bounds a token's influence without zeroing its gradient.
    """
    ratio = torch.exp(new_logprobs - sampling_logprobs)
    adv = torch.as_tensor(advantage, dtype=new_logprobs.dtype, device=new_logprobs.device)
    if kind == "importance_sampling":
        return -(ratio * adv).sum()
    if kind == "ppo":
        clipped = torch.clamp(ratio, clip_low, clip_high)
        return -torch.minimum(ratio * adv, clipped * adv).sum()
    if kind == "cispo":
        weight = torch.clamp(ratio, clip_low, clip_high).detach()
        return -(weight * adv * new_logprobs).sum()
    raise ValueError(f"unknown policy loss {kind!r}")


def sft_loss(logprobs: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    """Token-mean negative log-likelihood."""
    if weights is None:
        return -logprobs.mean()
    return -(logprobs * weights).sum() / weights.sum().clamp_min(1e-8)


def dpo_loss(
    chosen_logprob: torch.Tensor,
    rejected_logprob: torch.Tensor,
    reference_chosen_logprob: torch.Tensor | float,
    reference_rejected_logprob: torch.Tensor | float,
    beta: float = 0.1,
) -> torch.Tensor:
    """Direct preference optimisation on summed sequence log-probs."""
    chosen_ratio = chosen_logprob - reference_chosen_logprob
    rejected_ratio = rejected_logprob - reference_rejected_logprob
    return -F.logsigmoid(beta * (chosen_ratio - rejected_ratio))
