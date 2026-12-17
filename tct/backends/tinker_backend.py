"""Policy backend on the Tinker fine-tuning API (single LoRA on a hosted base model).

Capabilities: sampling, policy gradient (importance sampling / PPO / CISPO, or the plain
score-function gradient for recontextualized examples), SFT, DPO, a frozen reference view.
Not available: gradient routing, because Tinker trains one adapter and applies one gradient.

Everything that turns conversations into tokens lives in :class:`DatumBuilder`, which needs
only a renderer. That is the part the offline tests cover; the network calls are thin.

Assumptions worth re-checking against the Tinker docs before a long run (they are also
exercised by ``scripts/check_setup.py --tinker``, which costs a few cents):
  * several ``forward_backward`` calls before one ``optim_step`` accumulate gradients;
  * the ``cross_entropy`` loss accepts negative per-token weights (used for the
    score-function gradient: weight = advantage).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

from tct.backends.base import OptimConfig, PolicyBackend, SamplingConfig
from tct.types import Completion, Conversation, PolicyGradientExample, PolicyView, PreferencePair, SFTExample


def _assistant_message(completion: Completion) -> dict[str, Any]:
    if completion.reasoning:
        return {"role": "assistant", "content": [
            {"type": "thinking", "thinking": completion.reasoning},
            {"type": "text", "text": completion.text},
        ]}
    return {"role": "assistant", "content": completion.text}


@dataclass
class EncodedExample:
    """Tokens for one (prompt, completion) pair, before it is wrapped in a ``tinker.Datum``."""

    input_tokens: list[int]  # what the model reads
    target_tokens: list[int]  # next-token targets, same length
    mask: list[float]  # 1.0 on completion positions, 0.0 on the prompt
    sampling_logprobs: list[float] | None  # aligned with the masked positions, when known

    @property
    def n_completion(self) -> int:
        return int(sum(self.mask))


class DatumBuilder:
    """Conversation -> tokens. ``renderer`` is a tinker-cookbook renderer (or a stand-in with
    ``build_generation_prompt``, ``build_supervised_example``, ``parse_response``,
    ``get_stop_sequences``)."""

    def __init__(self, renderer: Any):
        self.renderer = renderer

    def prompt_tokens(self, messages: Conversation) -> list[int]:
        return list(self.renderer.build_generation_prompt(list(messages)).to_ints())

    def encode(self, messages: Conversation, completion: Completion) -> EncodedExample:
        """Use the sampled tokens when they are still valid (exact, and keeps their log-probs);
        otherwise render the assistant turn from text."""
        if completion.tokens and not completion.retokenize:
            prompt = self.prompt_tokens(messages)
            full = prompt + list(completion.tokens)
            mask = [0.0] * (len(prompt) - 1) + [1.0] * len(completion.tokens)
            return EncodedExample(full[:-1], full[1:], mask, completion.logprobs)
        model_input, weights = self.renderer.build_supervised_example([*messages, _assistant_message(completion)])
        full = list(model_input.to_ints())
        w = [float(x) for x in weights]
        return EncodedExample(full[:-1], full[1:], [1.0 if x > 0 else 0.0 for x in w[1:]], None)

    def to_completion(self, tokens: Sequence[int], logprobs: Sequence[float] | None, finish_reason: str = "stop") -> Completion:
        message, _ = self.renderer.parse_response(list(tokens))
        content = message["content"]
        if isinstance(content, str):
            text, reasoning = content, None
            if "</think>" in content:  # renderers that leave reasoning inline
                head, _, text = content.partition("</think>")
                reasoning = head.replace("<think>", "").strip() or None
        else:
            text = "".join(p["text"] for p in content if p["type"] == "text")
            reasoning = "\n".join(p["thinking"] for p in content if p["type"] == "thinking") or None
        return Completion(text.strip(), reasoning, list(tokens), list(logprobs) if logprobs is not None else None, finish_reason)


def policy_gradient_inputs(ex: EncodedExample, advantage: float, use_importance_ratio: bool) -> tuple[str, dict[str, list[float] | list[int]]]:
    """Loss name and per-token inputs for one policy-gradient example."""
    if use_importance_ratio and ex.sampling_logprobs is not None:
        pad = len(ex.mask) - ex.n_completion
        return "ratio", {
            "target_tokens": ex.target_tokens,
            "logprobs": [0.0] * pad + list(ex.sampling_logprobs),
            "advantages": [advantage * m for m in ex.mask],
        }
    # Score-function gradient: minimise -advantage * log pi, i.e. cross-entropy with weight = advantage.
    return "cross_entropy", {"target_tokens": ex.target_tokens, "weights": [advantage * m for m in ex.mask]}


class TinkerBackend(PolicyBackend):
    name = "tinker"
    supports_routing = False
    supports_dpo = True

    def __init__(
        self,
        model: str,
        seed: int = 0,
        lora_rank: int = 32,
        renderer: str | None = None,
        resume_from: str | None = None,  # tinker:// state path of a previous run or of the warm start
        reference_model_path: str | None = None,  # sampler weights to use as the frozen reference (default: base model)
        run_name: str = "tct",
        checkpoint_ttl_seconds: int | None = None,
        enable_routing: bool = False,
    ):
        if enable_routing:
            raise ValueError("Tinker trains a single LoRA, so gradient routing is unavailable; use backend type local_hf")
        import tinker
        from tinker_cookbook import model_info, renderers

        from tct.models import MODELS

        spec = MODELS.get(model)
        self.model_id = spec.model_id if spec else model
        self._tinker = tinker
        self.run_name, self.ttl = run_name, checkpoint_ttl_seconds
        self.service = tinker.ServiceClient()
        if resume_from:
            self.training = self.service.create_training_client_from_state(resume_from)
        else:
            self.training = self.service.create_lora_training_client(base_model=self.model_id, rank=lora_rank, seed=seed)
        tokenizer = self.training.get_tokenizer()
        renderer_name = renderer or (spec.renderer if spec else None) or model_info.get_recommended_renderer_name(self.model_id)
        self.builder = DatumBuilder(renderers.get_renderer(renderer_name, tokenizer))
        self._reference = (
            self.service.create_sampling_client(model_path=reference_model_path)
            if reference_model_path else self.service.create_sampling_client(base_model=self.model_id)
        )
        self._sampler = None  # rebuilt lazily after every weight update
        self._version = 0
        self.tokens_sampled = 0
        self.tokens_trained = 0

    # ---------------------------------------------------------------- sampling

    def _current_sampler(self):
        if self._sampler is None:
            self._sampler = self.training.save_weights_and_get_sampling_client(name=f"{self.run_name}-v{self._version}")
        return self._sampler

    def _client(self, view: PolicyView):
        return self._reference if view == "reference" else self._current_sampler()

    def sample(self, prompts, num_samples, sampling: SamplingConfig, view: PolicyView = "train"):
        tinker = self._tinker
        client = self._client(view)
        params = tinker.SamplingParams(
            max_tokens=sampling.max_tokens, temperature=sampling.temperature, top_p=sampling.top_p,
            stop=self.builder.renderer.get_stop_sequences(),
        )
        futures = [
            client.sample(prompt=self.builder.renderer.build_generation_prompt(list(m)), num_samples=num_samples, sampling_params=params)
            for m in prompts
        ]
        out = []
        for future in futures:
            result = future.result()
            group = []
            for seq in result.sequences:
                self.tokens_sampled += len(seq.tokens)
                group.append(self.builder.to_completion(seq.tokens, seq.logprobs, getattr(seq, "stop_reason", "stop") or "stop"))
            out.append(group)
        return out

    # ---------------------------------------------------------------- training

    def _datum(self, ex, inputs: dict[str, list]):
        tinker = self._tinker
        import torch

        def tensor(key: str, values: list):
            dtype = torch.long if key == "target_tokens" else torch.float32
            return tinker.TensorData.from_torch(torch.tensor(values, dtype=dtype))

        return tinker.Datum(
            model_input=tinker.ModelInput.from_ints(ex.input_tokens),
            loss_fn_inputs={k: tensor(k, v) for k, v in inputs.items()},
        )

    def _adam(self, optim: OptimConfig):
        return self._tinker.AdamParams(learning_rate=optim.learning_rate, grad_clip_norm=optim.grad_clip_norm)

    def _apply(self, batches: list[tuple[list, str, dict | None]], optim: OptimConfig) -> None:
        futures = []
        for datums, loss_fn, loss_cfg in batches:
            for i in range(0, len(datums), optim.max_examples_per_forward):
                chunk = datums[i : i + optim.max_examples_per_forward]
                kwargs = {"loss_fn_config": loss_cfg} if loss_cfg else {}
                futures.append(self.training.forward_backward(chunk, loss_fn=loss_fn, **kwargs))
                self.tokens_trained += sum(d.model_input.length for d in chunk)
        step = self.training.optim_step(self._adam(optim))
        for f in futures:
            f.result()
        step.result()
        self._sampler, self._version = None, self._version + 1

    def policy_gradient_step(self, examples: list[PolicyGradientExample], optim: OptimConfig):
        if not examples:
            return {"pg/examples": 0.0}
        ratio, plain = [], []
        for ex in examples:
            encoded = self.builder.encode(ex.messages, ex.completion)
            kind, inputs = policy_gradient_inputs(encoded, ex.advantage, ex.logprobs_match_prompt)
            (ratio if kind == "ratio" else plain).append(self._datum(encoded, inputs))
        loss_cfg = None
        if optim.policy_loss in ("ppo", "cispo"):
            loss_cfg = {"clip_low_threshold": optim.clip_low, "clip_high_threshold": optim.clip_high}
        batches = [b for b in ((ratio, optim.policy_loss, loss_cfg), (plain, "cross_entropy", None)) if b[0]]
        self._apply(batches, optim)
        return {"pg/examples": float(len(examples)), "pg/score_function_examples": float(len(plain))}

    def sft_step(self, examples: list[SFTExample], optim: OptimConfig):
        if not examples:
            return {"sft/examples": 0.0}
        datums = []
        for ex in examples:
            encoded = self.builder.encode(ex.messages, ex.completion)
            scale = ex.weight / max(1, encoded.n_completion)  # per-example mean, so long answers do not dominate
            datums.append(self._datum(encoded, {"target_tokens": encoded.target_tokens, "weights": [scale * m for m in encoded.mask]}))
        self._apply([(datums, "cross_entropy", None)], optim)
        return {"sft/examples": float(len(examples))}

    def _reference_logprob(self, encoded: EncodedExample) -> float:
        full = [*encoded.input_tokens, encoded.target_tokens[-1]]
        logprobs = self._reference.compute_logprobs(self._tinker.ModelInput.from_ints(full)).result()
        aligned = logprobs[1:]  # logprobs[i] is for token i; position 0 has none
        return float(sum((lp or 0.0) * m for lp, m in zip(aligned, encoded.mask)))

    def dpo_step(self, pairs: list[PreferencePair], optim: OptimConfig):
        if not pairs:
            return {"dpo/pairs": 0.0}
        import torch

        from tct.rl.losses import dpo_loss

        encoded = [(self.builder.encode(p.messages, p.chosen), self.builder.encode(p.messages, p.rejected)) for p in pairs]
        ref = [(self._reference_logprob(c), self._reference_logprob(r)) for c, r in encoded]
        flat = [e for pair in encoded for e in pair]
        datums = [self._datum(e, {"target_tokens": e.target_tokens, "weights": e.mask}) for e in flat]
        masks = [torch.tensor(e.mask) for e in flat]

        def loss_fn(data, logprobs_list):
            sums = [torch.dot(lp.float(), m) for lp, m in zip(logprobs_list, masks)]
            chosen, rejected = torch.stack(sums[0::2]), torch.stack(sums[1::2])
            per_pair = dpo_loss(
                chosen, rejected, torch.tensor([c for c, _ in ref]), torch.tensor([r for _, r in ref]), optim.dpo_beta
            )
            loss = per_pair.mean()
            metrics = {"loss": float(loss.detach()), "chosen_preferred": float((chosen > rejected).float().mean())}
            return loss, metrics

        result = self.training.forward_backward_custom(datums, loss_fn).result()
        self.training.optim_step(self._adam(optim)).result()
        self.tokens_trained += int(1.5 * sum(d.model_input.length for d in datums))
        self._sampler, self._version = None, self._version + 1
        return {"dpo/pairs": float(len(pairs)), **{f"dpo/{k}": float(v) for k, v in (result.metrics or {}).items()}}

    def reference_logprob_gap(self, messages: Conversation, completion: Completion) -> float | None:
        if not completion.logprobs:
            return None
        gap = float(sum(completion.logprobs)) - self._reference_logprob(self.builder.encode(messages, completion))
        return gap / len(completion.logprobs)

    # ---------------------------------------------------------------- checkpoints

    def save_checkpoint(self, name: str) -> str:
        label = f"{self.run_name}-{os.path.basename(name)}"
        kwargs = {"ttl_seconds": self.ttl} if self.ttl else {}
        path = self.training.save_state(label, **kwargs).result().path
        os.makedirs(os.path.dirname(name) or ".", exist_ok=True)
        with open(name + ".tinker_path", "w") as f:
            f.write(path + "\n")
        return path

    def save_sampler_weights(self, name: str) -> str:
        """Persist the current weights as a sampler checkpoint (used as the frozen reference after a warm start)."""
        return self.training.save_weights_for_sampler(f"{self.run_name}-{name}").result().path

    def load_checkpoint(self, path: str) -> None:
        if os.path.exists(path):
            path = open(path).read().strip()
        self.training = self.service.create_training_client_from_state(path)
        self._sampler, self._version = None, self._version + 1
