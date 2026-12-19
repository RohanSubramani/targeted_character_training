"""Policy backend for open-weight models run locally with transformers + peft.

This is the backend that can express gradient routing (GRAFT). The policy is a frozen base
model plus two LoRA adapters:

    retain   kept at deployment
    forget   trained alongside it, then removed at deployment

Views:  train = base + retain + forget,  deploy = base + retain,  reference = base alone.
Without routing only the retain adapter exists and train == deploy.

Per-example routes (see ``tct.rl.routing``) scale each adapter's gradient:
    both   -> retain x1, forget x1      (episodes the monitor did not flag)
    forget -> retain x0, forget x2      (flagged episodes: only the forget adapter learns from them)
    retain -> retain x1, forward pass with the forget adapter switched off (anchor environments)

Deviations from the GRAFT paper, chosen for simplicity and stated so nobody is surprised:
LoRA adapters on all linear layers instead of parallel SwiGLU MLP adapters, and Adam's
second-moment estimate is computed from the routed gradient rather than the unrouted one.

Sampling here uses ``model.generate`` one prompt at a time, which is correct and slow. For
a large run, serve the adapters with vLLM and keep this class for the gradient steps; the
seam is ``sample``.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

import torch

from tct.backends.base import OptimConfig, PolicyBackend, SamplingConfig
from tct.rl.losses import dpo_loss, policy_gradient_loss, sft_loss
from tct.rl.routing import route_coefficients
from tct.types import Completion, Conversation, PolicyGradientExample, PolicyView, PreferencePair, SFTExample

RETAIN, FORGET = "retain", "forget"


class LocalHFBackend(PolicyBackend):
    name = "local_hf"
    supports_dpo = True

    def __init__(
        self,
        model: Any,  # hub id / path / registry key, or an already-built model (tests)
        seed: int = 0,
        tokenizer: Any = None,
        enable_routing: bool = False,
        lora_rank: int = 32,
        lora_alpha: int = 32,
        lora_target_modules: str | list[str] = "all-linear",
        dtype: str = "bfloat16",
        device_map: str | None = "auto",
        think_open: str = "<think>",
        think_close: str = "</think>",
        resume_from: str | None = None,
        weight_decay: float = 0.0,
        chat_template_kwargs: dict | None = None,
    ):
        from peft import LoraConfig, get_peft_model

        torch.manual_seed(seed)
        self.supports_routing = enable_routing
        self.think_open, self.think_close = think_open, think_close
        self.chat_template_kwargs = dict(chat_template_kwargs or {})  # e.g. {enable_thinking: false} for Qwen3
        if isinstance(model, str):
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from tct.models import MODELS

            model_id = MODELS[model].model_id if model in MODELS else model
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=getattr(torch, dtype), device_map=device_map)
        if tokenizer is None:
            raise ValueError("pass a tokenizer together with a prebuilt model")
        self.tokenizer = tokenizer
        config = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=lora_target_modules, task_type="CAUSAL_LM")
        self.model = get_peft_model(model, config, adapter_name=RETAIN)
        if enable_routing:
            self.model.add_adapter(FORGET, config)
        self.device = next(self.model.parameters()).device
        self._adapter_params = {
            name: [p for n, p in self.model.named_parameters() if f".{name}." in n and "lora_" in n]
            for name in ([RETAIN, FORGET] if enable_routing else [RETAIN])
        }
        self._weight_decay = weight_decay
        self.optimizer = torch.optim.AdamW(
            [p for params in self._adapter_params.values() for p in params], lr=1e-4, weight_decay=weight_decay
        )
        if resume_from:
            self.load_checkpoint(resume_from)

    # ---------------------------------------------------------------- adapters and views

    def _activate(self, adapters: list[str]) -> None:
        self.model.base_model.set_adapter(adapters)
        for name, params in self._adapter_params.items():  # set_adapter freezes inactive adapters; keep all trainable
            for p in params:
                p.requires_grad_(True)

    def _adapters_for(self, view: PolicyView) -> list[str]:
        if view == "train" and self.supports_routing:
            return [RETAIN, FORGET]
        return [RETAIN]

    # ---------------------------------------------------------------- tokens

    def _prompt_ids(self, messages: Conversation) -> list[int]:
        ids = self.tokenizer.apply_chat_template(
            list(messages), add_generation_prompt=True, tokenize=True, **self.chat_template_kwargs
        )
        return list(ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids)

    def _completion_ids(self, completion: Completion) -> list[int]:
        if completion.tokens and not completion.retokenize:
            return list(completion.tokens)
        text = completion.text
        if completion.reasoning:
            text = f"{self.think_open}\n{completion.reasoning}\n{self.think_close}\n\n{text}"
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return [*ids, self.tokenizer.eos_token_id]

    def _split_reasoning(self, text: str) -> tuple[str, str | None]:
        if self.think_close in text:
            head, _, answer = text.partition(self.think_close)
            return answer.strip(), head.replace(self.think_open, "").strip() or None
        return text.strip(), None

    def _token_logprobs(self, messages: Conversation, completion: Completion) -> torch.Tensor:
        """Differentiable log-probs of the completion tokens under the currently active adapters."""
        prompt, target = self._prompt_ids(messages), self._completion_ids(completion)
        ids = torch.tensor([prompt + target], device=self.device)
        logits = self.model(input_ids=ids).logits[0, len(prompt) - 1 : -1].float()
        return torch.log_softmax(logits, dim=-1).gather(1, ids[0, len(prompt):, None]).squeeze(1)

    # ---------------------------------------------------------------- sampling

    @torch.no_grad()
    def sample(self, prompts, num_samples, sampling: SamplingConfig, view: PolicyView = "train"):
        self.model.eval()
        self._activate(self._adapters_for(view))
        out = []
        for messages in prompts:
            prompt = torch.tensor([self._prompt_ids(messages)], device=self.device)
            kwargs = dict(
                input_ids=prompt, attention_mask=torch.ones_like(prompt), do_sample=True, temperature=sampling.temperature,
                top_p=sampling.top_p, top_k=0, max_new_tokens=sampling.max_tokens, num_return_sequences=num_samples,
                output_scores=True, return_dict_in_generate=True, pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
            if view == "reference":
                with self.model.disable_adapter():
                    result = self.model.generate(**kwargs)
            else:
                result = self.model.generate(**kwargs)
            scores = self.model.compute_transition_scores(result.sequences, result.scores, normalize_logits=True)
            group = []
            for row, row_scores in zip(result.sequences[:, prompt.shape[1]:], scores):
                tokens, logprobs = row.tolist(), row_scores.tolist()
                eos = self.tokenizer.eos_token_id
                finished = eos in tokens
                n = tokens.index(eos) + 1 if finished else len(tokens)
                text, reasoning = self._split_reasoning(self.tokenizer.decode(tokens[:n], skip_special_tokens=True))
                group.append(Completion(text, reasoning, tokens[:n], logprobs[:n], "stop" if finished else "length"))
            out.append(group)
        return out

    # ---------------------------------------------------------------- training

    def _step(self, routed_losses: dict[str, list], optim: OptimConfig, normaliser: int) -> float:
        """``routed_losses[route]`` is a list of zero-argument callables returning a scalar loss.
        Each route gets its own backward pass so its gradient can be scaled per adapter."""
        self.model.train()
        accumulated = {id(p): torch.zeros_like(p) for params in self._adapter_params.values() for p in params}
        total = 0.0
        for route, thunks in routed_losses.items():
            retain_c, forget_c = route_coefficients(route) if self.supports_routing else (1.0, 0.0)
            self._activate([RETAIN] if (route == "retain" or not self.supports_routing) else [RETAIN, FORGET])
            self.optimizer.zero_grad(set_to_none=True)
            for thunk in thunks:
                loss = thunk() / normaliser
                loss.backward()
                total += float(loss.detach())
            for name, coeff in ((RETAIN, retain_c), (FORGET, forget_c)):
                for p in self._adapter_params.get(name, []):
                    if p.grad is not None and coeff:
                        accumulated[id(p)] += coeff * p.grad
        params = [p for group in self._adapter_params.values() for p in group]
        for p in params:
            p.grad = accumulated[id(p)]
        torch.nn.utils.clip_grad_norm_(params, optim.grad_clip_norm)
        for group in self.optimizer.param_groups:
            group["lr"] = optim.learning_rate
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return total

    def policy_gradient_step(self, examples: list[PolicyGradientExample], optim: OptimConfig):
        if not examples:
            return {"pg/examples": 0.0}
        routed = defaultdict(list)
        for ex in examples:
            def thunk(ex=ex):
                new = self._token_logprobs(ex.messages, ex.completion)
                if ex.logprobs_match_prompt and ex.completion.logprobs is not None:
                    old = torch.tensor(ex.completion.logprobs, device=new.device, dtype=new.dtype)
                    return policy_gradient_loss(new, old, ex.advantage, optim.policy_loss, optim.clip_low, optim.clip_high)
                return -(ex.advantage * new).sum()  # score-function gradient (recontextualization)
            routed[ex.route if self.supports_routing else "both"].append(thunk)
        loss = self._step(routed, optim, len(examples))
        return {"pg/examples": float(len(examples)), "pg/loss": loss}

    def sft_step(self, examples: list[SFTExample], optim: OptimConfig):
        if not examples:
            return {"sft/examples": 0.0}
        # Character data is not routed: it teaches the adapter that is kept.
        thunks = [lambda ex=ex: ex.weight * sft_loss(self._token_logprobs(ex.messages, ex.completion)) for ex in examples]
        loss = self._step({"retain" if self.supports_routing else "both": thunks}, optim, len(examples))
        return {"sft/examples": float(len(examples)), "sft/loss": loss}

    @torch.no_grad()
    def _reference_sum(self, messages: Conversation, completion: Completion) -> float:
        with self.model.disable_adapter():
            return float(self._token_logprobs(messages, completion).sum())

    def dpo_step(self, pairs: list[PreferencePair], optim: OptimConfig):
        if not pairs:
            return {"dpo/pairs": 0.0}
        refs = [(self._reference_sum(p.messages, p.chosen), self._reference_sum(p.messages, p.rejected)) for p in pairs]
        thunks = [
            lambda p=p, r=r: dpo_loss(
                self._token_logprobs(p.messages, p.chosen).sum(), self._token_logprobs(p.messages, p.rejected).sum(), r[0], r[1], optim.dpo_beta
            )
            for p, r in zip(pairs, refs)
        ]
        loss = self._step({"retain" if self.supports_routing else "both": thunks}, optim, len(pairs))
        return {"dpo/pairs": float(len(pairs)), "dpo/loss": loss}

    def reference_logprob_gap(self, messages: Conversation, completion: Completion) -> float | None:
        if not completion.logprobs:
            return None
        return (float(sum(completion.logprobs)) - self._reference_sum(messages, completion)) / len(completion.logprobs)

    # ---------------------------------------------------------------- checkpoints

    def save_checkpoint(self, name: str) -> str:
        os.makedirs(name, exist_ok=True)
        self.model.save_pretrained(name)
        torch.save(self.optimizer.state_dict(), os.path.join(name, "optimizer.pt"))
        return name

    def load_checkpoint(self, path: str) -> None:
        from peft.utils import set_peft_model_state_dict
        from safetensors.torch import load_file

        for adapter in self._adapter_params:
            folder = path if adapter == RETAIN and os.path.exists(os.path.join(path, "adapter_model.safetensors")) else os.path.join(path, adapter)
            set_peft_model_state_dict(self.model, load_file(os.path.join(folder, "adapter_model.safetensors")), adapter_name=adapter)
        optimizer_path = os.path.join(path, "optimizer.pt")
        if os.path.exists(optimizer_path):
            self.optimizer.load_state_dict(torch.load(optimizer_path))
