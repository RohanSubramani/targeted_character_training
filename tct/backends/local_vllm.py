"""LocalHFBackend with fast sampling: vLLM generates, transformers + peft take the gradient steps.

Both live on one GPU. vLLM holds its own copy of the base weights and receives the current
LoRA adapter as a directory written after each gradient step (one ``LoRARequest`` per version,
so vLLM never serves a stale adapter). The reference view samples from the base model with no
adapter at all.

Limits, stated plainly:
* Gradient routing (GRAFT) trains two adapters, and vLLM serves one at a time. For the
  ``train`` view of a routing run this class falls back to the slow transformers sampler.
* Log-probs come from vLLM's kernels and the gradient from transformers'. They differ slightly
  (bf16 numerics), which an importance-sampling or PPO loss sees as a small off-policy gap.
"""

from __future__ import annotations

import os
import tempfile

from tct.backends.base import OptimConfig, SamplingConfig
from tct.backends.local_hf import RETAIN, LocalHFBackend
from tct.types import Completion, PolicyView


class LocalVLLMBackend(LocalHFBackend):
    name = "local_vllm"

    def __init__(self, model, seed: int = 0, gpu_memory_utilization: float = 0.35, max_model_len: int = 4096, **kwargs):
        super().__init__(model, seed=seed, **kwargs)
        from vllm import LLM

        self._model_id = self.model.base_model.model.config._name_or_path
        self._lora_rank = int(kwargs.get("lora_rank", 32))
        self.llm = LLM(
            model=self._model_id, enable_lora=True, max_lora_rank=max(self._lora_rank, 8), max_loras=1,
            gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len, seed=seed,
            dtype=kwargs.get("dtype", "bfloat16"), enable_prefix_caching=True,
        )
        self._adapter_root = tempfile.mkdtemp(prefix="tct_lora_")
        self._version = 0
        self._exported_version = -1

    # Every optimiser step bumps the version; the adapter is re-exported lazily before sampling.
    def _step(self, routed_losses, optim: OptimConfig, normaliser: int) -> float:
        loss = super()._step(routed_losses, optim, normaliser)
        self._version += 1
        return loss

    def load_checkpoint(self, path: str) -> None:
        super().load_checkpoint(path)
        # The parent __init__ loads resume_from before this class sets _version; __init__ then starts at 0,
        # which is still a fresh adapter version because nothing has been exported yet.
        if hasattr(self, "_version"):
            self._version += 1

    def _lora_request(self):
        from vllm.lora.request import LoRARequest

        path = os.path.join(self._adapter_root, f"v{self._version}")
        if self._exported_version != self._version:
            self.model.save_pretrained(path, selected_adapters=[RETAIN])
            self._exported_version = self._version
        # peft writes a non-default adapter into a subfolder named after it.
        folder = os.path.join(path, RETAIN) if os.path.isdir(os.path.join(path, RETAIN)) else path
        return LoRARequest(f"policy_v{self._version}", self._version + 1, folder)

    def sample(self, prompts, num_samples, sampling: SamplingConfig, view: PolicyView = "train"):
        if view == "train" and self.supports_routing:
            return super().sample(prompts, num_samples, sampling, view)
        from vllm import SamplingParams

        params = SamplingParams(
            n=num_samples, temperature=sampling.temperature, top_p=sampling.top_p, max_tokens=sampling.max_tokens,
            logprobs=0, seed=None,
        )
        inputs = [{"prompt_token_ids": self._prompt_ids(messages)} for messages in prompts]
        lora = None if view == "reference" else self._lora_request()
        results = self.llm.generate(inputs, params, lora_request=lora, use_tqdm=False)
        eos = self.tokenizer.eos_token_id
        out = []
        for result in results:
            group = []
            for o in result.outputs:
                tokens = list(o.token_ids)
                logprobs = [float(step[tok].logprob) for tok, step in zip(tokens, o.logprobs or [])] if o.logprobs else None
                text, reasoning = self._split_reasoning(self.tokenizer.decode(tokens, skip_special_tokens=True))
                finished = o.finish_reason == "stop" or (tokens and tokens[-1] == eos)
                group.append(Completion(text, reasoning, tokens, logprobs, "stop" if finished else "length"))
            out.append(group)
        return out
