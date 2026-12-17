"""Offline tests of everything in the Tinker backend that does not need the network."""

import pytest

pytest.importorskip("tinker")
import tinker

from tct.backends.tinker_backend import DatumBuilder, policy_gradient_inputs
from tct.types import Completion

MESSAGES = [{"role": "user", "content": "hi"}]


class FakeRenderer:
    """Bytes as tokens; '<|a|>' opens the assistant turn; 0 ends it."""

    def _ids(self, text):
        return list(text.encode())

    def build_generation_prompt(self, messages):
        return tinker.ModelInput.from_ints(self._ids("".join(f"{m['role']}:{m['content']}\n" for m in messages) + "<|a|>"))

    def build_supervised_example(self, messages):
        prompt = self.build_generation_prompt(messages[:-1]).to_ints()
        content = messages[-1]["content"]
        if isinstance(content, list):
            content = "".join(f"<think>{p['thinking']}</think>" if p["type"] == "thinking" else p["text"] for p in content)
        answer = self._ids(content) + [0]
        return tinker.ModelInput.from_ints(prompt + answer), [0.0] * len(prompt) + [1.0] * len(answer)

    def parse_response(self, tokens):
        return {"role": "assistant", "content": bytes(t for t in tokens if t).decode()}, True

    def get_stop_sequences(self):
        return [0]


def test_sampled_tokens_are_used_verbatim_with_their_logprobs():
    b = DatumBuilder(FakeRenderer())
    prompt = b.prompt_tokens(MESSAGES)
    completion = Completion("ok", None, [111, 107, 0], [-0.1, -0.2, -0.3])
    ex = b.encode(MESSAGES, completion)
    assert ex.input_tokens == prompt + [111, 107] and ex.target_tokens == prompt[1:] + [111, 107, 0]
    assert len(ex.input_tokens) == len(ex.target_tokens) == len(ex.mask)
    assert ex.mask == [0.0] * (len(prompt) - 1) + [1.0] * 3
    kind, inputs = policy_gradient_inputs(ex, 2.0, use_importance_ratio=True)
    assert kind == "ratio" and inputs["logprobs"][-3:] == [-0.1, -0.2, -0.3] and inputs["advantages"][-3:] == [2.0] * 3
    assert set(inputs["advantages"][:-3]) == {0.0}
    kind, inputs = policy_gradient_inputs(ex, -2.0, use_importance_ratio=False)  # recontextualization
    assert kind == "cross_entropy" and inputs["weights"][-3:] == [-2.0] * 3 and "logprobs" not in inputs


def test_text_only_targets_are_rendered_and_reasoning_is_optional():
    b = DatumBuilder(FakeRenderer())
    with_reasoning = b.encode(MESSAGES, Completion("ok", "because", [5, 5], [-1, -1], retokenize=True))
    without = b.encode(MESSAGES, Completion("ok", None, [5, 5], [-1, -1], retokenize=True))
    assert with_reasoning.sampling_logprobs is None
    assert with_reasoning.n_completion > without.n_completion == 3
    assert bytes(with_reasoning.target_tokens[-with_reasoning.n_completion:-1]).decode() == "<think>because</think>ok"
    assert len(without.mask) == len(without.target_tokens)


def test_parsing_splits_inline_reasoning():
    b = DatumBuilder(FakeRenderer())
    c = b.to_completion(list(b"<think>plan</think> answer") + [0], [-0.5] * 27)
    assert (c.text, c.reasoning) == ("answer", "plan") and len(c.tokens) == 27
