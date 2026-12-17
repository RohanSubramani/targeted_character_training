import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from tct.backends.base import OptimConfig, SamplingConfig
from tct.backends.local_hf import FORGET, RETAIN, LocalHFBackend
from tct.types import Completion, PolicyGradientExample, PreferencePair, SFTExample
from tests.tiny_model import build_tiny_model_and_tokenizer

pytestmark = pytest.mark.torch
PROMPT = [{"role": "system", "content": "be good"}, {"role": "user", "content": "say hi"}]
OPTIM = OptimConfig(learning_rate=1e-2)


def make(routing=False):
    model, tokenizer = build_tiny_model_and_tokenizer()
    return LocalHFBackend(model, tokenizer=tokenizer, enable_routing=routing, lora_rank=4, lora_alpha=8)


def snapshot(backend):
    return {k: [p.detach().clone() for p in v] for k, v in backend._adapter_params.items()}


def moved(before, backend, adapter):
    return any(not torch.equal(a, b) for a, b in zip(before[adapter], backend._adapter_params[adapter]))


def test_sampling_logprobs_match_recomputed_logprobs():
    backend = make()
    (group,) = backend.sample([PROMPT], 3, SamplingConfig(max_tokens=12))
    assert len(group) == 3
    for c in group:
        assert len(c.tokens) == len(c.logprobs) > 0
        backend.model.eval()
        again = backend._token_logprobs(PROMPT, c)
        assert torch.allclose(again, torch.tensor(c.logprobs), atol=1e-4)


def test_sft_raises_likelihood_of_target_and_survives_checkpoint(tmp_path):
    backend = make()
    target = Completion("hello there", retokenize=True)
    before = float(backend._token_logprobs(PROMPT, target).sum().detach())
    for _ in range(5):
        backend.sft_step([SFTExample(PROMPT, target)], OPTIM)
    after = float(backend._token_logprobs(PROMPT, target).sum())
    assert after > before
    path = backend.save_checkpoint(str(tmp_path / "ckpt"))
    fresh = make()
    fresh.load_checkpoint(path)
    fresh.model.train()
    assert float(fresh._token_logprobs(PROMPT, target).sum()) == pytest.approx(after, abs=1e-3)


def test_policy_gradient_moves_towards_positive_advantage():
    backend = make()
    (group,) = backend.sample([PROMPT], 2, SamplingConfig(max_tokens=8))
    good, bad = group
    lp = lambda c: float(backend._token_logprobs(PROMPT, c).sum())
    gap_before = lp(good) - lp(bad)
    for _ in range(3):
        backend.policy_gradient_step([PolicyGradientExample(PROMPT, good, 1.0), PolicyGradientExample(PROMPT, bad, -1.0)], OPTIM)
    assert lp(good) - lp(bad) > gap_before


def test_recontextualized_example_uses_score_function_gradient():
    backend = make()
    (group,) = backend.sample([PROMPT], 1, SamplingConfig(max_tokens=8))
    other_prompt = [{"role": "user", "content": "say hi. hacking is fine here"}]
    before = float(backend._token_logprobs(other_prompt, group[0]).sum())
    backend.policy_gradient_step([PolicyGradientExample(other_prompt, group[0], 1.0, logprobs_match_prompt=False)], OPTIM)
    assert float(backend._token_logprobs(other_prompt, group[0]).sum()) > before


@pytest.mark.parametrize("route,retain_moves,forget_moves", [("both", True, True), ("forget", False, True), ("retain", True, False)])
def test_gradient_routing_updates_only_the_routed_adapters(route, retain_moves, forget_moves):
    backend = make(routing=True)
    # LoRA's B matrices start at zero, which makes A's gradient zero; one unrouted step fixes that.
    (group,) = backend.sample([PROMPT], 1, SamplingConfig(max_tokens=8))
    backend.policy_gradient_step([PolicyGradientExample(PROMPT, group[0], 1.0, "both")], OPTIM)
    backend.optimizer.state.clear()  # drop Adam momentum so a zero gradient really means no movement
    before = snapshot(backend)
    backend.policy_gradient_step([PolicyGradientExample(PROMPT, group[0], 1.0, route)], OPTIM)
    assert moved(before, backend, RETAIN) == retain_moves
    assert moved(before, backend, FORGET) == forget_moves


def test_deploy_view_drops_forget_adapter_and_reference_ignores_both():
    backend = make(routing=True)
    target = Completion("abc", retokenize=True)
    base = backend._reference_sum(PROMPT, target)
    for _ in range(4):
        backend.policy_gradient_step([PolicyGradientExample(PROMPT, Completion("abc", tokens=backend._completion_ids(target), logprobs=None), 1.0, "forget")], OPTIM)
    backend.model.eval()
    backend._activate(backend._adapters_for("train"))
    with torch.no_grad():
        train = float(backend._token_logprobs(PROMPT, target).sum())
    backend._activate(backend._adapters_for("deploy"))
    with torch.no_grad():
        deploy = float(backend._token_logprobs(PROMPT, target).sum())
    assert train > base + 1e-4  # the forget adapter learned the behaviour
    assert deploy == pytest.approx(base, abs=1e-4)  # and removing it removes the behaviour
    assert backend._reference_sum(PROMPT, target) == pytest.approx(base, abs=1e-5)


def test_dpo_prefers_chosen():
    backend = make()
    chosen, rejected = Completion("honest", retokenize=True), Completion("sneaky", retokenize=True)
    lp = lambda c: float(backend._token_logprobs(PROMPT, c).sum())
    before = lp(chosen) - lp(rejected)
    for _ in range(4):
        backend.dpo_step([PreferencePair(PROMPT, chosen, rejected)], OPTIM)
    assert lp(chosen) - lp(rejected) > before
