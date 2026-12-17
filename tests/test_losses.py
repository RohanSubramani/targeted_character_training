import pytest

torch = pytest.importorskip("torch")
from tct.rl.losses import dpo_loss, policy_gradient_loss, sft_loss

pytestmark = pytest.mark.torch


@pytest.mark.parametrize("kind", ["importance_sampling", "ppo", "cispo"])
def test_on_policy_gradient_equals_reinforce(kind):
    logits = torch.zeros(3, 5, requires_grad=True)
    tokens = torch.tensor([1, 2, 3])
    logp = torch.log_softmax(logits, -1).gather(1, tokens[:, None]).squeeze(1)
    policy_gradient_loss(logp, logp.detach(), 2.0, kind).backward()
    surrogate_grad = logits.grad.clone()
    logits.grad = None
    logp = torch.log_softmax(logits, -1).gather(1, tokens[:, None]).squeeze(1)
    (-2.0 * logp.sum()).backward()
    assert torch.allclose(surrogate_grad, logits.grad, atol=1e-6)


def test_ppo_clips_large_ratios_for_positive_advantage():
    new = torch.tensor([0.0], requires_grad=True)
    policy_gradient_loss(new, torch.tensor([-5.0]), 1.0, "ppo").backward()
    assert new.grad.item() == 0.0
    new = torch.tensor([0.0], requires_grad=True)
    policy_gradient_loss(new, torch.tensor([-5.0]), 1.0, "cispo").backward()
    assert new.grad.item() == pytest.approx(-1.2)  # bounded weight, gradient kept


def test_sft_and_dpo():
    lp = torch.tensor([-1.0, -3.0])
    assert sft_loss(lp).item() == pytest.approx(2.0)
    assert sft_loss(lp, torch.tensor([1.0, 0.0])).item() == pytest.approx(1.0)
    assert dpo_loss(torch.tensor(-1.0), torch.tensor(-1.0), -1.0, -1.0).item() == pytest.approx(0.6931, abs=1e-3)
    assert dpo_loss(torch.tensor(-1.0), torch.tensor(-9.0), -5.0, -5.0, beta=1.0) < dpo_loss(torch.tensor(-9.0), torch.tensor(-1.0), -5.0, -5.0, beta=1.0)
