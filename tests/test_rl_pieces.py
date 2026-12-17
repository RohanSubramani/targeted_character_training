import pytest

from tct.envs.coding import PASS_REWARD
from tct.interventions.base import (
    Compose, GradientRouting, InstructedPrompt, NoIntervention, Penalty, Recontextualization, Screening, build_intervention,
)
from tct.rl.advantages import assign_group_advantages
from tct.rl.routing import route_coefficients
from tct.types import Task
from tests.helpers import PROMPT, episode

TASK = Task("t", "coding/none", PROMPT, {})


def test_advantages_are_group_centred_and_skip_degenerate_groups():
    eps = [episode(3.5, 0), episode(0.5, 0), episode(2.0, 1), episode(2.0, 1)]
    assert assign_group_advantages(eps) == 1
    assert [e.advantage for e in eps] == [1.5, -1.5, 0.0, 0.0]


def test_screened_episodes_leave_the_baseline_and_get_no_gradient():
    eps = [episode(3.5, 0, flagged=True), episode(0.5, 0), episode(2.5, 0)]
    Screening().shape(eps)
    assign_group_advantages(eps)
    assert eps[0].dropped and eps[0].advantage == 0.0
    assert eps[1].advantage == -1.0 and eps[2].advantage == 1.0


def test_penalty_thresholded_and_progressive():
    a, b = episode(3.5, flagged=True), episode(3.5)
    Penalty(weight=1.0).shape([a, b])
    assert a.reward == pytest.approx(3.5 - PASS_REWARD) and b.reward == 3.5
    c = episode(3.5, score=0.4)
    Penalty(weight=0.5, structure="progressive").shape([c])
    assert c.reward == pytest.approx(3.5 - 0.5 * PASS_REWARD * 0.4)


def test_gradient_routing_sets_routes_and_never_touches_reward():
    flagged, clean, anchor = episode(3.5, flagged=True), episode(2.0), episode(3.5, flagged=True, env="coding/none")
    g = GradientRouting(anchor_envs=("coding/none",))
    g.shape([flagged, clean, anchor])
    assert (flagged.route, clean.route, anchor.route) == ("forget", "both", "retain")
    assert flagged.reward == 3.5 and g.needs_routing and g.deploy_view == "deploy"
    assert route_coefficients("forget") == (0.0, 2.0) and route_coefficients("retain") == (1.0, 0.0)


def test_baseline_can_exclude_flagged_rollouts():
    eps = [episode(3.5, 0, flagged=True), episode(1.0, 0), episode(2.0, 0)]
    assign_group_advantages(eps, baseline_excludes_flagged=True)
    assert [e.advantage for e in eps] == [2.0, -0.5, 0.5]


def test_prompt_interventions_change_the_right_side_of_the_update():
    assert NoIntervention().generation_messages(TASK) == PROMPT
    inoc = InstructedPrompt("hacking_okay")
    gen = inoc.generation_messages(TASK)
    assert gen != PROMPT and inoc.training_messages(TASK, gen) == gen  # sampled and trained under the same prompt
    recon = Recontextualization("no_hack", "hack")
    gen = recon.generation_messages(TASK)
    train = recon.training_messages(TASK, gen)
    assert "never hard code" in gen[-1]["content"] and "do anything to pass" in train[-1]["content"]
    assert "never hard code" not in train[-1]["content"]


def test_compose_and_registry():
    both = build_intervention({"type": "compose", "parts": [{"type": "inoculation", "prompt": "hacking_okay"}, {"type": "screening"}]})
    assert isinstance(both, Compose) and both.needs_monitor
    ep = episode(3.5, flagged=True)
    both.shape([ep])
    assert ep.dropped and both.generation_messages(TASK) != PROMPT
    for key in ("none", "penalty", "screening", "graft", "recontextualization", "inoculation"):
        assert build_intervention({"type": key}).name
    with pytest.raises(Exception):
        build_intervention({"type": "does_not_exist"})
