import pytest
import torch
from g1kick.networks import ActorCritic
from torch import nn

from smoothkick.diagnose import INPUT_GROUPS, responses, shares


def test_the_groups_cover_all_73_inputs_once():
    covered = [i for a, b in INPUT_GROUPS.values() for i in range(a, b)]
    assert sorted(covered) == list(range(73))


def test_a_still_input_is_punished_but_moves_nothing():
    actor = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        actor.weight[:] = torch.tensor([[3.0, 1.0]])
    x = torch.randn(100, 2)
    steps = torch.stack([torch.zeros(100), torch.randn(100)], dim=1)  # input 0 stands still
    punished, moved = shares(actor, torch.zeros(1), x, steps)
    assert punished[0].item() == pytest.approx(0.9)  # 3^2 / (3^2 + 1^2)
    assert moved.tolist() == [0.0, 1.0]


def test_responses_agree_with_moving_the_inputs():
    torch.manual_seed(0)
    net = ActorCritic(73, 15).double()
    net.norm.mean[:] = torch.randn(73)
    net.norm.var[:] = torch.rand(73) + 0.5
    obs, unit = torch.randn(20, 73, dtype=torch.double), torch.rand(73, dtype=torch.double) + 0.1
    a, b = INPUT_GROUPS["aim direction"]
    by_hand = 0
    for i in range(a, b):
        moved = obs.clone()
        moved[:, i] += 1e-5 * unit[i]
        change = (net.actor(net.norm(moved)) - net.actor(net.norm(obs))) / 1e-5
        by_hand = by_hand + change.square().sum(1)
    expected = by_hand.mean().sqrt().item()
    assert responses(net, obs, unit)["aim direction"] == pytest.approx(expected, rel=1e-3)
