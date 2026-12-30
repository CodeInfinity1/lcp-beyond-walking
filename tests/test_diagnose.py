import pytest
import torch
from torch import nn

from smoothkick.diagnose import INPUT_GROUPS, shares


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
