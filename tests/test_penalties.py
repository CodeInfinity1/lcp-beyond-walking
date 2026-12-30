"""The penalties are checked against formulas and finite differences, not against themselves."""

import pytest
import torch
from g1kick.networks import ActorCritic
from torch import nn

from smoothkick.penalties import lipschitz_penalty, local_penalty, temporal_penalty


def linear_policy(num_inputs=5, num_actions=3):
    torch.manual_seed(0)
    actor = nn.Linear(num_inputs, num_actions, bias=False).double()
    log_std = torch.tensor([-1.0, -0.5, 0.2], dtype=torch.double)[:num_actions]
    return actor, log_std


def test_a_linear_policy_has_the_penalty_the_formula_gives():
    actor, log_std = linear_policy()
    x, actions = torch.randn(40, 5).double(), torch.randn(40, 3).double()
    # log pi(a|x) = -|| (a - Wx) / std ||^2 / 2 + c, so its gradient is W^T (a - Wx) / std^2.
    w = actor.weight.detach()
    gradient = (actions - x @ w.T) / (2 * log_std).exp() @ w
    expected = gradient.square().sum(1).mean()
    assert torch.isclose(lipschitz_penalty(actor, log_std, x, actions), expected)


def test_the_kicker_has_the_penalty_finite_differences_give():
    torch.manual_seed(1)
    net = ActorCritic(6, 4).double()
    with torch.no_grad():
        net.actor[-1].weight.mul_(50)  # a fresh policy barely reacts to anything
    x, actions = torch.randn(3, 6).double(), torch.randn(3, 4).double()

    def log_prob(inputs):
        return torch.distributions.Normal(net.actor(inputs), net.log_std.exp()) \
            .log_prob(actions).sum(1)

    h, squares = 1e-5, torch.zeros(3).double()
    for i in range(6):
        step = torch.zeros(6).double()
        step[i] = h
        squares += ((log_prob(x + step) - log_prob(x - step)) / (2 * h)).square()
    penalty = lipschitz_penalty(net.actor, net.log_std, x, actions)
    assert torch.isclose(penalty, squares.mean(), rtol=1e-6)


def test_an_input_with_scale_zero_is_free():
    actor, log_std = linear_policy()
    x, actions = torch.randn(40, 5).double(), torch.randn(40, 3).double()
    actions = actions + actor(x).detach()
    scale = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0]).double()
    before = lipschitz_penalty(actor, log_std, x, actions, scale)
    noise = actions - actor(x).detach()
    with torch.no_grad():
        actor.weight[:, 0] *= 100
    after = lipschitz_penalty(actor, log_std, x, noise + actor(x).detach(), scale)
    assert torch.isclose(before, after)


def test_scales_multiply_the_gradient():
    actor, log_std = linear_policy()
    x, actions = torch.randn(40, 5).double(), torch.randn(40, 3).double()
    twice = lipschitz_penalty(actor, log_std, x, actions, torch.full((5,), 2.0).double())
    assert torch.isclose(twice, 4 * lipschitz_penalty(actor, log_std, x, actions))


def test_training_on_the_penalty_makes_the_policy_less_sensitive():
    torch.manual_seed(2)
    net = ActorCritic(6, 4)
    with torch.no_grad():
        net.actor[-1].weight.mul_(50)
    x = torch.randn(256, 6)
    actions = net.actor(x).detach() + net.log_std.exp().detach() * torch.randn(256, 4)
    optimizer = torch.optim.Adam(net.actor.parameters(), lr=1e-3)
    start = lipschitz_penalty(net.actor, net.log_std, x, actions).item()
    for _ in range(20):
        optimizer.zero_grad()
        lipschitz_penalty(net.actor, net.log_std, x, actions).backward()
        optimizer.step()
    assert lipschitz_penalty(net.actor, net.log_std, x, actions).item() < 0.7 * start


def test_the_temporal_penalty_is_the_squared_change_of_the_action():
    actor, log_std = linear_policy()
    now, later = torch.randn(40, 5).double(), torch.randn(40, 5).double()
    change = (later - now) @ actor.weight.detach().T / log_std.exp()
    keep = torch.ones(40).double()
    assert torch.isclose(temporal_penalty(actor, log_std, now, later, keep),
                         change.square().sum(1).mean())


def test_the_temporal_penalty_skips_steps_into_a_new_penalty():
    actor, log_std = linear_policy()
    now, later = torch.zeros(2, 5).double(), torch.zeros(2, 5).double()
    later[1] = 100.0  # the robot was put back at the start
    keep = torch.tensor([1.0, 0.0]).double()
    assert temporal_penalty(actor, log_std, now, later, keep) == 0


def test_the_local_penalty_moves_every_input_on_its_own():
    actor, log_std = linear_policy()
    now = torch.randn(50_000, 5).double()
    step = torch.tensor([0.0, 0.1, 0.5, 1.0, 2.0]).double()
    keep = torch.ones(len(now)).double()
    # With u uniform in -1..1 for every input, E || W (step * u) / std ||^2
    # = sum_i step_i^2 |W_i / std|^2 / 3. If they moved together, there would be cross terms.
    sensitivity = (actor.weight.detach() / log_std.exp()[:, None]).square().sum(0)
    expected = (sensitivity * step.square()).sum().item() / 3
    penalty = local_penalty(actor, log_std, now, now + step, keep).item()
    assert penalty == pytest.approx(expected, rel=0.03)


def test_the_local_penalty_skips_steps_into_a_new_penalty():
    actor, log_std = linear_policy()
    now, later = torch.zeros(2, 5).double(), torch.zeros(2, 5).double()
    later[1] = 100.0  # the robot was put back at the start
    keep = torch.tensor([1.0, 0.0]).double()
    assert local_penalty(actor, log_std, now, later, keep).item() == 0
