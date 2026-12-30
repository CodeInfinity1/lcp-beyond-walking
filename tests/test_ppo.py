import pytest
import torch
from g1kick.networks import ActorCritic
from g1kick.ppo import PPO, Buffer, PPOConfig

from smoothkick.ppo import METHODS, SmoothPPO

STEPS, ROBOTS, INPUTS, ACTIONS = 16, 32, 7, 4


def fresh_net():
    torch.manual_seed(3)
    net = ActorCritic(INPUTS, ACTIONS)
    with torch.no_grad():
        net.actor[-1].weight.mul_(50)
    return net


def rollout(net):
    """Input 0 stands still for each robot. The others jump around."""
    torch.manual_seed(4)
    buffer = Buffer(STEPS, ROBOTS, INPUTS, ACTIONS)
    buffer.obs[:] = torch.randn(STEPS, ROBOTS, INPUTS)
    buffer.obs[:, :, 0] = torch.randn(ROBOTS)
    with torch.no_grad():
        dist = net.distribution(buffer.obs)
        buffer.actions[:] = dist.sample()
        buffer.log_probs[:] = dist.log_prob(buffer.actions).sum(-1)
    buffer.rewards[:] = torch.randn(STEPS, ROBOTS)
    buffer.dones[:] = (torch.rand(STEPS, ROBOTS) < 0.05).float()
    return buffer


def sensitivity(net, buffer):
    x = net.norm(buffer.obs.flatten(0, 1))[:200]
    jacobian = torch.func.vmap(torch.func.jacrev(net.actor))(x)
    return jacobian.square().sum(1).mean(0).detach()  # per input


def test_without_a_penalty_it_is_the_original_ppo():
    nets = []
    for make in (lambda n: PPO(n, PPOConfig()), lambda n: SmoothPPO(n, PPOConfig(), "none", 0.0)):
        net = fresh_net()
        buffer = rollout(net)
        ppo = make(net)
        torch.manual_seed(5)
        for _ in range(3):
            ppo.update(buffer)
        nets.append(net)
    for a, b in zip(nets[0].parameters(), nets[1].parameters(), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("method, weight", [
    ("lcp", 0.05), ("scaled", 0.05), ("temporal", 0.05),
    ("local", 0.15),  # a random part of a step has a third of the mean square of the whole step
])
def test_every_penalty_makes_the_policy_less_sensitive_to_moving_inputs(method, weight):
    result = {}
    for name in ("none", method):
        net = fresh_net()
        buffer = rollout(net)
        ppo = SmoothPPO(net, PPOConfig(), name, weight)
        torch.manual_seed(5)
        for _ in range(5):
            ppo.update(buffer)
        result[name] = sensitivity(net, buffer)[1:].sum()
    assert result[method] < 0.9 * result["none"]


def test_only_the_papers_penalty_punishes_an_input_that_stands_still():
    still, moving = {}, {}
    for name in ("lcp", "scaled"):
        net = fresh_net()
        buffer = rollout(net)
        ppo = SmoothPPO(net, PPOConfig(), name, 0.2)
        torch.manual_seed(5)
        for _ in range(20):
            ppo.update(buffer)
        after = sensitivity(net, buffer)
        still[name], moving[name] = after[0].item(), after[1:].sum().item()
    assert moving["scaled"] == pytest.approx(moving["lcp"], rel=0.25)  # equally smooth
    assert still["scaled"] > 1.5 * still["lcp"]


def test_inputs_can_be_freed_by_hand():
    still = {}
    for name in ("lcp", "masked"):
        net = fresh_net()
        buffer = rollout(net)
        ppo = SmoothPPO(net, PPOConfig(), name, 0.2, free=[0])
        torch.manual_seed(5)
        for _ in range(20):
            ppo.update(buffer)
        still[name] = sensitivity(net, buffer)[0].item()
    assert still["masked"] > 1.5 * still["lcp"]


def test_freeing_inputs_by_hand_needs_a_list():
    with pytest.raises(ValueError, match="free"):
        SmoothPPO(fresh_net(), PPOConfig(), "masked", 0.1)


def test_unknown_methods_are_refused():
    with pytest.raises(ValueError, match="lcp"):
        SmoothPPO(fresh_net(), PPOConfig(), "magic", 0.1)
    assert set(METHODS) == {"none", "lcp", "scaled", "masked", "local", "temporal"}


def test_the_penalty_is_reported():
    net = fresh_net()
    stats = SmoothPPO(net, PPOConfig(), "lcp", 0.01).update(rollout(net))
    assert stats["penalty"] > 0
