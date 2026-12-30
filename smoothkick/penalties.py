"""Penalties that keep a policy from reacting too strongly to its inputs.

All of them take the inputs after normalisation, as in the paper, and measure changes of
the action in units of the exploration noise.
"""

import torch


def lipschitz_penalty(actor, log_std, x, actions, scale=None):
    """The penalty of Lipschitz-constrained policies (Chen et al., 2025, equation 7):
    the mean of || d log pi(a|x) / dx ||^2.

    scale: one factor per input. The gradient is multiplied by it first, so that an input
    with factor 0 may change the action for free. Leave it out for the paper's penalty.
    """
    x = x.detach().requires_grad_(True)
    noise = (actions - actor(x)) / log_std.exp()
    log_prob = -0.5 * noise.square().sum(-1)  # without the terms that do not depend on x
    gradient, = torch.autograd.grad(log_prob.sum(), x, create_graph=True)
    if scale is not None:
        gradient = gradient * scale
    return gradient.square().sum(-1).mean()


def temporal_penalty(actor, log_std, now, later, keep):
    """The mean squared change of the action from one decision to the next, as in CAPS
    (Mysore et al., 2021) and CATS (2026).

    keep: 0 where the robot was put back at the start in between, else 1.
    """
    change = (actor(later) - actor(now)) / log_std.exp()
    return (keep * change.square().sum(-1)).sum() / keep.sum().clamp(min=1)


def local_penalty(actor, log_std, now, later, keep):
    """The idea of L2C2 (Kobayashi, 2022): move every input by a random part of its own next
    step, forwards or backwards, and punish the change of the action.

    Simplified: the original measures the change with the Hellinger distance, weakens the
    penalty for large moves and also smooths the value function.
    """
    part = 2 * torch.rand_like(now) - 1
    return temporal_penalty(actor, log_std, now, now + part * (later - now), keep)
