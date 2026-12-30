"""How much each input changes from one decision to the next."""

import torch


class StepScale:
    """A running estimate of the root mean square step of every input.

    An action jumps when an input the policy reacts to moves, so sensitivity to an input
    that stands still causes no jumps. Scaling the Lipschitz penalty by these steps makes
    such inputs free and puts the whole penalty on the ones that move.
    """

    def __init__(self, num_inputs, memory=0.9):
        self.mean_square = torch.zeros(num_inputs)
        self.memory = memory
        self.updates = 0

    def update(self, x, done):
        """x: (steps, robots, inputs). done: 1 where a penalty ended with that step."""
        keep = 1 - done[:-1]
        steps = (x[1:] - x[:-1]).square() * keep[..., None]
        new = steps.sum((0, 1)) / keep.sum().clamp(min=1)
        memory = self.memory if self.updates else 0.0
        self.mean_square = memory * self.mean_square + (1 - memory) * new
        self.updates += 1

    def value(self):
        """One factor per input. Their mean square is 1, as if all inputs moved alike."""
        if not self.updates:
            return torch.ones_like(self.mean_square)
        return (self.mean_square / self.mean_square.mean().clamp(min=1e-12)).sqrt()
