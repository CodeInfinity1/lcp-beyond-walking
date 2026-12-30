"""How smooth a movement is. All arrays start with (time, robot).

The jitter follows the paper: the size of the third derivative, estimated from
differences between decisions. Its unit here is the input's unit per second cubed.
"""

import numpy as np


def _all_active(active, width):
    """True where the last `width` decisions were all made by the policy."""
    ok = active[width - 1:].copy()
    for i in range(1, width):
        ok &= active[width - 1 - i:len(active) - i]
    return ok


def jitter(x, active, dt):
    third = np.abs(np.diff(x, n=3, axis=0)) / dt ** 3
    return float(third[_all_active(active, 4)].mean())


def largest_steps(x, active):
    """For every robot, the largest change of any joint between two decisions."""
    steps = np.abs(np.diff(x, axis=0)).max(axis=-1)
    return np.where(_all_active(active, 2), steps, 0).max(axis=0)


def mean_over_time(x, active):
    return float(x[active].mean())
