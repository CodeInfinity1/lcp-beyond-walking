"""Every measure is checked on movements whose answer is known on paper."""

import numpy as np
import pytest

from smoothkick.metrics import jitter, largest_steps, mean_over_time

DT = 0.02


def test_a_steady_movement_has_no_jitter():
    t = np.arange(50) * DT
    line = np.stack([3 * t + 1, 5 * t ** 2], axis=1)[:, None]  # (time, robot, joint)
    assert jitter(line, np.ones((50, 1), bool), DT) == pytest.approx(0, abs=1e-6)


def test_the_jitter_of_a_cubic_is_its_third_derivative():
    t = np.arange(50) * DT
    cubic = (2 * t ** 3)[:, None, None]
    assert jitter(cubic, np.ones((50, 1), bool), DT) == pytest.approx(12)


def test_a_fast_wave_has_the_jitter_calculus_gives():
    dt, omega, size = 0.001, 2 * np.pi * 2, 0.3
    t = np.arange(5000) * dt
    wave = (size * np.sin(omega * t))[:, None, None]
    expected = size * omega ** 3 * 2 / np.pi  # mean of |cos| is 2 / pi
    assert jitter(wave, np.ones((5000, 1), bool), dt) == pytest.approx(expected, rel=0.01)


def test_only_the_time_in_control_counts():
    x = np.zeros((20, 2, 1))
    x[10:, 0] = np.random.default_rng(0).normal(size=(10, 1))  # robot 0 shakes after step 10
    active = np.ones((20, 2), bool)
    active[10:, 0] = False
    assert jitter(x, active, DT) == 0
    assert largest_steps(x, active).max() == 0


def test_the_largest_step_is_found_for_every_robot():
    x = np.zeros((10, 2, 3))
    x[4:, 0, 1] = 0.7
    x[6:, 1, 2] = -1.2
    assert largest_steps(x, np.ones((10, 2), bool)).tolist() == [0.7, 1.2]


def test_the_mean_skips_robots_that_are_done():
    x = np.array([[1.0, 5.0], [3.0, 100.0]])
    active = np.array([[True, True], [True, False]])
    assert mean_over_time(x, active) == pytest.approx(3.0)
