import numpy as np
import pytest
import torch
from g1kick.evaluate import load_policy

import smoothkick
from smoothkick.evaluate import LowPass, aim_test

RELEASED = smoothkick.KICK_REPO / "models/policy.pt"


@pytest.fixture(scope="module")
def net():
    return load_policy(RELEASED)


@pytest.fixture(scope="module")
def result(net):
    return aim_test(net, shots=128, seed=0)


def test_the_released_kicker_is_as_accurate_as_its_notes_say(result):
    assert result["arrived"] > 0.9
    assert result["aim_error"] < 0.15  # "half of the shots cross the line within 5 cm"


def test_smoothness_is_reported_with_the_shots(result):
    for name in ("action_jitter", "target_jitter", "joint_jitter", "joint_speed", "power",
                 "base_acceleration"):
        assert result[name] > 0
    assert 0.5 < result["largest_step"] < 3  # radians


def test_the_time_to_the_kick_fits_the_distance_and_the_speed_of_a_walk(result):
    # 2.25 m back and 1.25 m to the side on average, at about 1 m/s
    assert 2 < result["seconds_to_kick"] < 4.5


def test_the_same_seed_gives_the_same_result(net, result):
    assert aim_test(net, shots=128, seed=0) == result


def test_a_filter_that_passes_everything_changes_nothing(net):
    obs = torch.randn(4, 73)
    assert torch.allclose(LowPass(net, 1.0).act(obs), net.act(obs))


def test_the_filter_moves_a_fixed_share_of_the_way(net):
    first, second = torch.zeros(4, 73), torch.ones(4, 73)
    slow = LowPass(net, 0.25)
    a, b = net.act(first), net.act(second)
    assert torch.allclose(slow.act(first), a)  # starts at the first action, not at zero
    assert torch.allclose(slow.act(second), a + 0.25 * (b - a))


def test_a_filtered_kicker_jumps_less(net, result):
    slow = aim_test(LowPass(net, 0.5), shots=128, seed=0)
    assert slow["action_jitter"] < 0.6 * result["action_jitter"]
    assert slow["target_jitter"] < result["target_jitter"]  # part of it is the walking policy


def test_a_blurred_ball_makes_the_kicker_shake_more(net, result):
    blurred = aim_test(net, shots=128, seed=0, blur=0.05)
    assert blurred["target_jitter"] > result["target_jitter"]
    assert np.isfinite(blurred["aim_error"])
