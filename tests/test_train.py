import csv

import pytest
import torch
from g1kick.evaluate import load_policy

import smoothkick
from smoothkick import train
from smoothkick.train import WHERE_TO_SHOOT, main

RELEASED = str(smoothkick.KICK_REPO / "models/policy.pt")


def run(tmp_path, *extra):
    main(["--init", RELEASED, "--iterations", "2", "--robots", "16",
          "--out", str(tmp_path), *extra])
    with open(tmp_path / "log.csv") as f:
        return list(csv.DictReader(f))


def test_the_saved_policy_loads_in_the_kickers_own_evaluation(tmp_path):
    log = run(tmp_path, "--method", "scaled", "--weight", "0.002")
    net = load_policy(tmp_path / "policy.pt")
    assert net.act(torch.zeros(1, 73)).shape == (1, 15)
    assert len(log) == 2 and float(log[-1]["penalty"]) > 0


def test_the_policy_file_says_how_it_was_trained(tmp_path):
    run(tmp_path, "--method", "lcp", "--weight", "0.005", "--seed", "7")
    saved = torch.load(tmp_path / "policy.pt", weights_only=True)
    assert saved["method"] == {"name": "lcp", "weight": 0.005, "seed": 7}


def test_training_starts_from_the_policy_it_is_given(tmp_path):
    run(tmp_path, "--method", "none", "--weight", "0")
    before = torch.load(RELEASED, weights_only=True)["net"]["actor.0.weight"]
    after = torch.load(tmp_path / "policy.pt", weights_only=True)["net"]["actor.0.weight"]
    assert 0 < (after - before).abs().max() < 0.1


def test_the_action_change_reward_can_be_set(tmp_path):
    run(tmp_path, "--method", "none", "--weight", "0", "--set", "jerk=-0.05")
    saved = torch.load(tmp_path / "policy.pt", weights_only=True)
    assert saved["task"]["jerk"] == -0.05


def test_the_inputs_freed_by_hand_are_the_ball_position_and_the_aim():
    assert WHERE_TO_SHOOT == [0, 1, 2, 6, 7]  # see PenaltyEnv.observe


def test_a_run_that_was_stopped_leaves_a_checkpoint_but_no_policy(tmp_path, monkeypatch):
    collect, calls = train.collect, []

    def stopped_in_the_second_iteration(*args):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return collect(*args)

    monkeypatch.setattr(train, "collect", stopped_in_the_second_iteration)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, "--method", "none", "--weight", "0")
    assert (tmp_path / "checkpoint.pt").exists() and not (tmp_path / "policy.pt").exists()
    monkeypatch.setattr(train, "collect", collect)
    run(tmp_path, "--method", "none", "--weight", "0")
    assert (tmp_path / "policy.pt").exists() and not (tmp_path / "checkpoint.pt").exists()
