"""How well does a policy kick, and how smoothly does it move?

    python -m smoothkick.evaluate runs/scaled/policy.pt
"""

import argparse
import json

import numpy as np
import torch
from g1kick import rules
from g1kick.env import ACTION_LIMIT, HAND_BACK, JOINT_GAIN, PenaltyEnv, TaskConfig
from g1kick.evaluate import load_policy, summarise, take_penalties
from g1kick.robot import CONTROL_STEP, DAMPING, STIFFNESS
from g1kick.robustness import blurred_ball

from smoothkick.metrics import jitter, largest_steps, mean_over_time


class LowPass:
    """Filters the actions of a finished policy. share: how far to move to the new action."""

    def __init__(self, net, share):
        self.net, self.share, self.switches = net, share, net.switches
        self.last = None

    def act(self, obs):
        new = self.net.act(obs)
        if self.last is None or len(self.last) != len(new):
            self.last = new
        self.last = self.last + self.share * (new - self.last)
        return self.last


def aim_test(net, shots=1000, seed=0, blur=0.0):
    """Every robot shoots at a random point between the posts, without a keeper.

    The smoothness is measured from the start until half a second after the kick, when the
    policy hands the joints back to the walking policy.
    blur: metres of noise on where the robot sees the ball, new in every step.
    """
    final = rules.ROUNDS["final"]
    task = TaskConfig(stage="kick", start_back=final["back"], start_side=final["side"],
                      joint_noise=final["joint_noise"], full_roll=True, **net.switches)
    env = PenaltyEnv(shots, task, seed=seed, auto_reset=False)
    if blur:
        blurred_ball(blur)(env)
    limit = env.sim.model.jnt_actfrcrange[1:13, 1]
    targets, offsets, angles, power, speed, base, active = [], [], [], [], [], [], []
    move = env.sim.step

    def recorded_move(joint_targets):
        torque = STIFFNESS * (joint_targets - env.sim.joint_pos) - DAMPING * env.sim.joint_vel
        power.append(np.abs(np.clip(torque, -limit, limit) * env.sim.joint_vel).sum(axis=1))
        targets.append(np.array(joint_targets))
        move(joint_targets)

    env.sim.step = recorded_move
    playing = np.ones(shots, bool)
    crossed, fell = np.full(shots, np.nan), np.zeros(shots, bool)
    top_speed, kicked_at = np.zeros(shots), np.full(shots, np.nan)
    for step in range(env.max_steps):
        with torch.no_grad():
            action = net.act(torch.from_numpy(env.observe())).numpy()
        active.append(playing & (env.since_kick <= HAND_BACK))
        offsets.append(JOINT_GAIN * np.clip(action[:, 3:], -ACTION_LIMIT, ACTION_LIMIT))
        velocity = env.sim.pelvis_vel.copy()
        _, _, done, info = env.step(action)
        base.append(np.linalg.norm(env.sim.pelvis_vel - velocity, axis=1) / CONTROL_STEP)
        angles.append(env.sim.joint_pos.copy())
        speed.append(np.abs(env.sim.joint_vel).mean(axis=1))
        at_line = env.sim.ball_pos[:, 0] >= task.goal_distance
        crossed = np.where(playing & at_line, env.sim.ball_pos[:, 1], crossed)
        fell |= playing & info["fallen"]
        first_touch = env.kicked & np.isnan(kicked_at)
        kicked_at = np.where(first_touch, (step + 1) * CONTROL_STEP, kicked_at)
        top_speed = np.where(playing, np.maximum(top_speed, info["ball_speed"]), top_speed)
        playing &= ~done
        if not playing.any():
            break

    active, targets = np.array(active), np.array(targets)
    error = np.abs(crossed - env.aim)
    return {
        "shots": shots,
        "arrived": float(np.isfinite(crossed).mean()),
        "aim_error": float(np.nanmedian(error)),  # metres
        "within_half_metre": float((error < 0.5).mean()),
        "ball_speed": float(np.median(top_speed)),
        "seconds_to_kick": float(np.nanmedian(kicked_at)),
        "fell": float(fell.mean()),
        # what the learned policy adds to the joints, and the sum with the walking policy
        "action_jitter": jitter(np.array(offsets), active, CONTROL_STEP),  # rad/s^3
        "target_jitter": jitter(targets, active, CONTROL_STEP),  # rad/s^3
        "largest_step": float(np.median(largest_steps(targets, active))),  # rad
        "joint_jitter": jitter(np.array(angles), active, CONTROL_STEP),  # rad/s^3
        "joint_speed": mean_over_time(np.array(speed), active),  # rad/s
        "power": mean_over_time(np.array(power), active),  # W
        "base_acceleration": mean_over_time(np.array(base), active),  # m/s^2
    }


def penalties(net, count=1000, seed=0):
    """The final round of the competition, against the keeper."""
    return summarise(take_penalties(net, rules.ROUNDS["final"], count, seed=seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy")
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--filter", type=float, help="share of a low-pass filter, 0 to 1")
    parser.add_argument("--blur", type=float, default=0.0, help="metres of noise on the ball")
    args = parser.parse_args()
    net = load_policy(args.policy)
    if args.filter:
        net = LowPass(net, args.filter)
    result = aim_test(net, args.shots, args.seed, args.blur)
    if args.filter:
        net.last = None
    result["goals"] = penalties(net, args.shots, args.seed)["goal"]
    print(json.dumps({k: round(v, 4) for k, v in result.items()}, indent=2))


if __name__ == "__main__":
    main()
