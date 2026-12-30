"""Which inputs does the paper's penalty punish, and which ones make the action jump?

    python -m smoothkick.diagnose third_party/g1-penalty-kick/models/policy.pt
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from g1kick.env import HAND_BACK, PenaltyEnv, TaskConfig
from g1kick.evaluate import load_policy

INPUT_GROUPS = {  # in the order of PenaltyEnv.observe
    "ball position": (0, 3),
    "ball velocity": (3, 6),
    "aim direction": (6, 8),
    "pelvis velocity": (8, 11),
    "turning rate": (11, 14),
    "gravity": (14, 17),
    "joint angles": (17, 29),
    "joint speeds": (29, 41),
    "walking policy's last action": (41, 53),
    "own last action": (53, 68),
    "gait phase": (68, 70),
    "flags and clock": (70, 73),
}


def shares(actor, log_std, x, steps):
    """Per input: its share of the Lipschitz penalty, and of the change of the action.

    x: normalised inputs. steps: how much each of them changes until the next decision.
    The change of the action is to first order and with one input moving at a time.
    """
    jacobian = torch.func.vmap(torch.func.jacrev(actor))(x).detach() / log_std.exp()[:, None]
    # On average over the actions, the penalty is the squared size of the Jacobian in units
    # of the exploration noise.
    punished = jacobian.square().sum(1).mean(0)
    moved = (jacobian * steps[:, None]).square().sum(1).mean(0)
    return punished / punished.sum(), moved / moved.sum()


def responses(net, obs, unit):
    """How strongly the action reacts to each group of inputs, over the given states.

    obs: inputs before normalisation. unit: the size of the change of each input, in the same
    units, so that policies with different normalisation can be compared.
    """
    def act(one):
        return net.actor(net.norm(one[None]))[0]

    jacobian = torch.func.vmap(torch.func.jacrev(act))(obs).detach() * unit
    squares = jacobian.square().sum(1).mean(0)
    return {name: squares[a:b].sum().sqrt().item() for name, (a, b) in INPUT_GROUPS.items()}


def visited_inputs(net, robots=512, count=6000, seed=1):
    """Inputs from whole penalties, and their change until the next decision.

    Both are normalised the way the policy does it.
    """
    env = PenaltyEnv(robots, TaskConfig(), seed=seed, auto_reset=False)
    playing = np.ones(robots, bool)
    obs, inputs, steps = torch.from_numpy(env.observe()), [], []
    while playing.any() and env.steps[0] < env.max_steps:
        with torch.no_grad():
            action = net.act(obs).numpy()
        new, _, done, _ = env.step(action)
        new = torch.from_numpy(new)
        playing &= ~done
        keep = torch.from_numpy(playing & (env.since_kick <= HAND_BACK))
        now, later = net.norm(obs), net.norm(new)
        inputs.append(now[keep])
        steps.append((later - now)[keep])
        obs = new
    inputs, steps = torch.cat(inputs), torch.cat(steps)
    pick = torch.randperm(len(inputs), generator=torch.Generator().manual_seed(seed))[:count]
    return inputs[pick], steps[pick]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy")
    parser.add_argument("--out", default="results/inputs.csv")
    args = parser.parse_args()
    net = load_policy(args.policy)
    punished, moved = shares(net.actor, net.log_std.detach(), *visited_inputs(net))
    rows = [{"inputs": name, "share_of_penalty": round(punished[a:b].sum().item(), 4),
             "share_of_action_change": round(moved[a:b].sum().item(), 4)}
            for name, (a, b) in INPUT_GROUPS.items()]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['inputs']:30s} {row['share_of_penalty']:7.1%} of the penalty"
              f" {row['share_of_action_change']:7.1%} of the change")


if __name__ == "__main__":
    main()
