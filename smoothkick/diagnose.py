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


def agreement(actor, log_std, x, steps):
    """Do the penalties predict how much the action really changes until the next decision?

    On average over all states, and state by state (rank correlation, 1 is perfect).
    """
    def rank(values):
        return values.argsort().argsort().double()

    noise = log_std.exp()
    jacobian = torch.func.vmap(torch.func.jacrev(actor))(x).detach() / noise[:, None]
    with torch.no_grad():
        change = ((actor(x + steps) - actor(x)) / noise).square().sum(1)
    typical_step = steps.square().mean(0).sqrt()
    quantities = {
        "change of the action": change,
        "lcp": jacobian.square().sum((1, 2)),
        "scaled": (jacobian * typical_step).square().sum((1, 2)),
        "size of the input step": steps.square().sum(1),
    }
    return [{"quantity": name, "mean": values.mean().item(),
             "rank_correlation": torch.corrcoef(torch.stack([rank(values), rank(change)]))[0, 1]
             .nan_to_num().item()} for name, values in quantities.items()]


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


def save(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
                          for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    net = load_policy(args.policy)
    log_std, (x, steps) = net.log_std.detach(), visited_inputs(net)
    punished, moved = shares(net.actor, log_std, x, steps)
    inputs = [{"inputs": name, "typical_step": steps[:, a:b].square().mean().sqrt().item(),
               "share_of_penalty": punished[a:b].sum().item(),
               "share_of_action_change": moved[a:b].sum().item()}
              for name, (a, b) in INPUT_GROUPS.items()]
    save(inputs, Path(args.out) / "inputs.csv")
    for row in inputs:
        print(f"{row['inputs']:30s} step {row['typical_step']:.2f} of its spread"
              f" {row['share_of_penalty']:7.1%} of the penalty"
              f" {row['share_of_action_change']:7.1%} of the change")
    rows = agreement(net.actor, log_std, x, steps)
    save(rows, Path(args.out) / "agreement.csv")
    for row in rows:
        print(f"{row['quantity']:30s} mean {row['mean']:7.2f}"
              f"  rank correlation with the change {row['rank_correlation']:5.2f}")


if __name__ == "__main__":
    main()
