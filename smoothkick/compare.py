"""Evaluate every trained policy and write the results into two tables.

    python -m smoothkick.compare runs --out results

results.csv has one row per policy: how well it shoots and how smoothly it moves.
responses.csv says how strongly each policy reacts to each group of inputs.
Policies that are already in the tables are skipped.
"""

import argparse
import csv
from pathlib import Path

import torch
from g1kick.evaluate import load_policy

from smoothkick import KICK_REPO
from smoothkick.diagnose import responses, visited_inputs
from smoothkick.evaluate import LowPass, aim_test, penalties

RELEASED = KICK_REPO / "models" / "policy.pt"
BLUR = 0.03  # metres of noise on the ball in the second aim test


def label(saved):
    """What made this policy smooth."""
    if "method" not in saved:
        return "released"
    name = saved["method"]["name"]
    return "reward" if name == "none" and saved["task"]["jerk"] else name


def evaluate(net, shots):
    row = aim_test(net, shots)
    net.last = None  # for the low-pass filter
    row["goals"] = penalties(net, shots)["goal"]
    net.last = None
    blurred = aim_test(net, shots, blur=BLUR)
    return row | {"blurred_close": blurred["within_half_metre"],
                  "blurred_action_jitter": blurred["action_jitter"]}


def append(path, rows):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        if new:
            writer.writeheader()
        writer.writerows(rows)


def finished(path):
    if not path.exists():
        return set()
    with open(path) as f:
        return {row["run"] for row in csv.DictReader(f)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", help="folder with one folder per trained policy")
    parser.add_argument("--out", default="results")
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--filters", type=float, nargs="*", default=[0.7, 0.5, 0.3],
                        help="low-pass filters to put behind the released policy")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done = finished(out / "results.csv")

    policies = {"released": (RELEASED, None)}
    policies |= {f"filter_{share}": (RELEASED, share) for share in args.filters}
    policies |= {path.parent.name: (path, None)
                 for path in sorted(Path(args.runs).glob("*/policy.pt"))}
    released = load_policy(RELEASED)
    spread = released.norm.var.sqrt() + 1e-2
    obs = None
    for run, (path, share) in policies.items():
        if run in done:
            continue
        saved, net = torch.load(path, weights_only=True), load_policy(path)
        method = saved.get("method", {})
        row = {"run": run, "method": "filter" if share else label(saved),
               "weight": share or method.get("weight", 0), "jerk": saved["task"]["jerk"],
               "seed": method.get("seed", 0), "noise": round(net.log_std.exp().mean().item(), 4)}
        result = evaluate(LowPass(net, share) if share else net, args.shots)
        row |= {name: round(value, 4) for name, value in result.items()}
        if not share:
            if obs is None:  # the same states for every policy
                obs = visited_inputs(released)[0] * spread + released.norm.mean
            reactions = responses(net, obs, spread)
            append(out / "responses.csv", [{"run": run, "inputs": name, "response": round(r, 5)}
                                           for name, r in reactions.items()])
        append(out / "results.csv", [row])
        print(f"{run}: {row['goals']:.1%} goals, {row['within_half_metre']:.1%} within 0.5 m,"
              f" jitter {row['action_jitter']:.0f}", flush=True)


if __name__ == "__main__":
    main()
