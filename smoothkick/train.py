"""Train the kicker with a smoothness penalty.

    python -m smoothkick.train --method scaled --weight 0.002 \\
        --init third_party/g1-penalty-kick/models/policy.pt --out runs/scaled

The kicker's own reward for small action changes is switched off, because the paper's
penalty is meant to replace such rewards. Turn it back on with --set jerk=-0.005.
"""

import argparse
import csv
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from g1kick.env import NUM_ACTIONS, NUM_OBS, PenaltyEnv, TaskConfig
from g1kick.networks import ActorCritic
from g1kick.ppo import Buffer, PPOConfig
from g1kick.train import collect

from smoothkick import KICK_REPO
from smoothkick.diagnose import INPUT_GROUPS
from smoothkick.ppo import METHODS, SmoothPPO

# What the method "masked" leaves out of the paper's penalty.
WHERE_TO_SHOOT = [i for name in ("ball position", "aim direction")
                  for i in range(*INPUT_GROUPS[name])]


def train(task, ppo_config, method, weight, robots, iterations, out, init=None, seed=0, noise=0.3):
    torch.manual_seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = PenaltyEnv(robots, task, seed=seed)
    net = ActorCritic(NUM_OBS, NUM_ACTIONS, noise=noise)
    if init:
        net.load_state_dict(torch.load(init, weights_only=True)["net"])
        with torch.no_grad():
            net.log_std.clamp_(min=float(np.log(noise)))
    ppo = SmoothPPO(net, ppo_config, method, weight, free=WHERE_TO_SHOOT)
    buffer = Buffer(ppo_config.steps_per_update, robots, NUM_OBS, NUM_ACTIONS)
    obs = torch.from_numpy(env.observe())
    if not init:
        net.norm.update(obs)
    start = time.time()
    with open(out / "log.csv", "w", newline="") as f:
        log = None
        for it in range(iterations):
            obs, stats = collect(env, net, buffer, obs)
            learn = ppo.update(buffer)
            net.norm.update(buffer.obs.flatten(0, 1))
            episodes = max(stats["episodes"], 1)
            row = {"iteration": it, "steps": (it + 1) * robots * ppo_config.steps_per_update,
                   "minutes": (time.time() - start) / 60,
                   "success": stats["success"] / episodes, "fallen": stats["fallen"] / episodes,
                   "ball_speed": stats["ball_speed"], "reward": stats["reward"],
                   "noise": net.log_std.exp().mean().item(), **learn}
            if log is None:
                log = csv.DictWriter(f, row.keys())
                log.writeheader()
            log.writerow({k: round(v, 5) for k, v in row.items()})
            f.flush()
            if it % 20 == 0 or it == iterations - 1:
                print("  ".join(f"{k} {v:.3g}" for k, v in row.items()), flush=True)
                torch.save({"net": net.state_dict(), "task": asdict(task),
                            "method": {"name": method, "weight": weight, "seed": seed}},
                           out / "checkpoint.pt")
    # Only a finished run has a policy.pt, so that compare.py never picks up half a run.
    (out / "checkpoint.pt").replace(out / "policy.pt")
    return net


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--weight", type=float, required=True, help="of the penalty")
    parser.add_argument("--out", required=True)
    parser.add_argument("--init", help="start from this policy instead of from scratch")
    parser.add_argument("--config", default=str(KICK_REPO / "configs/penalty.yaml"),
                        help="a training stage of g1-penalty-kick")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--robots", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                        help="change a task setting, for example jerk=-0.05")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    task = {**cfg.get("task", {}), "jerk": 0.0}
    for change in args.set:
        name, value = change.split("=")
        task[name] = yaml.safe_load(value)
    train(TaskConfig(**task), PPOConfig(**cfg.get("ppo", {})), args.method, args.weight,
          args.robots or cfg["num_envs"], args.iterations or cfg["iterations"], args.out,
          args.init, args.seed, cfg.get("noise", 0.5))


if __name__ == "__main__":
    main()
