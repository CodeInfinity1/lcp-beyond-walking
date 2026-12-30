# Smooth policies for a robot that has to aim

[Lipschitz-constrained policies](https://lipschitz-constrained-policy.github.io) (LCP, Chen et al., IROS 2025) make a humanoid walk smoothly by punishing how strongly its policy reacts to its inputs. This repository rebuilds the method and tests it on a robot that has to do more than walk: a [Unitree G1 that takes penalty kicks](https://github.com/CodeInfinity1/g1-penalty-kick).

- **What goes wrong:** 60% of the paper's penalty falls on where the ball and the target are. These inputs hardly move between two decisions and cause 2% of the change of the action. The robot becomes smooth, but it also stops caring where it shoots.
- **The change:** measure every input by how far it typically moves in one step. The penalty then falls on the inputs that shake the robot.

![Aim and jitter of every policy](docs/tradeoff.png)

| Policy | Shots within 0.5 m of the aim | Goals against the keeper | Jitter of the action |
|---|---|---|---|
| Released kicker | 97.5% | 97.4% | 5,823 rad/s³ |
| LCP at the paper's weight, 0.002 | 80.5% | 90.5% | 2,735 rad/s³ |
| LCP at 0.005 | 24.9% | 49.6% | 1,848 rad/s³ |
| **Scaled at 0.01** | **94.6%** | **94.9%** | **1,965 rad/s³** |

At the same jitter, the scaled penalty brings 95% of the shots close to the aim and the paper's penalty 25%. Two earlier methods that also look at how far the state moves, L2C2 (2022) and a temporal penalty, do about as well as the scaled one. So this explains why the paper's penalty fails here and repairs it. It is not a better method than those two.

**These are first results:** the policies were fine-tuned from the released kicker, not trained from scratch as in the paper, with one or two random seeds each, and only in simulation. [docs/note.md](docs/note.md) has the derivation, all results, what they do not show, and the related work.

## Run it

Tested on Linux with Python 3.13, MuJoCo 4.2 and PyTorch 2.16. Training needs no GPU.

```bash
git clone --recurse-submodules https://github.com/CodeInfinity1/lcp-beyond-walking
cd lcp-beyond-walking
pip install -r requirements.txt
pytest
```

Train one policy from the released kicker (about six minutes on two cores), then test it:

```bash
python -m smoothkick.train --method scaled --weight 0.01 --iterations 100 \
    --init third_party/g1-penalty-kick/models/policy.pt --out runs/scaled
python -m smoothkick.evaluate runs/scaled/policy.pt
```

`scripts/fine_tune.sh` repeats the whole experiment behind this page in about two hours on two cores. On another machine the numbers come out a little different. `scripts/from_scratch.sh 0 1 2` runs the paper's own protocol, training from nothing with three random seeds. That takes about 16 hours and has not been run yet.

`scripts/check_cpp.sh` repeats the aim test of every policy in C++, with its own physics loop, network code and jitter formula, as a check on the Python numbers. It needs CMake and a C++17 compiler.

## Where things are

| | |
|---|---|
| `smoothkick/penalties.py` | the paper's penalty, L2C2 (simplified) and the temporal penalty |
| `smoothkick/scales.py` | how far every input typically moves in one step |
| `smoothkick/ppo.py`, `train.py` | the kicker's PPO with a penalty in the policy loss |
| `smoothkick/diagnose.py` | which inputs take the penalty and which ones move the action |
| `smoothkick/evaluate.py`, `metrics.py` | aim, goals and jitter of a policy |
| `smoothkick/compare.py`, `plot.py` | the tables in `results/` and the figures in `docs/` |
| `cpp/smoothness.cpp` | the same smoothness test in C++ |

The robot, its simulation and the released policy come from the submodule in `third_party/`.
