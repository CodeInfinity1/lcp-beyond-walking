# Why a smooth walker loses its aim

*Research note, 30 December 2026. First results in simulation, not a finished study.*

## The question

Policies trained in simulation tend to shake: the action jumps from one decision to the next. Lipschitz-constrained policies (LCP, Chen et al. [1]) cure this for a walking humanoid by punishing how strongly the policy reacts to its inputs. The authors tested walking and name more dynamic skills as future work. Here the robot has to run up to a ball and shoot it at a chosen point between the posts.

## What the paper's penalty measures

The action is the output of a network plus noise, $a \sim \mathcal N(\mu(s), \mathrm{diag}(\sigma^2))$. LCP adds this term to the PPO loss, with every input normalised to a spread of 1:

$$\lambda\,\mathbb E\,\big\lVert \nabla_s \log \pi(a \mid s) \big\rVert^2$$

With $J = \partial\mu/\partial s$ the gradient is $J^\top (a-\mu)/\sigma^2$. Averaging over the noise in $a$ leaves the squared sensitivity to each input $i$, all with the same weight:

$$\mathbb E_a \big\lVert \nabla_s \log \pi \big\rVert^2 = \sum_i \sum_k \Big(\frac{J_{ki}}{\sigma_k}\Big)^2$$

What shakes the robot is something else, the change of the action until the next decision. To first order it is $J\,\Delta s$. When the inputs move independently of each other and of $J$, its mean square is

$$\mathbb E \sum_k \Big(\frac{(J\,\Delta s)_k}{\sigma_k}\Big)^2 \approx \sum_i m_i \sum_k \Big(\frac{J_{ki}}{\sigma_k}\Big)^2, \qquad m_i = \mathbb E\,[\Delta s_i^2]$$

The paper's penalty is this expression with every $m_i = 1$, as if all inputs moved equally far.

## They do not

![Share of the penalty and of the action change, per group of inputs](inputs.png)

On the released kicker, the position of the ball and the direction to the target take **60%** of the paper's penalty and cause **2%** of the change of the action. Their spread is large, because every penalty starts somewhere else and aims somewhere else. But from one decision to the next they move by only a tenth of that spread. Joint speeds and the turning rate move by two thirds of theirs. Together with the last actions they take 20% of the penalty and cause 78% of the change ([`inputs.csv`](../results/inputs.csv)).

So the cheapest way to lower the paper's penalty is to care less about where the ball and the target are.

## The change

Multiply the gradient for input $i$ by $\sqrt{m_i}$ before squaring it, with $m_i$ estimated during training and scaled to a mean of 1 ([`scales.py`](../smoothkick/scales.py)). This is the paper's method with every input measured in units of its typical step instead of its overall spread. It is one line more than LCP and has the same single weight $\lambda$.

Over 6,000 states of the released kicker, this penalty averages 8.46 before the scaling to a mean of 1. The true squared change of the action averages 8.88. The paper's penalty averages 129 ([`agreement.csv`](../results/agreement.csv)). This only holds on average: which states have the large changes depends on how far the inputs move at that moment (rank correlation 0.89), and neither penalty predicts it (−0.18 and −0.09).

## The test

Every method starts from the released kicker and trains for 100 more iterations (3.3 million steps). The kicker's own reward for small changes of the action is switched off, because the penalties are meant to replace it. Then every policy takes 1,000 shots at random points between the posts, and 1,000 penalties against the keeper.

| Method | What it punishes |
|---|---|
| LCP [1] | sensitivity to every input alike |
| LCP, freed by hand | the same without ball position and aim direction |
| **scaled** | sensitivity to every input, by its typical step |
| L2C2 [2], simplified | sensitivity to every input, by its step at that moment |
| temporal, as in CAPS [3] and CATS [4] | the change of the action until the next decision |
| low-pass filter | nothing, it smooths the actions of the released kicker |

## Results

![Misses against jitter for every policy](tradeoff.png)

*Small dots are single trainings, large dots their mean. The best policies are at the bottom left.*

| Policy | Weight | Seeds | Goals | Within 0.5 m | Time to the kick | Ball speed | Action jitter | Joint jitter | Action jitter, noisy ball |
|---|---|---|---|---|---|---|---|---|---|
| Released kicker |  |  | 97.4% | 97.5% | 3.0 s | 9.8 m/s | 5,823 | 2,601 | 6,378 |
| No penalty |  | 1 | 97.2% | 96.0% | 2.9 s | 9.6 m/s | 6,591 | 2,608 | 7,271 |
| Low-pass filter | 0.7 |  | 96.5% | 94.8% | 3.0 s | 9.5 m/s | 3,235 | 2,391 | 3,516 |
| Low-pass filter | 0.5 |  | 89.3% | 85.0% | 3.1 s | 9.1 m/s | 2,010 | 2,242 | 2,183 |
| Low-pass filter | 0.3 |  | 48.7% | 25.2% | 3.2 s | 6.8 m/s | 1,041 | 2,060 | 1,133 |
| LCP (the paper) | 0.002 | 2 | 90.5% | 80.5% | 3.6 s | 9.6 m/s | 2,735 | 1,979 | 2,875 |
| LCP (the paper) | 0.005 | 1 | 49.6% | 24.9% | 4.2 s | 8.2 m/s | 1,848 | 1,723 | 1,944 |
| LCP (the paper) | 0.01 | 1 | 29.0% | 7.9% | 4.5 s | 6.1 m/s | 955 | 1,172 | 1,050 |
| LCP, freed by hand | 0.01 | 1 | 91.9% | 88.8% | 3.4 s | 9.3 m/s | 1,638 | 1,717 | 2,290 |
| **Scaled (this project)** | 0.01 | 2 | 94.9% | 94.6% | 3.2 s | 9.3 m/s | 1,965 | 1,903 | 2,654 |
| **Scaled (this project)** | 0.03 | 2 | 91.2% | 82.6% | 3.7 s | 8.7 m/s | 1,061 | 1,631 | 1,655 |
| L2C2, simplified | 0.15 | 1 | 92.5% | 89.5% | 3.4 s | 8.4 m/s | 1,257 | 1,784 | 1,978 |
| Temporal | 0.05 | 2 | 91.5% | 86.9% | 3.3 s | 7.8 m/s | 1,034 | 1,738 | 1,821 |

*Mean over the seeds. Jitter is the mean size of the third derivative in rad/s³, as in the paper, while the policy is in control. The last column adds 3 cm of random noise to the ball position at every decision. Every single training is in [`results.csv`](../results/results.csv).*

**The paper's penalty makes this robot lose its aim.** At the weight the authors chose, 0.002, 81% of the shots come within 0.5 m of the aim, down from 97.5%. The two trainings differ a lot, 90% and 71%. At 0.005 the action is as calm as with the scaled penalty at 0.01, but only 25% of the shots come that close, against 95%. At the same jitter of the action, even a low-pass filter behind the released kicker does better.

**It loses what the analysis says it would lose.** At 0.002 the reaction to the ball position falls to 27% of the released kicker's, and the reaction to the aim direction to 34%. The scaled penalty at 0.01 keeps 78% and 57%. Instead it cuts the reaction to joint speeds and turning rate to 22%, where LCP leaves 46% and 43%.

![What is left of the reaction to each input](responses.png)

**Most of the gain comes from two groups of inputs.** Freeing the ball position and the aim direction by hand already brings 89% of the shots within 0.5 m. The scaled penalty does as well without anyone choosing the inputs.

**The scaled penalty does not beat the earlier methods.** At an action jitter of about 1,050 it scores like the temporal penalty (91.2% and 91.5% goals). The temporal one puts more shots within 0.5 m (87% against 83%) and kicks 0.4 s earlier. The scaled one shoots harder (8.7 against 7.8 m/s) and leaves the joints 6% calmer. The gap in ball speed is the same in both seeds and has a plausible reason: the kick is the largest change of the action there is, and a temporal penalty punishes exactly that. L2C2 lies in between, with one training so far.

**Noise on the ball takes back part of the gain.** With 3 cm of noise the jitter of the action rises by 5% with LCP at 0.002, by 35% with the scaled penalty at 0.01 and by 76% with the temporal one. These policies still react to the ball, and now it seems to move. The aim hardly changes.

A separate C++ program with its own physics loop, network code and jitter formula agrees for all 14 policies: within 4 points on the shots within 0.5 m, and within 3% on the jitter of the joint targets ([`cpp.csv`](../results/cpp.csv)).

## What this does not show

- **The paper trains from scratch.** Here a finished policy gets 100 more iterations. A policy that grows up with the penalty may find a way to aim that costs less.
- **One robot, one task, one or two trainings per setting.** Two trainings with LCP at 0.002 differ by 19 points, so more seeds can still change the picture.
- **Simulation only.** Apart from the noise test, the policy sees the exact state.
- The weights cannot be compared between robots or methods, because each penalty adds up different things. That is why the methods are compared at the same jitter and not at the same weight.
- The walking policy underneath is frozen and shakes too. No penalty here can reach that part: with the scaled penalty at 0.01 the jitter of the joint targets falls from 14,200 to 10,000 rad/s³, while the learned part falls to a third.

## Related work

- **L2C2 (Kobayashi, 2022) [2] is the closest.** It moves every input by a random part of its own next step and punishes the change of the action. To first order that is this penalty with each state's own step instead of the typical one. The idea to measure inputs by their steps is therefore not new. The difference is which moments count: L2C2 and the temporal penalties punish most when the inputs move most, which includes the kick.
- CATS [4] finds that a temporal penalty alone keeps more of the return than spatial ones, and concludes that penalties should follow the directions in which the state really moves. The result above agrees and names the inputs that suffer otherwise. CATS does not compare with LCP.
- ALCP [5] makes the limit of LCP depend on the direction and the state, to control the stiffness of a humanoid's joints. It does not look at how far the inputs move.
- ASAP [6] also uses the transitions to decide which states are similar.

This list comes from a short search. A proper one has to come before any claim of novelty.

## Next

1. Train from scratch with three seeds, as in the paper: [`scripts/from_scratch.sh`](../scripts/from_scratch.sh). If LCP then aims as well as the others, the rest of this list is pointless.
2. Add a second task with a fixed target from a public benchmark, so that the result does not rest on one robot and one policy.
3. Train with a noisy ball position. The scales then see the noise and should punish the reaction to it.
4. Leave the noise of the policy out of the penalty. All penalties here shrink when $\sigma$ grows, and it does: to 0.34–0.37 with LCP or scaling, against 0.30 without a penalty.
5. Add the original L2C2 with its distance measure and its penalty on the value function.

## References

1. Z. Chen et al., *Learning Smooth Humanoid Locomotion through Lipschitz-Constrained Policies*, IROS 2025. [arXiv 2410.11825](https://arxiv.org/abs/2410.11825)
2. T. Kobayashi, *L2C2: Locally Lipschitz Continuous Constraint towards Stable and Smooth Reinforcement Learning*, IROS 2022. [arXiv 2202.07152](https://arxiv.org/abs/2202.07152)
3. S. Mysore et al., *Regularizing Action Policies for Smooth Control with Reinforcement Learning*, ICRA 2021. [arXiv 2012.06644](https://arxiv.org/abs/2012.06644)
4. *Revisiting Temporal Regularization for Smooth Control in Deep Reinforcement Learning* (CATS), 2026. [arXiv 2610.07910](https://arxiv.org/abs/2610.07910)
5. *Task-Specified Compliance Bounds for Humanoids via Lipschitz-Constrained Policies* (ALCP), 2026. [arXiv 2603.16180](https://arxiv.org/abs/2603.16180)
6. K. Kwak and H. Hwang, *Enhancing Control Policy Smoothness by Aligning Actions with Predictions from Preceding States* (ASAP), 2026. [arXiv 2601.18479](https://arxiv.org/abs/2601.18479)
