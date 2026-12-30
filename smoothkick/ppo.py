"""The kicker's PPO with a smoothness penalty in the policy loss."""

import numpy as np
import torch
from g1kick.ppo import PPO

from smoothkick.penalties import lipschitz_penalty, local_penalty, temporal_penalty
from smoothkick.scales import StepScale

METHODS = {
    "none": "no penalty",
    "lcp": "the paper: every input counts the same",
    "scaled": "this project: every input counts as much as it moves",
    "masked": "the paper, but the inputs that tell where to shoot are free, picked by hand",
    "local": "L2C2, simplified: every input counts as much as it moves right now",
    "temporal": "CAPS and CATS: the change of the action between two decisions",
}


class SmoothPPO(PPO):
    """Same as g1kick's PPO when the method is "none". A test checks that."""

    def __init__(self, net, config, method, weight, free=()):
        """free: the inputs that the method "masked" does not punish."""
        super().__init__(net, config)
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}, choose from {', '.join(METHODS)}")
        if method == "masked" and not len(free):
            raise ValueError("masked needs a list of free inputs")
        self.method, self.weight = method, weight
        self.scale = StepScale(len(net.norm.mean))
        mask = torch.ones(len(net.norm.mean))
        mask[list(free)] = 0
        self.mask = mask / mask.square().mean().sqrt()  # as strong in total as the others

    def _penalty(self, x, actions, later, keep):
        actor, log_std = self.net.actor, self.net.log_std
        if self.method == "temporal":
            return temporal_penalty(actor, log_std, x, later, keep)
        if self.method == "local":
            return local_penalty(actor, log_std, x, later, keep)
        scale = {"scaled": self.scale.value(), "masked": self.mask}.get(self.method)
        return lipschitz_penalty(actor, log_std, x, actions, scale)

    def update(self, buffer):
        cfg, net = self.cfg, self.net
        advantages = buffer.advantages(cfg.gamma, cfg.lam)
        returns = (advantages + buffer.values[:-1]).flatten()
        advantages = advantages.flatten()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        obs, actions = buffer.obs.flatten(0, 1), buffer.actions.flatten(0, 1)
        old_log_probs = buffer.log_probs.flatten()

        with torch.no_grad():
            x = net.norm(buffer.obs)
        self.scale.update(x, buffer.dones)
        # The input one decision later. The last step has none, so it does not count.
        later = torch.cat([x[1:], x[-1:]]).flatten(0, 1)
        keep = torch.cat([1 - buffer.dones[:-1], torch.zeros_like(buffer.dones[-1:])]).flatten()
        x = x.flatten(0, 1)

        kls, penalties = [], []
        for _ in range(cfg.epochs):
            for ids in torch.randperm(len(obs)).chunk(cfg.minibatches):
                dist = net.distribution(obs[ids])
                log_probs = dist.log_prob(actions[ids]).sum(-1)
                ratio = (log_probs - old_log_probs[ids]).exp()
                gain = torch.min(
                    ratio * advantages[ids],
                    ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * advantages[ids])
                value_loss = (net.value(obs[ids]) - returns[ids]).square().mean()
                loss = (-gain.mean() + cfg.value_weight * value_loss
                        - cfg.entropy * dist.entropy().sum(-1).mean())
                if self.method != "none":
                    penalty = self._penalty(x[ids], actions[ids], later[ids], keep[ids])
                    loss = loss + self.weight * penalty
                    penalties.append(penalty.item())
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    log_ratio = log_probs - old_log_probs[ids]
                    kls.append(((log_ratio.exp() - 1) - log_ratio).mean().item())
        kl = float(np.mean(kls))
        self._adapt_learning_rate(kl)
        return {"kl": kl, "learning_rate": self.learning_rate,
                "penalty": float(np.mean(penalties)) if penalties else 0.0}
