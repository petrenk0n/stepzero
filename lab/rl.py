"""Milestone 3: Minimal vectorized CartPole environment and CleanRL-style PPO from scratch."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


@dataclass
class PPOConfig:
    n_envs: int = 64
    rollout_steps: int = 128
    hidden_dim: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 512
    lr: float = 3e-4


class VectorCartPole:
    """Zero-dependency vectorized CartPole-v1 physics (Barto-Sutton equations) on CPU or GPU.

    State: [cart_pos, cart_vel, pole_angle, pole_ang_vel]
    Actions: 0 (push left), 1 (push right)
    Max episode length: 500 steps (+1 reward per balanced step).
    """

    GRAVITY = 9.8
    MASSCART = 1.0
    MASSPOLE = 0.1
    TOTAL_MASS = MASSCART + MASSPOLE
    HALF_LEN = 0.5
    POLEMASS_LEN = MASSPOLE * HALF_LEN
    FORCE_MAG = 10.0
    TAU = 0.02
    X_LIMIT = 2.4
    THETA_LIMIT = 12.0 * 2.0 * math.pi / 360.0
    MAX_STEPS = 500

    def __init__(self, n_envs: int, device: torch.device, seed: int = 42) -> None:
        self.n_envs = n_envs
        self.device = device
        self.rng = torch.Generator(device=device)
        self.rng.manual_seed(seed)
        self.state = torch.empty((n_envs, 4), device=device)
        self.ep_len = torch.zeros(n_envs, dtype=torch.long, device=device)
        self.reset_all()

    def reset_all(self) -> torch.Tensor:
        self.state.uniform_(-0.05, 0.05, generator=self.rng)
        self.ep_len.zero_()
        return self.state.clone()

    def _reset_mask(self, mask: torch.Tensor) -> None:
        n = int(mask.sum().item())
        if n == 0:
            return
        fresh = torch.empty((n, 4), device=self.device).uniform_(-0.05, 0.05, generator=self.rng)
        self.state[mask] = fresh
        self.ep_len[mask] = 0

    def step(
        self,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        x, x_dot, theta, theta_dot = self.state.unbind(dim=-1)
        force = torch.where(action == 1, self.FORCE_MAG, -self.FORCE_MAG)
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        temp = (force + self.POLEMASS_LEN * theta_dot.pow(2) * sin_t) / self.TOTAL_MASS
        theta_acc = (self.GRAVITY * sin_t - cos_t * temp) / (
            self.HALF_LEN * (4.0 / 3.0 - self.MASSPOLE * cos_t.pow(2) / self.TOTAL_MASS)
        )
        x_acc = temp - self.POLEMASS_LEN * theta_acc * cos_t / self.TOTAL_MASS

        x = x + self.TAU * x_dot
        x_dot = x_dot + self.TAU * x_acc
        theta = theta + self.TAU * theta_dot
        theta_dot = theta_dot + self.TAU * theta_acc

        self.state = torch.stack((x, x_dot, theta, theta_dot), dim=-1)
        self.ep_len += 1

        final_obs = self.state.clone()
        terminated = (x.abs() > self.X_LIMIT) | (theta.abs() > self.THETA_LIMIT)
        truncated = (self.ep_len >= self.MAX_STEPS) & ~terminated
        done = terminated | truncated
        reward = torch.ones(self.n_envs, device=self.device)

        finished_returns = self.ep_len[done].tolist() if bool(done.any()) else []
        self._reset_mask(done)
        return (
            self.state.clone(),
            reward,
            terminated.float(),
            truncated.float(),
            final_obs,
            finished_returns,
        )


class ActorCritic(nn.Module):
    """Shared-width MLP actor (policy logits) and critic (state value V(s))."""

    def __init__(self, obs_dim: int = 4, act_dim: int = 2, hidden_dim: int = 64) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self._init_orthogonal()

    def _init_orthogonal(self) -> None:
        for net, last_std in ((self.actor, 0.01), (self.critic, 1.0)):
            linears = [m for m in net if isinstance(m, nn.Linear)]
            for idx, layer in enumerate(linears):
                std = last_std if idx == len(linears) - 1 else math.sqrt(2.0)
                nn.init.orthogonal_(layer.weight, gain=std)
                nn.init.zeros_(layer.bias)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(obs).squeeze(-1)


@torch.no_grad()
def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized Advantage Estimation (GAE) over a (T, N) rollout buffer."""
    steps = rewards.size(0)
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(next_value)

    for t in reversed(range(steps)):
        next_non_terminal = 1.0 - dones[t]
        next_val = next_value if t == steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


def ppo_update(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    obs: torch.Tensor,
    actions: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    cfg: PPOConfig,
) -> dict[str, float]:
    """Run K epochs of minibatch PPO clipped surrogate updates."""
    n = obs.size(0)
    adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    pg_losses: list[float] = []
    v_losses: list[float] = []
    entropies: list[float] = []
    kls: list[float] = []
    clip_fracs: list[float] = []
    grad_norms: list[float] = []

    for _ in range(cfg.update_epochs):
        perm = torch.randperm(n, device=obs.device)
        for start in range(0, n, cfg.minibatch_size):
            idx = perm[start : start + cfg.minibatch_size]
            _, new_logprob, entropy, new_value = model.get_action_and_value(obs[idx], actions[idx])

            log_ratio = new_logprob - old_logprobs[idx]
            ratio = log_ratio.exp()

            with torch.no_grad():
                # Schulman's unbiased approx KL: (r - 1) - log(r)
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item()
                kls.append(approx_kl)
                clip_fracs.append(clip_frac)

            mb_adv = adv[idx]
            pg_loss1 = -mb_adv * ratio
            pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            v_loss = 0.5 * F.mse_loss(new_value, returns[idx])
            ent_loss = entropy.mean()
            loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).item()
            optimizer.step()

            pg_losses.append(pg_loss.item())
            v_losses.append(v_loss.item())
            entropies.append(ent_loss.item())
            grad_norms.append(gn)

    mean = lambda xs: sum(xs) / max(1, len(xs))
    return {
        "loss": round(mean(pg_losses) + cfg.vf_coef * mean(v_losses), 4),
        "value_loss": round(mean(v_losses), 4),
        "entropy": round(mean(entropies), 4),
        "kl": round(mean(kls), 5),
        "clip_frac": round(mean(clip_fracs), 4),
        "grad_norm": round(mean(grad_norms), 4),
    }
