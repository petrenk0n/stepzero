"""Milestone 3 unit tests: VectorCartPole physics, exact GAE math, and PPO updates."""

from __future__ import annotations

import torch

from lab.rl import ActorCritic, PPOConfig, VectorCartPole, compute_gae, ppo_update


def test_vector_cartpole_shapes_and_reset() -> None:
    env = VectorCartPole(n_envs=8, device=torch.device("cpu"), seed=0)
    obs = env.reset_all()
    assert obs.shape == (8, 4)

    # Always push right -> pole eventually falls and triggers auto-reset
    finished_total = 0
    for _ in range(100):
        obs, rew, term, finished = env.step(torch.ones(8, dtype=torch.long))
        assert obs.shape == (8, 4)
        assert rew.shape == (8,)
        assert term.shape == (8,)
        finished_total += len(finished)
    assert finished_total > 0


def test_compute_gae_exact_values() -> None:
    """Verify GAE reduces to 1-step TD at lambda=0 and full discounted return - V at lambda=1."""
    rewards = torch.tensor([[1.0], [1.0], [1.0]])
    values = torch.tensor([[0.5], [0.5], [0.5]])
    dones = torch.tensor([[0.0], [0.0], [1.0]])
    next_val = torch.tensor([99.0])  # ignored because step 2 is terminal

    # lambda=0: A_t = r_t + gamma * V_{t+1} * (1 - done_t) - V_t
    adv0, ret0 = compute_gae(rewards, values, dones, next_val, gamma=0.9, gae_lambda=0.0)
    expected_adv0 = torch.tensor([[0.95], [0.95], [0.5]])
    torch.testing.assert_close(adv0, expected_adv0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ret0, expected_adv0 + values, atol=1e-5, rtol=1e-5)

    # lambda=1: returns = [1 + 0.9 + 0.81, 1 + 0.9, 1.0] = [2.71, 1.9, 1.0]
    adv1, ret1 = compute_gae(rewards, values, dones, next_val, gamma=0.9, gae_lambda=1.0)
    expected_ret1 = torch.tensor([[2.71], [1.9], [1.0]])
    torch.testing.assert_close(ret1, expected_ret1, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(adv1, expected_ret1 - values, atol=1e-5, rtol=1e-5)


def test_ppo_update_smoke() -> None:
    torch.manual_seed(7)
    cfg = PPOConfig(n_envs=4, rollout_steps=16, update_epochs=2, minibatch_size=32)
    model = ActorCritic(hidden_dim=32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    obs = torch.randn(64, 4)
    with torch.no_grad():
        actions, old_logp, _, values = model.get_action_and_value(obs)
    advantages = torch.randn(64)
    returns = values + advantages

    stats = ppo_update(model, opt, obs, actions, old_logp, advantages, returns, cfg)
    assert stats["entropy"] > 0.0
    assert stats["kl"] >= 0.0
    assert 0.0 <= stats["clip_frac"] <= 1.0
