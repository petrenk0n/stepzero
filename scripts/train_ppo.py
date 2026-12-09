"""Milestone 3: Train PPO from scratch on vectorized CartPole with StepZero Monitor logging."""

from __future__ import annotations

import argparse
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import torch

from lab.monitor import Monitor
from lab.rl import ActorCritic, PPOConfig, VectorCartPole, compute_gae, ppo_update


def pick_rl_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_policy(model: ActorCritic, device: torch.device, episodes: int = 16) -> tuple[float, float]:
    """Run deterministic (greedy) evaluation episodes and return (mean_return, pass_at_1).

    Records only each environment's first completed episode so early failures cannot
    crowd out long surviving episodes.
    """
    env = VectorCartPole(n_envs=episodes, device=device, seed=999)
    obs = env.reset_all()
    recorded = torch.zeros(episodes, dtype=torch.bool, device=device)
    first_returns = torch.zeros(episodes, device=device)
    step_counts = torch.zeros(episodes, device=device)

    for _ in range(VectorCartPole.MAX_STEPS + 2):
        actions = model.actor(obs).argmax(dim=-1)
        obs, _, term, trunc, _, _ = env.step(actions)
        step_counts += 1.0
        done = (term > 0.5) | (trunc > 0.5)
        newly_done = done & ~recorded
        if bool(newly_done.any()):
            first_returns[newly_done] = step_counts[newly_done]
            recorded[newly_done] = True
        if bool(recorded.all()):
            break

    first_returns[~recorded] = step_counts[~recorded]
    sample = first_returns.tolist()
    mean_ret = sum(sample) / len(sample)
    solved_rate = sum(1 for r in sample if r >= VectorCartPole.MAX_STEPS) / len(sample)
    return mean_ret, solved_rate


def main() -> None:
    p = argparse.ArgumentParser(description="StepZero Milestone 3 PPO trainer on VectorCartPole")
    p.add_argument("--name", type=str, default="m3-ppo-cartpole")
    p.add_argument("--updates", type=int, default=80)
    p.add_argument("--n-envs", type=int, default=64)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = pick_rl_device()
    cfg = PPOConfig(
        n_envs=args.n_envs,
        rollout_steps=args.rollout_steps,
        lr=args.lr,
        clip_eps=args.clip_eps,
        ent_coef=args.ent_coef,
        gae_lambda=args.gae_lambda,
        gamma=args.gamma,
    )

    env = VectorCartPole(n_envs=cfg.n_envs, device=device, seed=args.seed)
    model = ActorCritic(hidden_dim=cfg.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    run_config = {
        "env": {"name": "VectorCartPole-v1", "max_steps": VectorCartPole.MAX_STEPS},
        "ppo": {**asdict(cfg), "updates": args.updates, "seed": args.seed},
    }
    tags = ["milestone-3", "ppo", "cartpole"]
    if cfg.clip_eps >= 5.0:
        tags.append("no-clip")
    if cfg.ent_coef == 0.0:
        tags.append("no-entropy")

    with Monitor(
        name=args.name,
        config=run_config,
        runs_dir=args.runs_dir,
        tags=tags,
        run_type="ppo",
    ) as mon:
        def emit(msg: str) -> None:
            mon.log_text(msg)
            print(msg, flush=True)

        obs = env.reset_all()
        recent_returns: deque[int] = deque(maxlen=100)
        total_env_steps = 0
        t_start = time.perf_counter()

        emit(
            f"device={device.type} | envs={cfg.n_envs} | rollout_steps={cfg.rollout_steps} "
            f"| clip_eps={cfg.clip_eps} | ent_coef={cfg.ent_coef} | gae_lambda={cfg.gae_lambda}"
        )

        buf_obs = torch.zeros((cfg.rollout_steps, cfg.n_envs, 4), device=device)
        buf_act = torch.zeros((cfg.rollout_steps, cfg.n_envs), dtype=torch.long, device=device)
        buf_logp = torch.zeros((cfg.rollout_steps, cfg.n_envs), device=device)
        buf_rew = torch.zeros((cfg.rollout_steps, cfg.n_envs), device=device)
        buf_done = torch.zeros((cfg.rollout_steps, cfg.n_envs), device=device)
        buf_val = torch.zeros((cfg.rollout_steps, cfg.n_envs), device=device)

        for update in range(1, args.updates + 1):
            t_upd = time.perf_counter()
            frac = 1.0 - (update - 1) / max(1, args.updates)
            optimizer.param_groups[0]["lr"] = cfg.lr * frac

            for t in range(cfg.rollout_steps):
                buf_obs[t] = obs
                with torch.no_grad():
                    action, logp, _, val = model.get_action_and_value(obs)
                buf_act[t] = action
                buf_logp[t] = logp
                buf_val[t] = val

                obs, reward, term, trunc, final_obs, finished = env.step(action)
                done = torch.clamp(term + trunc, max=1.0)
                if bool(trunc.any()):
                    # Time-limit bootstrap from pre-reset final_obs without leaking across the reset
                    with torch.no_grad():
                        final_val = model.get_value(final_obs)
                    reward = reward + cfg.gamma * trunc * final_val
                buf_rew[t] = reward
                buf_done[t] = done
                recent_returns.extend(finished)
                total_env_steps += cfg.n_envs

            with torch.no_grad():
                next_val = model.get_value(obs)
            advantages, returns = compute_gae(
                buf_rew, buf_val, buf_done, next_val, cfg.gamma, cfg.gae_lambda
            )

            stats = ppo_update(
                model,
                optimizer,
                buf_obs.reshape(-1, 4),
                buf_act.reshape(-1),
                buf_logp.reshape(-1),
                advantages.reshape(-1),
                returns.reshape(-1),
                cfg,
            )

            mean_ret = sum(recent_returns) / len(recent_returns) if recent_returns else 0.0
            dt = max(1e-6, time.perf_counter() - t_upd)
            steps_per_sec = (cfg.n_envs * cfg.rollout_steps) / dt

            metrics: dict[str, float] = {
                "reward": round(mean_ret / VectorCartPole.MAX_STEPS, 4),
                "response_len": round(mean_ret, 1),
                "kl": stats["kl"],
                "entropy": stats["entropy"],
                "loss": stats["loss"],
                "value_loss": stats["value_loss"],
                "clip_frac": stats["clip_frac"],
                "grad_norm": stats["grad_norm"],
                "lr": optimizer.param_groups[0]["lr"],
                "tok_per_sec": round(steps_per_sec, 1),
            }

            if update == 1 or update % args.eval_every == 0 or update == args.updates:
                eval_ret, solved_rate = evaluate_policy(model, device)
                metrics["pass_at_1"] = round(solved_rate, 3)
                status_text = (
                    "Solved (held pole upright for all 500 steps)"
                    if solved_rate >= 0.8
                    else ("Balancing well" if eval_ret >= 200 else "Still learning to balance")
                )
                mon.log_sample(
                    step=update,
                    prompt=f"CartPole-v1 greedy eval (16 parallel envs, update {update}/{args.updates})",
                    completion=(
                        f"{status_text}: mean episode return = {eval_ret:.1f} / 500 "
                        f"| solved rate = {solved_rate * 100:.0f}% "
                        f"| entropy = {stats['entropy']:.3f} nats | approx_kl = {stats['kl']:.4f}"
                    ),
                    reward=round(eval_ret / VectorCartPole.MAX_STEPS, 3),
                    kl=stats["kl"],
                    advantage=round(float(advantages.mean().item()), 4),
                    meta={"eval_return": round(eval_ret, 1), "clip_frac": stats["clip_frac"]},
                )

            mon.log(step=update, tokens=total_env_steps, metrics=metrics)
            if update == 1 or update % 5 == 0 or update == args.updates:
                emit(
                    f"upd={update:03d}/{args.updates} | ret={mean_ret:5.1f}/500 "
                    f"| reward={metrics['reward']:.3f} | kl={stats['kl']:.4f} "
                    f"| ent={stats['entropy']:.3f} | clip={stats['clip_frac']:.2f} "
                    f"| env_steps/s={steps_per_sec:,.0f}"
                )

        elapsed = time.perf_counter() - t_start
        emit(f"ppo complete | total_env_steps={total_env_steps:,} | elapsed={elapsed:.1f}s")


if __name__ == "__main__":
    main()
