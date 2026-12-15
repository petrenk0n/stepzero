"""Milestone 4 (Lesson 13): RL with verifiable rewards using GRPO on multi-turn tool use."""

from __future__ import annotations

import argparse
import copy
import math
import random
import time
from pathlib import Path

import torch

from lab.model import Transformer
from lab.monitor import Monitor
from lab.post_train import (
    ByteChatTokenizer,
    build_sft_dataset,
    pad_sft_batch,
    post_train_model_config,
    save_chat_model,
)
from lab.rlvr import (
    VERIFIERS,
    action_logprobs,
    collect_rollouts,
    group_advantages,
    grpo_loss,
    pad_rollouts,
    sloppy_demonstrations,
    verify_strict,
)


def sft_warmup(
    model: Transformer, tok: ByteChatTokenizer, data: list[dict], steps: int, rng: random.Random
) -> None:
    """Supervised warm start on imperfect demonstrations, so RL has mistakes to fix."""
    device = next(model.parameters()).device
    encoded = [tok.encode_conversation(ex["turns"]) for ex in data]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    warm = max(1, steps // 10)
    for step in range(1, steps + 1):
        # Linear warmup, then cosine decay to 10% (the same schedule as scripts/train_sft.py).
        prog = (step - warm) / max(1, steps - warm)
        scale = step / warm if step <= warm else 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = 3e-3 * scale
        xs, ys = pad_sft_batch(rng.sample(encoded, k=32), max_len=model.cfg.seq_len, device=device)
        opt.zero_grad(set_to_none=True)
        _, loss = model(xs, ys)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


@torch.no_grad()
def evaluate(model: Transformer, tok: ByteChatTokenizer, val: list[dict], verifier) -> dict:
    """One greedy episode per held-out task, scored by the real verifier and the training one."""
    episodes = [g[0] for g in collect_rollouts(model, tok, val, 1, verifier, temperature=0.0)]
    n = len(episodes)
    return {
        "pass_at_1": sum(verify_strict(r.ex, r.final) for r in episodes) / n,
        "verifier_reward": sum(r.reward for r in episodes) / n,
        "tool_ok": sum(r.call == r.ex["tool_call"] for r in episodes) / n,
        "episodes": episodes,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="StepZero Lesson 13: GRPO with a verifiable reward")
    p.add_argument("--name", type=str, default="m4-grpo")
    p.add_argument("--updates", type=int, default=80)
    p.add_argument("--warmup-steps", type=int, default=800, help="SFT steps before RL starts")
    p.add_argument(
        "--sloppy-frac",
        type=float,
        default=0.5,
        help="Share of warm-start demonstrations whose answer was read from the wrong tool field",
    )
    p.add_argument("--tasks-per-update", type=int, default=16)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=2, help="Gradient passes over each batch of rollouts")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--beta", type=float, default=0.04, help="KL penalty toward the warm-start policy")
    p.add_argument("--no-baseline", action="store_true", help="Use raw rewards instead of group advantages")
    p.add_argument("--verifier", type=str, default="strict", choices=list(VERIFIERS))
    p.add_argument(
        "--sampler-precision",
        type=str,
        default="fp32",
        choices=["fp32", "bf16"],
        help="Precision of the rollout sampler's forward passes; the trainer always runs FP32",
    )
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    tok = ByteChatTokenizer()
    verifier = VERIFIERS[args.verifier]
    train_data, val_data = build_sft_dataset(n_train=960, n_val=48, seed=args.seed)

    cfg = post_train_model_config(seq_len=384)
    model = Transformer(cfg).to(device)

    run_config = {
        "model": {"params": model.num_params(), "n_layers": cfg.n_layers, "d_model": cfg.d_model},
        "grpo": {
            "updates": args.updates,
            "warmup_steps": args.warmup_steps,
            "sloppy_frac": args.sloppy_frac,
            "tasks_per_update": args.tasks_per_update,
            "group_size": args.group_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "clip_eps": args.clip_eps,
            "beta": args.beta,
            "group_baseline": not args.no_baseline,
            "verifier": args.verifier,
            "sampler_precision": args.sampler_precision,
            "seed": args.seed,
        },
    }
    tags = ["milestone-4", "grpo", f"verifier-{args.verifier}", f"g{args.group_size}"]

    with Monitor(
        name=args.name, config=run_config, runs_dir=args.runs_dir, tags=tags, run_type="rlvr"
    ) as mon:
        def emit(msg: str) -> None:
            mon.log_text(msg)
            print(msg, flush=True)

        emit(
            f"device={device.type} | params={model.num_params() / 1e6:.2f}M | verifier={args.verifier} "
            f"| group_size={args.group_size} | group_baseline={not args.no_baseline}"
        )
        demos = sloppy_demonstrations(train_data, args.sloppy_frac, rng)
        sft_warmup(model, tok, demos, args.warmup_steps, rng)
        ref_model = copy.deepcopy(model).eval().requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

        def log_eval(step: int, metrics: dict[str, float]) -> None:
            ev = evaluate(model, tok, val_data, verifier)
            metrics["pass_at_1"] = round(ev["pass_at_1"], 4)
            metrics["tool_call_acc"] = round(ev["tool_ok"], 4)
            if args.verifier != "strict":
                metrics["verifier_reward_eval"] = round(ev["verifier_reward"], 4)
            ep = ev["episodes"][step % len(ev["episodes"])]
            turns = [dict(t, masked=True) for t in ep.ex["turns"][:2]] + [
                {"role": "assistant", "content": ep.call or "(empty)", "tool_call": ep.call},
                {"role": "tool", "content": ep.tool_out, "masked": True},
                {"role": "assistant", "content": ep.final or "(empty)"},
            ]
            mon.log_sample(
                step=step,
                prompt=ep.ex["turns"][1]["content"],
                completion=ep.final or "(empty)",
                reward=ep.reward,
                turns=turns,
                meta={"expected": ep.ex["expected"], "verifier": args.verifier},
            )
            emit(
                f"upd={step:03d}/{args.updates} | pass@1={ev['pass_at_1'] * 100:5.1f}% "
                f"| tool_call_acc={ev['tool_ok'] * 100:5.1f}% "
                f"| verifier_reward(eval)={ev['verifier_reward']:.3f}"
            )

        warm: dict[str, float] = {}
        log_eval(0, warm)
        mon.log(step=0, tokens=0, metrics=warm)

        total_tokens = 0
        t_start = time.perf_counter()
        for update in range(1, args.updates + 1):
            tasks = rng.sample(train_data, k=args.tasks_per_update)
            with torch.no_grad():
                bf16 = args.sampler_precision == "bf16"
                groups = collect_rollouts(model, tok, tasks, args.group_size, verifier, bf16=bf16)
                flat = [r for g in groups for r in g]
                xs, ys = pad_rollouts(flat, device)
                old_logp = action_logprobs(model, xs, ys)
                ref_logp = action_logprobs(ref_model, xs, ys)
                # Sampler's log-prob minus the trainer's, for the same tokens and weights.
                gap = torch.tensor([lp for r in flat for lp in r.sampler_logp], device=device)
                gap -= old_logp[ys != -100]
            rewards = torch.tensor([[r.reward for r in g] for g in groups], device=device)
            adv = group_advantages(rewards, baseline=not args.no_baseline).reshape(-1)

            for _ in range(args.epochs):
                stats = grpo_loss(model, xs, ys, old_logp, ref_logp, adv, args.clip_eps, args.beta)
                optimizer.zero_grad(set_to_none=True)
                stats.loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                optimizer.step()

            n_actions = int((ys != -100).sum().item())
            total_tokens += n_actions
            metrics: dict[str, float] = {
                "loss": round(float(stats.loss.item()), 4),
                "reward": round(float(rewards.mean().item()), 4),
                "kl": round(float(stats.kl.item()), 5),
                "entropy": round(float(stats.entropy.item()), 4),
                "clip_frac": round(float(stats.clip_frac.item()), 4),
                "grad_norm": round(grad_norm, 4),
                "response_len": round(n_actions / len(flat), 2),
                # Share of tasks where the attempts disagreed, so the group carried a signal.
                "mixed_groups": round(float((rewards.std(dim=1) > 0).float().mean().item()), 4),
                # Unrounded: with an FP32 sampler these sit near 1e-8.
                "mismatch_abs": float(gap.abs().mean().item()),
                "mismatch_kl": float(gap.mean().item()),
            }
            if update % args.eval_every == 0 or update == args.updates:
                log_eval(update, metrics)
            mon.log(step=update, tokens=total_tokens, metrics=metrics)

        emit(f"grpo complete | elapsed={time.perf_counter() - t_start:.1f}s")
        system = val_data[0]["turns"][0]["content"]
        examples = [ex["turns"][1]["content"] for ex in val_data[:3]]
        path = save_chat_model(model, mon.run_dir, system, examples, tools=True)
        emit(f"saved model -> {path}")


if __name__ == "__main__":
    main()
