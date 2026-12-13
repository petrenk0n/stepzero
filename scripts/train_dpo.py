"""Milestone 4 (Lesson 12): LoRA from scratch and Direct Preference Optimization (DPO)."""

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
    apply_lora,
    build_preference_dataset,
    dpo_loss,
    generate_reply,
    merge_lora,
    pad_sft_batch,
    post_train_model_config,
    save_chat_model,
    sequence_logprobs,
)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def encode_pair(
    tok: ByteChatTokenizer,
    pair: dict,
) -> tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]:
    chosen = tok.encode_conversation(
        [{"role": "user", "content": pair["prompt"]}, {"role": "assistant", "content": pair["chosen"]}],
        mask_non_assistant=True,
    )
    rejected = tok.encode_conversation(
        [{"role": "user", "content": pair["prompt"]}, {"role": "assistant", "content": pair["rejected"]}],
        mask_non_assistant=True,
    )
    return chosen, rejected


def warmup_reference_policy(
    model: Transformer,
    tok: ByteChatTokenizer,
    train_pairs: list[dict],
    max_len: int,
    device: torch.device,
    steps: int = 50,
    seed: int = 42,
) -> None:
    """Brief SFT warmup on BOTH chosen and rejected completions so pi_ref starts neutral."""
    rng = random.Random(seed)
    all_examples: list[tuple[list[int], list[int]]] = []
    for pair in train_pairs:
        c, r = encode_pair(tok, pair)
        all_examples.append(c)
        all_examples.append(r)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
    model.train()
    for _ in range(steps):
        batch = rng.sample(all_examples, k=min(24, len(all_examples)))
        xs, ys = pad_sft_batch(batch, max_len=max_len, device=device)
        opt.zero_grad(set_to_none=True)
        _, loss = model(xs, ys)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


@torch.no_grad()
def evaluate_dpo(
    policy: Transformer,
    ref_model: Transformer,
    tok: ByteChatTokenizer,
    val_pairs: list[dict],
    val_encoded: list[tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]],
    beta: float,
    max_len: int,
    device: torch.device,
) -> tuple[float, float, float, float, str]:
    policy.eval()
    chosen_batch = [c for c, _ in val_encoded]
    rejected_batch = [r for _, r in val_encoded]
    c_x, c_y = pad_sft_batch(chosen_batch, max_len=max_len, device=device)
    r_x, r_y = pad_sft_batch(rejected_batch, max_len=max_len, device=device)

    pi_c, c_len = sequence_logprobs(policy, c_x, c_y)
    pi_r, r_len = sequence_logprobs(policy, r_x, r_y)
    ref_c, _ = sequence_logprobs(ref_model, c_x, c_y)
    ref_r, _ = sequence_logprobs(ref_model, r_x, r_y)

    stats = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=beta, chosen_lens=c_len, rejected_lens=r_len)
    reply = generate_reply(
        policy,
        tok,
        [{"role": "user", "content": val_pairs[0]["prompt"]}],
        device=device,
        max_new_tokens=64,
    )
    policy.train()
    return (
        float(stats.loss.item()),
        float(stats.margin.item()),
        float(stats.accuracy.item()),
        float(stats.log_ratio_drift.item()),
        reply,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="StepZero Lesson 12: LoRA + DPO trainer")
    p.add_argument("--name", type=str, default="m4-dpo-lora-r8")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lora-rank", type=int, default=8, help="0 = full-weight fine-tuning")
    p.add_argument("--beta", type=float, default=0.1, help="DPO KL regularization strength")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device()
    tok = ByteChatTokenizer()

    train_pairs, val_pairs = build_preference_dataset(n_train=320, n_val=64, seed=args.seed)
    train_encoded = [encode_pair(tok, pair) for pair in train_pairs]
    val_encoded = [encode_pair(tok, pair) for pair in val_pairs]

    cfg = post_train_model_config(seq_len=256)
    ref_model = Transformer(cfg).to(device)

    t_start = time.perf_counter()
    warmup_reference_policy(ref_model, tok, train_pairs, cfg.seq_len, device, steps=50, seed=args.seed)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    policy = copy.deepcopy(ref_model).to(device)
    for param in policy.parameters():
        param.requires_grad_(True)

    base_params = sum(p.numel() for p in policy.parameters())
    if args.lora_rank > 0:
        trainable_params, base_params = apply_lora(policy, rank=args.lora_rank, alpha=2 * args.lora_rank)
    else:
        trainable_params = base_params
    trainable_pct = 100.0 * trainable_params / max(1, base_params)

    optimizer = torch.optim.AdamW(
        [param for param in policy.parameters() if param.requires_grad],
        lr=args.lr,
        weight_decay=0.0,
    )

    run_config = {
        "model": {
            "base_params": base_params,
            "trainable_params": trainable_params,
            "trainable_pct": round(trainable_pct, 2),
        },
        "dpo": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lora_rank": args.lora_rank,
            "beta": args.beta,
            "lr": args.lr,
            "seed": args.seed,
        },
    }
    tags = ["milestone-4", "dpo", f"lora-r{args.lora_rank}" if args.lora_rank > 0 else "full-ft"]

    with Monitor(
        name=args.name,
        config=run_config,
        runs_dir=args.runs_dir,
        tags=tags,
        run_type="dpo",
    ) as mon:
        def emit(msg: str) -> None:
            mon.log_text(msg)
            print(msg, flush=True)

        emit(
            f"device={device.type} | base={base_params / 1e6:.2f}M "
            f"| trainable={trainable_params:,} ({trainable_pct:.1f}%) "
            f"| lora_rank={args.lora_rank} | beta={args.beta} | lr={args.lr}"
        )

        total_tokens = 0
        for step in range(1, args.steps + 1):
            t0 = time.perf_counter()
            warmup = max(1, args.steps // 10)
            if step <= warmup:
                lr = args.lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, args.steps - warmup)
                lr = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            optimizer.param_groups[0]["lr"] = lr

            batch = rng.sample(train_encoded, k=min(args.batch_size, len(train_encoded)))
            c_x, c_y = pad_sft_batch([c for c, _ in batch], max_len=cfg.seq_len, device=device)
            r_x, r_y = pad_sft_batch([r for _, r in batch], max_len=cfg.seq_len, device=device)

            with torch.no_grad():
                ref_c, _ = sequence_logprobs(ref_model, c_x, c_y)
                ref_r, _ = sequence_logprobs(ref_model, r_x, r_y)

            optimizer.zero_grad(set_to_none=True)
            pi_c, c_len = sequence_logprobs(policy, c_x, c_y)
            pi_r, r_len = sequence_logprobs(policy, r_x, r_y)
            stats = dpo_loss(
                pi_c, pi_r, ref_c, ref_r, beta=args.beta, chosen_lens=c_len, rejected_lens=r_len
            )
            stats.loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                [param for param in policy.parameters() if param.requires_grad], 1.0
            ).item())
            optimizer.step()

            step_tokens = int(c_x.numel() + r_x.numel())
            total_tokens += step_tokens
            tok_per_sec = step_tokens / max(1e-6, time.perf_counter() - t0)

            metrics: dict[str, float] = {
                "loss": round(float(stats.loss.item()), 4),
                "reward_margin": round(float(stats.margin.item()), 4),
                "log_ratio_drift": round(float(stats.log_ratio_drift.item()), 4),
                "grad_norm": round(grad_norm, 4),
                "lr": lr,
                "tok_per_sec": round(tok_per_sec, 1),
            }

            if step == 1 or step % args.eval_every == 0 or step == args.steps:
                v_loss, v_margin, v_acc, v_drift, reply = evaluate_dpo(
                    policy, ref_model, tok, val_pairs, val_encoded, args.beta, cfg.seq_len, device
                )
                metrics["val_loss"] = round(v_loss, 4)
                metrics["pass_at_1"] = round(v_acc, 4)
                metrics["reward"] = round(v_acc, 4)

                ex = val_pairs[0]
                mon.log_sample(
                    step=step,
                    prompt=ex["prompt"],
                    completion=reply or "(empty)",
                    reward=round(v_acc, 3),
                    advantage=round(v_margin, 3),
                    turns=[
                        {"role": "user", "content": ex["prompt"], "masked": True},
                        {"role": "assistant", "content": reply or "(empty)", "masked": False},
                        {"role": "tool", "content": f"Preferred target: {ex['chosen']}", "masked": True},
                    ],
                    meta={
                        "lora_rank": args.lora_rank,
                        "beta": args.beta,
                        "margin": round(v_margin, 2),
                        "drift": round(v_drift, 3),
                        "pref_acc": f"{v_acc * 100:.0f}%",
                    },
                )
                emit(
                    f"step={step:03d}/{args.steps} | dpo_loss={metrics['loss']:.3f} "
                    f"| val_loss={v_loss:.3f} | margin={v_margin:+.2f} "
                    f"| pref_acc={v_acc * 100:5.1f}% | drift={v_drift:.3f}"
                )

            mon.log(step=step, tokens=total_tokens, metrics=metrics)

        if args.lora_rank > 0:
            # Verify LoRA merge preserves exact logits at inference time
            probe_x, _ = pad_sft_batch([val_encoded[0][0]], max_len=cfg.seq_len, device=device)
            policy.eval()
            with torch.no_grad():
                before, _ = policy(probe_x)
                merge_lora(policy)
                after, _ = policy(probe_x)
                max_diff = float((before - after).abs().max().item())
            emit(f"merged LoRA into base weights | max_logit_diff={max_diff:.2e}")

        emit(f"dpo complete | elapsed={time.perf_counter() - t_start:.1f}s")
        path = save_chat_model(policy, mon.run_dir, "", [p["prompt"] for p in val_pairs[:8]])
        emit(f"saved model -> {path}")


if __name__ == "__main__":
    main()
