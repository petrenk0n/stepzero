"""Milestone 4 (Lesson 11): Supervised Fine-Tuning (SFT) with -100 loss masking."""

from __future__ import annotations

import argparse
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
    generate_reply,
    pad_sft_batch,
    post_train_model_config,
    save_chat_model,
)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_sft(
    model: Transformer,
    tok: ByteChatTokenizer,
    val_examples: list[dict],
    max_len: int,
    device: torch.device,
    n_gen: int = 16,
) -> tuple[float, float, list[dict]]:
    """Evaluate strictly on assistant tokens (always masked -100) + greedy exact match."""
    model.eval()
    encoded = [tok.encode_conversation(ex["turns"], mask_non_assistant=True) for ex in val_examples]
    losses: list[float] = []
    for i in range(0, len(encoded), 32):
        xs, ys = pad_sft_batch(encoded[i : i + 32], max_len=max_len, device=device)
        _, loss = model(xs, ys)
        assert loss is not None
        losses.append(float(loss.item()))

    exact = 0
    samples: list[dict] = []
    for ex in val_examples[:n_gen]:
        pred = generate_reply(model, tok, ex["eval_prefix"], device=device, max_new_tokens=32)
        ok = pred == ex["expected"]
        exact += int(ok)
        if len(samples) < 2:
            samples.append({"ex": ex, "pred": pred, "ok": ok})

    model.train()
    return sum(losses) / max(1, len(losses)), exact / max(1, min(n_gen, len(val_examples))), samples


def main() -> None:
    p = argparse.ArgumentParser(description="StepZero Lesson 11: SFT with -100 loss masking")
    p.add_argument("--name", type=str, default="m4-sft-masked")
    p.add_argument("--steps", type=int, default=280)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--no-mask-prompt", action="store_true", help="Compute loss on ALL tokens (ablation)")
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = p.parse_args()

    mask_prompt = not args.no_mask_prompt
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device()
    tok = ByteChatTokenizer()

    train_data, val_data = build_sft_dataset(n_train=960, n_val=96, seed=args.seed)
    train_encoded = [
        tok.encode_conversation(ex["turns"], mask_non_assistant=mask_prompt) for ex in train_data
    ]

    total_tgt = sum(len(y) for _, y in train_encoded)
    masked_tgt = sum(1 for _, y in train_encoded for t in y if t == -100)
    mask_frac = masked_tgt / max(1, total_tgt)

    cfg = post_train_model_config(seq_len=384)
    model = Transformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    run_config = {
        "model": {"params": model.num_params(), "n_layers": cfg.n_layers, "d_model": cfg.d_model},
        "sft": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "mask_prompt": mask_prompt,
            "mask_frac": round(mask_frac, 3),
            "n_train": len(train_data),
            "n_val": len(val_data),
            "seed": args.seed,
        },
    }
    tags = ["milestone-4", "sft", "masked" if mask_prompt else "unmasked"]

    with Monitor(
        name=args.name,
        config=run_config,
        runs_dir=args.runs_dir,
        tags=tags,
        run_type="sft",
    ) as mon:
        def emit(msg: str) -> None:
            mon.log_text(msg)
            print(msg, flush=True)

        emit(
            f"device={device.type} | params={model.num_params() / 1e6:.2f}M "
            f"| mask_prompt={mask_prompt} | masked_tokens={mask_frac * 100:.1f}% "
            f"| steps={args.steps} | lr={args.lr}"
        )

        total_tokens = 0
        t_start = time.perf_counter()

        for step in range(1, args.steps + 1):
            t0 = time.perf_counter()
            # Linear warmup + cosine decay
            warmup = max(1, args.steps // 10)
            if step <= warmup:
                lr = args.lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, args.steps - warmup)
                lr = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            optimizer.param_groups[0]["lr"] = lr

            batch = rng.sample(train_encoded, k=min(args.batch_size, len(train_encoded)))
            xs, ys = pad_sft_batch(batch, max_len=cfg.seq_len, device=device)

            optimizer.zero_grad(set_to_none=True)
            _, loss = model(xs, ys)
            assert loss is not None
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()

            step_tokens = int(xs.numel())
            total_tokens += step_tokens
            tok_per_sec = step_tokens / max(1e-6, time.perf_counter() - t0)

            metrics: dict[str, float] = {
                "loss": round(float(loss.item()), 4),
                "grad_norm": round(grad_norm, 4),
                "lr": lr,
                "mask_frac": round(mask_frac, 4),
                "tok_per_sec": round(tok_per_sec, 1),
            }

            if step == 1 or step % args.eval_every == 0 or step == args.steps:
                val_loss, acc, samples = evaluate_sft(model, tok, val_data, cfg.seq_len, device)
                metrics["val_loss"] = round(val_loss, 4)
                metrics["pass_at_1"] = round(acc, 4)

                sample = samples[0]
                ex = sample["ex"]
                rollout_turns = [
                    {
                        "role": t["role"],
                        "content": t["content"],
                        "masked": mask_prompt if t["role"] != "assistant" else False,
                        **({"tool_call": t["content"]} if t["role"] == "assistant" and t["content"].startswith("CALL ") else {}),
                    }
                    for t in ex["eval_prefix"]
                ]
                rollout_turns.append(
                    {
                        "role": "assistant",
                        "content": sample["pred"] or "(empty)",
                        "masked": False,
                    }
                )
                mon.log_sample(
                    step=step,
                    prompt=ex["turns"][1]["content"],
                    completion=sample["pred"] or "(empty)",
                    reward=1.0 if sample["ok"] else 0.0,
                    turns=rollout_turns,
                    meta={
                        "expected": ex["expected"],
                        "mask_prompt": mask_prompt,
                        "val_loss": round(val_loss, 3),
                    },
                )
                emit(
                    f"step={step:03d}/{args.steps} | loss={metrics['loss']:.3f} "
                    f"| val_loss(asst)={val_loss:.3f} | exact_match={acc * 100:5.1f}% "
                    f"| grad_norm={grad_norm:.2f} | tok/s={tok_per_sec:,.0f}"
                )

            mon.log(step=step, tokens=total_tokens, metrics=metrics)

        emit(f"sft complete | elapsed={time.perf_counter() - t_start:.1f}s")
        system = val_data[0]["turns"][0]["content"]
        examples = [ex["turns"][1]["content"] for ex in val_data[:3]]
        path = save_chat_model(model, mon.run_dir, system, examples, tools=True)
        emit(f"saved model -> {path}")


if __name__ == "__main__":
    main()
