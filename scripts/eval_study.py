"""Lesson 15: train one small model, then score it six ways and see how far the numbers move."""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import torch

from lab.evals import SYSTEM, build_arithmetic_splits, conversation, grade, wilson_interval
from lab.model import Transformer
from lab.monitor import Monitor
from lab.post_train import ByteChatTokenizer, pad_sft_batch, post_train_model_config, save_chat_model
from scripts.train_sft import pick_device

SMALL_N = 20


def main() -> None:
    p = argparse.ArgumentParser(description="StepZero Lesson 15: how much an eval score can move")
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--leak", action="store_true", help="Put the public test set in the training data")
    p.add_argument("--leak-copies", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42, help="Model init and batch order. The data split is fixed.")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = p.parse_args()
    if args.name is None:
        args.name = "m5-eval-leaked" if args.leak else f"m5-eval-seed{args.seed}"

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device()
    tok = ByteChatTokenizer()
    train, public, fresh = build_arithmetic_splits()
    train_items = train + public * args.leak_copies if args.leak else train
    encoded = [tok.encode_conversation(conversation(it), mask_non_assistant=True) for it in train_items]
    fresh_encoded = [tok.encode_conversation(conversation(it), mask_non_assistant=True) for it in fresh[:256]]

    cfg = post_train_model_config(seq_len=96)
    model = Transformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    run_config = {
        "model": {"params": model.num_params(), "n_layers": cfg.n_layers, "d_model": cfg.d_model},
        "eval_study": {
            "steps": args.steps,
            "lr": args.lr,
            "seed": args.seed,
            "leak": args.leak,
            "n_train": len(train),
            "n_public": len(public),
            "n_fresh": len(fresh),
        },
    }

    with Monitor(
        name=args.name,
        config=run_config,
        runs_dir=args.runs_dir,
        tags=["milestone-5", "eval", "leaked" if args.leak else "clean"],
        run_type="sft",
    ) as mon:
        def emit(msg: str) -> None:
            mon.log_text(msg)
            print(msg, flush=True)

        emit(
            f"device={device.type} | params={model.num_params() / 1e6:.2f}M | train={len(train)} questions"
            + (f" + the {len(public)} public test questions x{args.leak_copies}" if args.leak else "")
            + f" | public test={len(public)} | fresh test={len(fresh)} | seed={args.seed}"
        )

        total_tokens = 0
        t_start = time.perf_counter()
        for step in range(1, args.steps + 1):
            warmup = max(1, args.steps // 10)
            progress = (step - warmup) / max(1, args.steps - warmup)
            lr = args.lr * (step / warmup if step <= warmup else 0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
            optimizer.param_groups[0]["lr"] = lr

            xs, ys = pad_sft_batch(rng.sample(encoded, k=args.batch_size), max_len=cfg.seq_len, device=device)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(xs, ys)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()
            total_tokens += int(xs.numel())

            metrics: dict[str, float] = {"loss": round(float(loss.item()), 4), "grad_norm": round(grad_norm, 4), "lr": lr}
            if step == 1 or step % args.eval_every == 0 or step == args.steps:
                model.eval()
                with torch.no_grad():
                    _, val_loss = model(*pad_sft_batch(fresh_encoded, max_len=cfg.seq_len, device=device))
                model.train()
                fresh_ok, fresh_text = grade(model, tok, fresh)
                public_ok, _ = grade(model, tok, public)
                metrics |= {
                    "val_loss": round(float(val_loss.item()), 4),
                    "fresh_acc": round(sum(fresh_ok) / len(fresh), 4),
                    "small_sample_acc": round(sum(fresh_ok[:SMALL_N]) / SMALL_N, 4),
                    "public_acc": round(sum(public_ok) / len(public), 4),
                }
                i = step // args.eval_every % len(fresh)
                mon.log_sample(
                    step=step,
                    prompt=fresh[i]["question"],
                    completion=fresh_text[i] or "(empty)",
                    reward=1.0 if fresh_ok[i] else 0.0,
                    meta={"expected": fresh[i]["expected"], "fresh_acc": metrics["fresh_acc"]},
                )
                emit(
                    f"step={step:04d}/{args.steps} | loss={metrics['loss']:.3f} | fresh({len(fresh)})="
                    f"{metrics['fresh_acc'] * 100:5.1f}% | first {SMALL_N}={metrics['small_sample_acc'] * 100:5.1f}% "
                    f"| public({len(public)})={metrics['public_acc'] * 100:5.1f}%"
                )
            mon.log(step=step, tokens=total_tokens, metrics=metrics)

        sampled_ok, _ = grade(model, tok, fresh, temperature=1.0)
        best8_ok, _ = grade(model, tok, fresh, temperature=1.0, attempts=8)
        reworded_ok, _ = grade(model, tok, fresh, reworded=True)
        rows = [
            (f"fresh test, {len(fresh)} questions, greedy", fresh_ok),
            (f"fresh test, first {SMALL_N} questions only", fresh_ok[:SMALL_N]),
            (f"public test, {len(public)} questions" + (" (LEAKED into training)" if args.leak else ""), public_ok),
            ("fresh test, one sample at temperature 1", sampled_ok),
            ("fresh test, best of 8 samples", best8_ok),
            ("fresh test, questions reworded", reworded_ok),
        ]
        emit(f"eval study complete | elapsed={time.perf_counter() - t_start:.1f}s")
        emit(f"{'how the same model was scored':<46} {'score':>7}   95% interval")
        for label, ok in rows:
            lo, hi = wilson_interval(sum(ok), len(ok))
            emit(f"{label:<46} {sum(ok) / len(ok) * 100:6.1f}%   {lo * 100:5.1f}% to {hi * 100:5.1f}%")
        examples = [conversation(it)[1]["content"] for it in fresh[:4]]
        path = save_chat_model(model, mon.run_dir, SYSTEM, examples)
        emit(f"saved model -> {path}")


if __name__ == "__main__":
    main()
