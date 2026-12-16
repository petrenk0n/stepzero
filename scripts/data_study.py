"""Lesson 16: train the same small model on a clean corpus, a dirty one, and the dirty one
cleaned."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from lab.data import clean_corpus, make_dirty_corpus
from lab.model import ModelConfig, Transformer, pick_device
from lab.monitor import Monitor
from lab.optim import warmup_cosine
from scripts.train_m1 import autocast_ctx, decode_tokens, prepare_token_shard

VARIANTS = ("clean", "dirty", "cleaned")
PROMPT = "Once upon a time"


def main() -> None:
    p = argparse.ArgumentParser(description="StepZero Lesson 16: what dirty data costs")
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--variant", type=str, default="clean", choices=VARIANTS)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    args = p.parse_args()
    if args.name is None:
        args.name = f"m6-data-{args.variant}"

    import tiktoken

    torch.manual_seed(args.seed)
    device = pick_device()
    enc = tiktoken.get_encoding("gpt2")
    train_bin, val_bin = prepare_token_shard(args.data_dir, "tinystories", 15_000_000)
    train_tokens = np.memmap(train_bin, dtype=np.uint16, mode="r")[:8_000_000]
    val_tokens = np.memmap(val_bin, dtype=np.uint16, mode="r")[:250_000]

    # Stories in the shard are separated by GPT-2's end-of-text token.
    stories = [s.strip() for s in enc.decode(train_tokens.tolist()).split("<|endoftext|>")]
    clean = [s for s in stories if len(s) >= 200]

    made = removed = None
    if args.variant == "clean":
        docs = clean
    else:
        docs, made = make_dirty_corpus(clean, seed=args.seed)
        if args.variant == "cleaned":
            before = len(docs)
            docs, removed = clean_corpus(docs)

    ids: list[int] = []
    for tokens in enc.encode_ordinary_batch(docs):
        ids.extend(tokens)
        ids.append(enc.eot_token)
    train_ids = torch.tensor(np.array(ids, dtype=np.int64), device=device)
    val_ids = torch.tensor(val_tokens.astype(np.int64), device=device)

    cfg = ModelConfig(
        seq_len=args.seq_len, n_layers=4, d_model=256, n_heads=4, n_kv_heads=2, d_ff=704
    )
    model = Transformer(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1
    )

    # The same clean, held-out validation windows for every variant.
    n_val = min(64, (len(val_ids) - 1) // args.seq_len)
    val_x = torch.stack([val_ids[i * args.seq_len : (i + 1) * args.seq_len] for i in range(n_val)])
    val_y = torch.stack(
        [val_ids[i * args.seq_len + 1 : (i + 1) * args.seq_len + 1] for i in range(n_val)]
    )
    offsets = torch.arange(args.seq_len, device=device)
    seen_tokens = args.steps * args.batch_size * args.seq_len

    run_config = {
        "data": {
            "variant": args.variant,
            "documents": len(docs),
            "tokens": len(train_ids),
            "times_each_token_is_seen": round(seen_tokens / len(train_ids), 2),
        },
        "model": {"params": model.num_params(), "n_layers": cfg.n_layers, "d_model": cfg.d_model},
        "train": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
        },
    }

    with Monitor(
        name=args.name,
        config=run_config,
        runs_dir=args.runs_dir,
        tags=["milestone-6", "data", args.variant],
        run_type="pretrain",
    ) as mon:
        emit = mon.log_text
        emit(
            f"device={device.type} | variant={args.variant} | {len(docs):,} documents "
            f"| {len(train_ids) / 1e6:.2f}M tokens | params={model.num_params() / 1e6:.2f}M"
        )
        if made:
            emit("dirty corpus contains: " + ", ".join(f"{n:,} {kind}" for kind, n in made.items()))
        if removed is not None:
            emit(
                f"cleaning kept {len(docs):,} of {before:,} documents | removed: "
                + ", ".join(f"{n:,} {why}" for why, n in removed.most_common())
            )
        emit(
            f"training reads {seen_tokens / 1e6:.1f}M tokens, so each token in this corpus is seen "
            f"about {seen_tokens / len(train_ids):.1f} times | validation is clean held-out stories"
        )

        prompt_ids = torch.tensor([enc.encode_ordinary(PROMPT)], dtype=torch.long, device=device)
        total_tokens = 0
        t_start = time.perf_counter()
        val_loss = float("nan")

        for step in range(1, args.steps + 1):
            lr = args.lr * warmup_cosine(step, args.steps, warmup_div=20)
            optimizer.param_groups[0]["lr"] = lr

            last = len(train_ids) - args.seq_len - 1
            starts = torch.randint(0, last, (args.batch_size,), device=device)
            idx = starts[:, None] + offsets
            x, y = train_ids[idx], train_ids[idx + 1]

            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx(device):
                _, loss = model(x, targets=y)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()
            total_tokens += x.numel()

            metrics: dict[str, float] = {
                "loss": round(float(loss.item()), 4),
                "grad_norm": round(grad_norm, 4),
                "lr": lr,
            }
            if step == 1 or step % args.eval_every == 0 or step == args.steps:
                model.eval()
                with torch.no_grad(), autocast_ctx(device):
                    _, v = model(val_x, targets=val_y)
                    gen = model.generate(prompt_ids, max_new_tokens=60, temperature=0.8, top_p=0.9)
                model.train()
                val_loss = float(v.item())
                metrics |= {
                    "val_loss": round(val_loss, 4),
                    "tok_per_sec": round(total_tokens / (time.perf_counter() - t_start), 1),
                }
                mon.log_sample(
                    step=step,
                    prompt=PROMPT,
                    completion=decode_tokens(enc, gen[0, prompt_ids.size(1) :].tolist()),
                    meta={"variant": args.variant, "val_loss": round(val_loss, 3)},
                )
                emit(
                    f"step={step:04d}/{args.steps} | loss={metrics['loss']:.3f} "
                    f"| val={val_loss:.3f}"
                )
            mon.log(step=step, tokens=total_tokens, metrics=metrics)

        emit(
            f"done in {time.perf_counter() - t_start:.1f}s | variant={args.variant} "
            f"| train loss {metrics['loss']:.3f} | clean validation loss {val_loss:.3f}"
        )


if __name__ == "__main__":
    main()
