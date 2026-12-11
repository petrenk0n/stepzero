"""Lesson 02: train a BPE tokenizer, then train the same small model on its tokens."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from lab.model import ModelConfig, Transformer
from lab.monitor import Monitor
from lab.tokenizer import BPETokenizer, train_bpe
from scripts.train_m1 import autocast_ctx, pick_device, prepare_token_shard

PROMPT = "Once upon a time"


def load_text(data_dir: Path, train_tokens: int, val_tokens: int) -> tuple[str, str]:
    """TinyStories as plain text, recovered from the GPT-2 token shard Lesson 00 downloads."""
    import tiktoken

    train_bin, val_bin = prepare_token_shard(data_dir, "tinystories", 15_000_000)
    enc = tiktoken.get_encoding("gpt2")
    train = np.memmap(train_bin, dtype=np.uint16, mode="r")[:train_tokens]
    val = np.memmap(val_bin, dtype=np.uint16, mode="r")[:val_tokens]
    # The shard marks story boundaries with GPT-2's end-of-text token. Decoded, that is the
    # 13 characters "<|endoftext|>", which BPE would happily merge into tokens. Use a blank line.
    return tuple(
        enc.decode(ids.tolist()).replace("<|endoftext|>", "\n\n") for ids in (train, val)
    )


def main() -> None:
    p = argparse.ArgumentParser(description="StepZero Lesson 02: tokenizers compared in bits per byte")
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--vocab-size", type=int, default=1024, help="256 means raw bytes, no merges")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=256, help="context length in tokens")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    args = p.parse_args()
    if args.name is None:
        args.name = f"m1-tok-{args.vocab_size}"

    torch.manual_seed(args.seed)
    device = pick_device()
    train_text, val_text = load_text(args.data_dir, train_tokens=6_000_000, val_tokens=250_000)

    t0 = time.perf_counter()
    merges = train_bpe(train_text[:2_000_000], args.vocab_size)
    bpe_seconds = time.perf_counter() - t0
    tok = BPETokenizer(merges)
    train_ids = torch.tensor(tok.encode(train_text), dtype=torch.int16, device=device)
    val_ids = torch.tensor(tok.encode(val_text), dtype=torch.int16, device=device)
    bytes_per_token = len(val_text.encode("utf-8")) / len(val_ids)

    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        seq_len=args.seq_len,
        n_layers=4,
        d_model=256,
        n_heads=4,
        n_kv_heads=2,
        d_ff=704,
    )
    model = Transformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    emb_params = cfg.vocab_size * cfg.d_model

    # The same validation windows every time, so curves from different steps are comparable.
    n_val = min(32, (len(val_ids) - 1) // args.seq_len)
    val_x = torch.stack([val_ids[i * args.seq_len : (i + 1) * args.seq_len] for i in range(n_val)]).long()
    val_y = torch.stack(
        [val_ids[i * args.seq_len + 1 : (i + 1) * args.seq_len + 1] for i in range(n_val)]
    ).long()
    offsets = torch.arange(args.seq_len, device=device)

    run_config = {
        "tokenizer": {
            "vocab_size": tok.vocab_size,
            "merges": len(merges),
            "bytes_per_token": round(bytes_per_token, 3),
            "context_bytes": round(args.seq_len * bytes_per_token),
        },
        "model": {
            "params": model.num_params(),
            "embedding_params": emb_params,
            "n_layers": cfg.n_layers,
            "d_model": cfg.d_model,
            "seq_len": cfg.seq_len,
        },
        "train": {"steps": args.steps, "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed},
    }

    with Monitor(
        name=args.name,
        config=run_config,
        runs_dir=args.runs_dir,
        tags=["milestone-1", "tokenizer", f"vocab-{tok.vocab_size}"],
        run_type="pretrain",
    ) as mon:
        def emit(msg: str) -> None:
            mon.log_text(msg)
            print(msg, flush=True)

        emit(
            f"device={device.type} | vocab={tok.vocab_size} ({len(merges)} merges, learned in "
            f"{bpe_seconds:.1f}s) | {bytes_per_token:.2f} bytes/token "
            f"| context={args.seq_len} tokens = {args.seq_len * bytes_per_token:.0f} bytes"
        )
        emit(
            f"params={model.num_params() / 1e6:.2f}M, of which the embedding table is "
            f"{emb_params / 1e6:.2f}M | train text {len(train_text) / 1e6:.1f}M chars "
            f"-> {len(train_ids) / 1e6:.2f}M tokens"
        )
        if merges:
            first = ", ".join(repr(tok.token_text(256 + i)) for i in range(min(12, len(merges))))
            longest = sorted(range(256, tok.vocab_size), key=lambda i: -len(tok.vocab[i]))[:8]
            emit(f"first merges: {first}")
            emit(f"longest tokens: {', '.join(repr(tok.token_text(i)) for i in longest)}")

        prompt_ids = torch.tensor([tok.encode(PROMPT)], dtype=torch.long, device=device)
        sample_tokens = min(args.seq_len - prompt_ids.size(1), int(240 / bytes_per_token))
        total_tokens = 0
        t_start = time.perf_counter()

        for step in range(1, args.steps + 1):
            warmup = max(1, args.steps // 20)
            progress = (step - warmup) / max(1, args.steps - warmup)
            lr = args.lr * (step / warmup if step <= warmup else 0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
            optimizer.param_groups[0]["lr"] = lr

            starts = torch.randint(0, len(train_ids) - args.seq_len - 1, (args.batch_size,), device=device)
            idx = starts[:, None] + offsets
            x, y = train_ids[idx].long(), train_ids[idx + 1].long()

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
                    _, val_loss = model(val_x, targets=val_y)
                    gen = model.generate(prompt_ids, max_new_tokens=sample_tokens, temperature=0.8, top_p=0.9)
                model.train()
                val_loss = float(val_loss.item())
                bpb = val_loss / (math.log(2) * bytes_per_token)
                elapsed = time.perf_counter() - t_start
                metrics |= {
                    "val_loss": round(val_loss, 4),
                    "bits_per_byte": round(bpb, 4),
                    "tok_per_sec": round(total_tokens / elapsed, 1),
                }
                mon.log_sample(
                    step=step,
                    prompt=PROMPT,
                    completion=tok.decode(gen[0, prompt_ids.size(1) :].tolist()),
                    meta={"vocab_size": tok.vocab_size, "bits_per_byte": round(bpb, 3)},
                )
                emit(
                    f"step={step:04d}/{args.steps} | loss={metrics['loss']:.3f} nats/token "
                    f"| val={val_loss:.3f} nats/token | {bpb:.3f} bits/byte"
                )
            mon.log(step=step, tokens=total_tokens, metrics=metrics)

        elapsed = time.perf_counter() - t_start
        emit(
            f"done in {elapsed:.1f}s | read {total_tokens * bytes_per_token / 1e6:.1f}M bytes of text "
            f"| final {bpb:.3f} bits/byte at {val_loss:.3f} nats/token"
        )


if __name__ == "__main__":
    main()
