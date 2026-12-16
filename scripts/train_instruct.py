"""Lesson 11: fine-tune the TinyStories model you pretrained so it writes a story about what
you ask.

Same SFT recipe as scripts/train_sft.py (-100 on the prompt, loss on the reply), applied to a
model that already knows English instead of a model trained from scratch.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch

from lab.model import ModelConfig, Transformer, load_model, pick_device, save_model
from lab.monitor import Monitor
from lab.optim import warmup_cosine
from scripts.train_m1 import PRESETS, autocast_ctx, decode_tokens, prepare_token_shard

TRAIN_TOPICS = [
    "dog", "cat", "bird", "ball", "tree", "car", "boat", "fish", "bear", "flower",
    "rabbit", "truck", "doll", "cake", "book", "hat", "duck", "horse", "box", "kite",
    "apple", "frog", "mouse", "star", "bike", "garden", "puppy", "train", "bug", "rock",
    "kitten", "bee", "squirrel", "owl", "fox", "elephant", "turtle", "sheep", "chicken", "spider",
    "teddy", "blanket", "shoe", "dress", "ring", "key", "cup", "spoon", "chair", "bed",
    "door", "window", "house", "castle", "park", "beach", "river", "lake", "mountain", "forest",
    "farm", "school", "store", "kitchen", "pond", "hill", "cave", "bridge", "road", "boat",
    "plane", "bus", "wagon", "sled", "swing", "slide", "sandbox", "puzzle", "drum", "bell",
    "banana", "carrot", "pie", "candy", "sandwich", "egg", "pumpkin", "orange", "pizza", "soup",
    "snowman", "rainbow", "cloud", "moon", "sun", "leaf", "stick", "shell", "feather", "nest",
    "king", "queen", "princess", "pirate", "fairy",
    "giant", "wizard", "doctor", "farmer", "teacher",
]
# Never used in a training prompt. Following the request for these is what was learned, not
# memorized.
HELD_OUT_TOPICS = [
    "dragon", "cow", "pig", "monkey", "robot", "balloon", "bunny", "butterfly", "lion", "cookie",
]


def instruction(topic: str) -> str:
    article = "an" if topic[0] in "aeiou" else "a"
    return f"Write a story about {article} {topic}.\n\n"


def mentions(text: str, topic: str) -> bool:
    return re.search(rf"\b{topic}(s|es|ies)?\b", text.lower()) is not None


def build_examples(
    stories: list[str],
    topics: list[str],
    enc,
    seq_len: int,
    limit: int,
) -> list[tuple[list[int], list[int]]]:
    """(input_ids, targets) pairs: the instruction is masked with -100, the story carries
    the loss."""
    out = []
    for story in stories:
        # Keep a story only when it is clearly about the topic: named in the opening and
        # again later.
        found = [
            t
            for t in topics
            if mentions(story[:160], t) and len(re.findall(rf"\b{t}", story.lower())) >= 3
        ]
        if not found:
            continue
        prompt = enc.encode_ordinary(instruction(found[0]))
        body = enc.encode_ordinary(story) + [enc.eot_token]
        seq = (prompt + body)[: seq_len + 1]
        targets = [-100] * (len(prompt) - 1) + seq[len(prompt) :]
        out.append((seq[:-1], targets))
        if len(out) >= limit:
            break
    return out


def pad_batch(examples: list[tuple[list[int], list[int]]], pad_id: int, device: torch.device):
    width = max(len(x) for x, _ in examples)
    xs = torch.full((len(examples), width), pad_id, dtype=torch.long, device=device)
    ys = torch.full((len(examples), width), -100, dtype=torch.long, device=device)
    for i, (x, y) in enumerate(examples):
        xs[i, : len(x)] = torch.tensor(x, device=device)
        ys[i, : len(y)] = torch.tensor(y, device=device)
    return xs, ys


@torch.no_grad()
def follows_request(
    model: Transformer,
    enc,
    topics: list[str],
    device: torch.device,
    per_topic: int = 4,
):
    """Share of sampled stories that mention the topic they were asked for, plus one example."""
    model.eval()
    hits, example = 0, ("", "")
    gen = torch.Generator(device="cpu").manual_seed(0)
    for topic in topics:
        prompt = torch.tensor([enc.encode_ordinary(instruction(topic))] * per_topic, device=device)
        torch.manual_seed(int(torch.randint(0, 2**31, (1,), generator=gen)))
        with autocast_ctx(device):
            out = model.generate(prompt, max_new_tokens=80, temperature=0.8, top_p=0.9)
        # The vocabulary is padded past GPT-2's 50,257 tokens, and an untrained model can emit
        # the padding.
        rows = [row[prompt.size(1) :].tolist() for row in out]
        texts = [decode_tokens(enc, row).split("<|endoftext|>")[0] for row in rows]
        hits += sum(mentions(t, topic) for t in texts)
        if topic == topics[0]:
            example = (instruction(topic), texts[0])
    model.train()
    return hits / (len(topics) * per_topic), example


def main() -> None:
    p = argparse.ArgumentParser(
        description="StepZero Lesson 11: instruction fine-tuning of a pretrained model"
    )
    p.add_argument("--name", type=str, default=None)
    p.add_argument(
        "--init-from",
        type=str,
        default="latest",
        help="Run id, 'latest', or 'scratch' for random weights",
    )
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Default 4e-4 from a pretrained model, 6e-4 from scratch",
    )
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    args = p.parse_args()

    import tiktoken

    scratch = args.init_from == "scratch"
    if args.name is None:
        args.name = "m4-instruct-scratch" if scratch else "m4-instruct-pretrained"
    lr = args.lr or (6e-4 if scratch else 4e-4)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device()
    enc = tiktoken.get_encoding("gpt2")

    if scratch:
        tiny = {k: v for k, v in PRESETS["tiny"].items() if k not in ("batch_size", "grad_accum")}
        model = Transformer(ModelConfig(**tiny)).to(device)
        source = "random weights (tiny preset)"
    else:
        # A run id, or the newest saved TinyStories pretraining run.
        run = args.runs_dir / args.init_from
        if args.init_from == "latest":
            for run in sorted(args.runs_dir.glob("*/"), reverse=True):
                cfg_path = run / "config.json"
                if not ((run / "model.pt").exists() and cfg_path.exists()):
                    continue
                run_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if run_cfg.get("train", {}).get("dataset") == "tinystories":
                    break
            else:
                raise SystemExit(
                    "No pretrained TinyStories model found under runs/. Train one first:\n"
                    "  PYTHONPATH=. python scripts/train_m1.py --preset tiny --dataset tinystories"
                    " --steps 700"
                )
        if not (run / "model.pt").exists():
            raise SystemExit(f"No saved model at {run / 'model.pt'}")
        model = load_model(run / "model.pt", device)
        source = f"pretrained run {run.name}"
    model.train()
    seq_len = min(args.seq_len, model.cfg.seq_len)

    train_bin, val_bin = prepare_token_shard(args.data_dir, "tinystories", 15_000_000)

    def load(path: Path, n: int) -> list[str]:
        tokens = np.memmap(path, dtype=np.uint16, mode="r")[:n].tolist()
        return [s.strip() for s in enc.decode(tokens).split("<|endoftext|>")]

    train_stories, val_stories = load(train_bin, 4_000_000), load(val_bin, 1_000_000)
    train = build_examples(train_stories, TRAIN_TOPICS, enc, seq_len, limit=6000)
    val = build_examples(val_stories, HELD_OUT_TOPICS, enc, seq_len, limit=64)
    val_x, val_y = pad_batch(val, enc.eot_token, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    run_config = {
        "model": {"params_m": round(model.num_params() / 1e6, 2), "init_from": source},
        "sft": {"steps": args.steps, "batch_size": args.batch_size, "lr": lr, "seed": args.seed},
        "data": {
            "train_examples": len(train),
            "val_examples": len(val),
            "train_topics": len(TRAIN_TOPICS),
            "held_out_topics": HELD_OUT_TOPICS,
        },
    }

    with Monitor(
        name=args.name,
        config=run_config,
        runs_dir=args.runs_dir,
        tags=["milestone-4", "sft", "instruct", "scratch" if scratch else "pretrained"],
        run_type="sft",
    ) as mon:
        emit = mon.log_text
        emit(
            f"device={device.type} | starting from {source} "
            f"| params={model.num_params() / 1e6:.2f}M | lr={lr:g}"
        )
        emit(
            f"{len(train):,} training examples on {len(TRAIN_TOPICS)} topics | "
            f"evaluated on {len(HELD_OUT_TOPICS)} topics that never appear in a training prompt"
        )

        def evaluate(step: int, metrics: dict[str, float]) -> None:
            model.eval()
            with torch.no_grad(), autocast_ctx(device):
                _, v = model(val_x, targets=val_y)
            rate, (prompt, story) = follows_request(model, enc, HELD_OUT_TOPICS, device)
            seen, _ = follows_request(model, enc, TRAIN_TOPICS[:10], device)
            metrics |= {
                "val_loss": round(float(v.item()), 4),
                "follows_request": round(rate, 4),
                "follows_seen_topic": round(seen, 4),
            }
            meta = {"follows_request": round(rate, 3)}
            mon.log_sample(step=step, prompt=prompt, completion=story, meta=meta)
            emit(
                f"step={step:03d}/{args.steps} | val_loss={metrics['val_loss']:.3f} | on topic: "
                f"{seen * 100:5.1f}% for trained topics, {rate * 100:5.1f}% for new topics"
            )

        start: dict[str, float] = {}
        evaluate(0, start)
        mon.log(step=0, tokens=0, metrics=start)

        total_tokens = 0
        t_start = time.perf_counter()
        for step in range(1, args.steps + 1):
            optimizer.param_groups[0]["lr"] = lr * warmup_cosine(step, args.steps)

            xs, ys = pad_batch(rng.sample(train, k=args.batch_size), enc.eot_token, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx(device):
                _, loss = model(xs, targets=ys)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()
            total_tokens += xs.numel()

            metrics: dict[str, float] = {
                "loss": round(float(loss.item()), 4),
                "grad_norm": round(grad_norm, 4),
            }
            if step % args.eval_every == 0 or step == args.steps:
                evaluate(step, metrics)
            mon.log(step=step, tokens=total_tokens, metrics=metrics)

        emit(f"instruction tuning complete | elapsed={time.perf_counter() - t_start:.1f}s")
        path = mon.run_dir / "model.pt"
        save_model(model, path)
        # scripts/generate.py adds the blank line the model was trained to expect after a request.
        example = instruction(HELD_OUT_TOPICS[0]).strip()
        (mon.run_dir / "prompt.json").write_text(
            json.dumps({"suffix": "\n\n", "example": example}), encoding="utf-8"
        )
        emit(f"saved model -> {path} | try it with: {example}")


if __name__ == "__main__":
    main()
