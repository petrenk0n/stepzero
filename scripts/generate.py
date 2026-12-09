"""Generate text from a model saved by scripts/train_m1.py (runs/<id>/model.pt)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import tiktoken
import torch

from lab.model import load_model


def main() -> None:
    p = argparse.ArgumentParser(description="Generate text from a trained StepZero run")
    p.add_argument("--run", type=str, required=True, help="Run id under --runs-dir, or a run folder")
    p.add_argument("--prompt", type=str, default="Once upon a time")
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--json", action="store_true", help="Print one JSON object instead of text")
    args = p.parse_args()

    run_dir = Path(args.run) if Path(args.run).is_dir() else args.runs_dir / args.run
    ckpt_path = run_dir / "model.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"No saved model at {ckpt_path}. Train with scripts/train_m1.py first.")

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = load_model(ckpt_path, device)

    enc = tiktoken.get_encoding("gpt2")
    ids = enc.encode_ordinary(args.prompt) or [enc.eot_token]
    ids = ids[-(model.cfg.seq_len - 1) :]
    prompt_ids = torch.tensor([ids], dtype=torch.long, device=device)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
    new_ids = out[0, prompt_ids.size(1) :].tolist()
    if enc.eot_token in new_ids:
        new_ids = new_ids[: new_ids.index(enc.eot_token)]
    completion = enc.decode(new_ids)
    tok_per_sec = len(new_ids) / max(1e-6, time.perf_counter() - t0)

    if args.json:
        print(json.dumps({"completion": completion, "tokens": len(new_ids), "tok_per_sec": tok_per_sec}))
    else:
        print(args.prompt + completion)


if __name__ == "__main__":
    main()
