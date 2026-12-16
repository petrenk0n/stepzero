"""Generate from a saved model (runs/<id>/model.pt).

A pretrained model from scripts/train_m1.py continues the prompt. A chat model from the
post-training scripts treats the prompt as a user message and replies.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import tiktoken
import torch

from lab.model import load_model, pick_device
from lab.post_train import CHAT_VOCAB_SIZE, ByteChatTokenizer, chat_turns
from scripts.train_m1 import decode_tokens


def main() -> None:
    p = argparse.ArgumentParser(description="Generate text from a trained StepZero run")
    p.add_argument(
        "--run", type=str, required=True, help="Run id under --runs-dir, or a run folder"
    )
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
    device = pick_device()
    model = load_model(ckpt_path, device)

    if model.cfg.vocab_size == CHAT_VOCAB_SIZE:
        # A byte-level chat model from the post-training lessons. The prompt is a user message.
        meta_path = run_dir / "chat.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        tok = ByteChatTokenizer()
        limit = model.cfg.seq_len // 2
        if len(tok.encode_text(args.prompt)) > limit:
            raise SystemExit(f"Message is too long for this model ({limit} bytes at most)")
        t0 = time.perf_counter()
        turns = chat_turns(
            model, tok, str(meta.get("system", "")), args.prompt, device, bool(meta.get("tools"))
        )
        n_bytes = sum(len(tok.encode_text(t["content"])) for t in turns if t["role"] == "assistant")
        tok_per_sec = n_bytes / (time.perf_counter() - t0)
        if args.json:
            result = {"completion": turns[-1]["content"], "turns": turns}
            print(json.dumps(result | {"tokens": n_bytes, "tok_per_sec": tok_per_sec}))
        else:
            print("\n".join(f"{t['role']}: {t['content']}" for t in turns))
        return

    enc = tiktoken.get_encoding("gpt2")
    # scripts/train_instruct.py records the separator its model expects after a request
    hint_path = run_dir / "prompt.json"
    if hint_path.exists():
        suffix = str(json.loads(hint_path.read_text(encoding="utf-8")).get("suffix", ""))
        args.prompt = args.prompt.rstrip() + suffix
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
    completion = decode_tokens(enc, new_ids)
    tok_per_sec = len(new_ids) / (time.perf_counter() - t0)

    if args.json:
        result = {"completion": completion, "tokens": len(new_ids), "tok_per_sec": tok_per_sec}
        print(json.dumps(result))
    else:
        print(args.prompt + completion)


if __name__ == "__main__":
    main()
