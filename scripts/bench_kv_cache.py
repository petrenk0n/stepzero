"""Benchmark prefill vs decode and cached vs uncached generation for Lesson 05."""

from __future__ import annotations

import argparse
import time

import torch

from lab.model import ModelConfig, Transformer, device_name, pick_device
from scripts.train_m1 import PRESETS, autocast_ctx


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark KVCache speedup and prefill vs decode")
    parser.add_argument("--preset", type=str, default="small", choices=list(PRESETS.keys()))
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--gen-tokens", type=int, default=96)
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    cfg = ModelConfig(**{k: v for k, v in preset.items() if k not in ("batch_size", "grad_accum")})
    device = pick_device()
    torch.manual_seed(42)
    model = Transformer(cfg).to(device).eval()

    prompt = torch.randint(0, cfg.vocab_size, (1, args.prompt_len), device=device)

    # Warmup kernels
    with autocast_ctx(device):
        _ = model.generate(prompt, max_new_tokens=8, temperature=0.0)
    sync(device)

    # 1. Measure prefill (parallel over all prompt tokens)
    t0 = time.perf_counter()
    with autocast_ctx(device):
        _ = model(prompt)
    sync(device)
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    prefill_tok_s = args.prompt_len / (prefill_ms / 1000.0)

    # 2. Cached greedy generation (using KVCache)
    t0 = time.perf_counter()
    with autocast_ctx(device):
        out_cached = model.generate(prompt, max_new_tokens=args.gen_tokens, temperature=0.0)
    sync(device)
    cached_ms = (time.perf_counter() - t0) * 1000.0
    decode_tok_s = args.gen_tokens / max(1e-6, (cached_ms - prefill_ms) / 1000.0)

    # 3. Uncached greedy generation (recomputes full prefix every token)
    t0 = time.perf_counter()
    out_naive = prompt
    with torch.inference_mode(), autocast_ctx(device):
        for _ in range(args.gen_tokens):
            logits, _ = model(out_naive)
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            out_naive = torch.cat([out_naive, next_id], dim=1)
    sync(device)
    naive_ms = (time.perf_counter() - t0) * 1000.0
    naive_tok_s = args.gen_tokens / (naive_ms / 1000.0)

    exact_match = bool(torch.equal(out_cached, out_naive))
    seq = args.prompt_len + args.gen_tokens
    kv_bytes = 2 * cfg.n_layers * 1 * cfg.n_kv_heads * seq * cfg.head_dim * 2

    print(f"Device:         {device_name(device)} ({device.type})")
    print(
        f"Preset:         {args.preset} ({model.num_params() / 1e6:.2f}M params, "
        f"{cfg.n_heads}Q/{cfg.n_kv_heads}KV)"
    )
    print(
        f"Workload:       prompt={args.prompt_len} tok -> generate {args.gen_tokens} tok (greedy)"
    )
    print(f"Prefill:        {prefill_ms:.1f} ms ({prefill_tok_s:,.0f} tok/s — compute-bound)")
    print(f"With KVCache:   {cached_ms:.1f} ms total ({decode_tok_s:,.0f} decode tok/s)")
    print(f"No KVCache:     {naive_ms:.1f} ms total ({naive_tok_s:,.0f} decode tok/s)")
    print(f"Speedup:        {naive_ms / cached_ms:.2f}x faster with KVCache")
    print(f"KV cache size:  {kv_bytes / 1e6:.2f} MB (BF16, batch=1, seq={seq})")
    print(f"Exact match:    {'PASS (identical token IDs)' if exact_match else 'FAIL (mismatch!)'}")


if __name__ == "__main__":
    main()
