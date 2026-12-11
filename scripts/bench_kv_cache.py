"""Benchmark prefill vs decode and cached vs uncached generation for Lesson 05."""

from __future__ import annotations

import argparse
import time

import torch

from lab.model import ModelConfig, Transformer
from scripts.train_m1 import PRESETS, autocast_ctx, pick_device


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def generate_uncached(model: Transformer, prompt_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """Naive greedy decoding without KV cache: recomputes all past tokens every step."""
    ids = prompt_ids
    for _ in range(max_new_tokens):
        logits, _ = model(ids)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark KVCache speedup and prefill vs decode")
    parser.add_argument("--preset", type=str, default="small", choices=list(PRESETS.keys()))
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--gen-tokens", type=int, default=96)
    args = parser.parse_args()

    p = PRESETS[args.preset]
    cfg = ModelConfig(
        seq_len=p["seq_len"],
        n_layers=p["n_layers"],
        d_model=p["d_model"],
        n_heads=p["n_heads"],
        n_kv_heads=p["n_kv_heads"],
        d_ff=p["d_ff"],
    )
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
    with autocast_ctx(device):
        out_naive = generate_uncached(model, prompt, args.gen_tokens)
    sync(device)
    naive_ms = (time.perf_counter() - t0) * 1000.0
    naive_tok_s = args.gen_tokens / (naive_ms / 1000.0)

    exact_match = bool(torch.equal(out_cached, out_naive))
    kv_bytes = 2 * cfg.n_layers * 1 * cfg.n_kv_heads * (args.prompt_len + args.gen_tokens) * cfg.head_dim * 2
    device_label = (
        torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else ("Apple Silicon (MPS)" if device.type == "mps" else "CPU")
    )

    print(f"Device:         {device_label} ({device.type})")
    print(f"Preset:         {args.preset} ({model.num_params() / 1e6:.2f}M params, {cfg.n_heads}Q/{cfg.n_kv_heads}KV)")
    print(f"Workload:       prompt={args.prompt_len} tok -> generate {args.gen_tokens} tok (greedy)")
    print(f"Prefill:        {prefill_ms:.1f} ms ({prefill_tok_s:,.0f} tok/s — compute-bound)")
    print(f"With KVCache:   {cached_ms:.1f} ms total ({decode_tok_s:,.0f} decode tok/s)")
    print(f"No KVCache:     {naive_ms:.1f} ms total ({naive_tok_s:,.0f} decode tok/s)")
    print(f"Speedup:        {naive_ms / max(1e-6, cached_ms):.2f}x faster with KVCache")
    print(f"KV cache size:  {kv_bytes / 1e6:.2f} MB (BF16, batch=1, seq={args.prompt_len + args.gen_tokens})")
    print(f"Exact match:    {'PASS (identical token IDs)' if exact_match else 'FAIL (mismatch!)'}")


if __name__ == "__main__":
    main()
