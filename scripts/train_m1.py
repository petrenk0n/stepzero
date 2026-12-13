"""Milestone 1: Train our scratch modern Transformer with live StepZero Monitor logging."""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from lab.model import ModelConfig, Transformer, save_model
from lab.monitor import Monitor
from lab.optim import build_optimizers

PRESETS: dict[str, dict[str, int]] = {
    # ~28.8M params: laptops, Apple Silicon MPS, 8-16 GB GPUs
    "tiny": dict(n_layers=6, d_model=384, n_heads=6, n_kv_heads=2, d_ff=1024, seq_len=512, batch_size=8, grad_accum=4),
    # ~114M params: RTX 3090 / 4090 / 5090 (24-32 GB VRAM)
    "small": dict(n_layers=12, d_model=768, n_heads=12, n_kv_heads=4, d_ff=2048, seq_len=1024, batch_size=16, grad_accum=4),
    # ~277M params: 32-80 GB GPUs (RTX 5090 / A100 / H100)
    "medium": dict(n_layers=20, d_model=1024, n_heads=16, n_kv_heads=4, d_ff=2816, seq_len=1024, batch_size=8, grad_accum=8),
}


def load_cached_peak_tflops(runs_dir: Path, device_name: str) -> float | None:
    path = runs_dir / ".gpu_peak_tflops.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("device") == device_name and float(data.get("tflops", 0)) > 0:
            return float(data["tflops"])
    except Exception:
        return None
    return None


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_lr_mult(step: int, total_steps: int, warmup_steps: int, schedule: str) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    if schedule == "wsd":
        decay_steps = max(1, int(0.2 * total_steps))
        stable_end = total_steps - decay_steps
        if step < stable_end:
            return 1.0
        progress = (step - stable_end) / decay_steps
        return max(0.05, 1.0 - 0.95 * progress)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def prepare_token_shard(data_dir: Path, dataset: str, max_tokens: int) -> tuple[Path, Path]:
    """Download & tokenize a clean uint16 shard once (cached in data/)."""
    import tiktoken

    data_dir.mkdir(parents=True, exist_ok=True)
    train_bin = data_dir / f"{dataset}_train.bin"
    val_bin = data_dir / f"{dataset}_val.bin"
    if train_bin.exists() and val_bin.exists():
        return train_bin, val_bin

    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]

    tokens: list[int] = []
    if dataset == "fineweb-edu":
        from datasets import load_dataset

        ds = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
        )
        for row in ds:
            tokens.extend(enc.encode_ordinary(row["text"]))
            tokens.append(eot)
            if len(tokens) >= max_tokens:
                break
    elif dataset == "tinystories":
        from datasets import load_dataset

        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        for row in ds:
            tokens.extend(enc.encode_ordinary(row["text"]))
            tokens.append(eot)
            if len(tokens) >= max_tokens:
                break
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    arr = np.array(tokens[:max_tokens], dtype=np.uint16)
    val_size = min(1_000_000, max(65_536, len(arr) // 20))
    arr[:-val_size].tofile(train_bin)
    arr[-val_size:].tofile(val_bin)
    return train_bin, val_bin


class MemmapLoader:
    def __init__(self, path: Path, batch_size: int, seq_len: int) -> None:
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.pos = 0

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.batch_size * self.seq_len
        if self.pos + n + 1 >= len(self.data):
            self.pos = 0
        chunk = torch.from_numpy(self.data[self.pos : self.pos + n + 1].astype(np.int64))
        self.pos += n
        non_blocking = device.type == "cuda"
        x = chunk[:-1].view(self.batch_size, self.seq_len).to(device, non_blocking=non_blocking)
        y = chunk[1:].view(self.batch_size, self.seq_len).to(device, non_blocking=non_blocking)
        return x, y


def uses_bf16(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_bf16_supported()


def autocast_ctx(device: torch.device):
    """BF16 where the GPU has it, FP32 everywhere else. Never FP16.

    FP16 needs a GradScaler to train and this trainer has none. Without one, Muon diverges
    after a few hundred steps and AdamW ends at a clearly worse loss (measured on CUDA with
    FP16 forced), so Apple Silicon and older NVIDIA GPUs train in FP32.
    """
    if uses_bf16(device):
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def eval_val_loss(
    model: Transformer,
    val_loader: MemmapLoader,
    device: torch.device,
    batches: int = 16,
) -> float:
    model.eval()
    val_loader.pos = 0
    losses = []
    for _ in range(batches):
        x, y = val_loader.next_batch(device)
        with autocast_ctx(device):
            _, loss = model(x, targets=y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    p = argparse.ArgumentParser(description="StepZero Milestone 1 scratch Transformer trainer")
    p.add_argument("--preset", type=str, default="small", choices=list(PRESETS.keys()))
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--dataset", type=str, default="fineweb-edu", choices=["fineweb-edu", "tinystories"])
    p.add_argument("--shard-tokens", type=int, default=15_000_000)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--n-layers", type=int, default=None)
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--n-heads", type=int, default=None)
    p.add_argument("--n-kv-heads", type=int, default=None)
    p.add_argument("--d-ff", type=int, default=None)
    p.add_argument("--qk-norm", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--n-experts", type=int, default=1)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--d-ff-expert", type=int, default=None)
    p.add_argument("--aux-loss-coef", type=float, default=0.01)
    p.add_argument("--attn-type", type=str, default="gqa", choices=["gqa", "mla"])
    p.add_argument("--kv-lora-rank", type=int, default=128)
    p.add_argument("--local-window", type=int, default=0, help="Local layers see only this many tokens (0 = all global)")
    p.add_argument("--global-every", type=int, default=3, help="With --local-window, every Nth layer stays global")
    p.add_argument("--n-loops", type=int, default=1, help="Run the middle blocks this many times with shared weights")
    p.add_argument("--n-streams", type=int, default=1, help="Number of residual streams")
    p.add_argument("--optim", type=str, default="adamw", choices=["adamw", "muon"])
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--schedule", type=str, default="wsd", choices=["wsd", "cosine"])
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--peak-tflops",
        type=float,
        default=None,
        help="Measured peak TFLOPS for MFU (auto-loaded from runs/.gpu_peak_tflops.json after bench_gpu.py)",
    )
    p.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save the trained weights to runs/<id>/model.pt for scripts/generate.py",
    )
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--wandb-project", type=str, default=None)
    args = p.parse_args()

    preset = PRESETS[args.preset]
    for field, val in preset.items():
        if getattr(args, field) is None:
            setattr(args, field, val)
    if args.name is None:
        args.name = f"m1-{args.preset}-{args.optim}"

    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    device = pick_device()

    cfg = ModelConfig(
        seq_len=args.seq_len,
        n_layers=args.n_layers,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        qk_norm=args.qk_norm,
        n_experts=args.n_experts,
        top_k=args.top_k,
        d_ff_expert=args.d_ff_expert,
        aux_loss_coef=args.aux_loss_coef,
        attn_type=args.attn_type,
        kv_lora_rank=args.kv_lora_rank,
        local_window=args.local_window,
        global_every=args.global_every,
        n_loops=args.n_loops,
        n_streams=args.n_streams,
    )
    raw_model = Transformer(cfg).to(device)
    n_params = raw_model.num_params()
    n_active_params = raw_model.active_params()
    flops_per_tok = raw_model.flops_per_token(args.seq_len)
    batch_tokens = args.batch_size * args.grad_accum * args.seq_len
    use_compile = bool(args.compile and device.type == "cuda" and cfg.n_experts == 1)

    run_config = {
        "model": {
            **asdict(cfg),
            "params_m": round(n_params / 1e6, 2),
            "active_params_m": round(n_active_params / 1e6, 2),
            "preset": args.preset,
            "layer_applications": len(cfg.layer_schedule),
        },
        "optim": {
            "name": args.optim,
            "lr": args.lr,
            "muon_lr": args.muon_lr if args.optim == "muon" else None,
            "schedule": args.schedule,
            "grad_clip": args.grad_clip,
        },
        "train": {
            "dataset": args.dataset,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "batch_tokens": batch_tokens,
            "dtype": "bfloat16" if uses_bf16(device) else "float32",
            "compile": use_compile,
        },
    }

    newer_arch = cfg.local_window > 0 or cfg.n_loops > 1 or cfg.n_streams > 1
    milestone = "milestone-6" if newer_arch else "milestone-2" if (cfg.n_experts > 1 or cfg.attn_type == "mla") else "milestone-1"
    tags = [milestone, args.preset, args.optim, args.dataset]
    if cfg.local_window > 0:
        tags.append(f"local-{cfg.local_window}")
    if cfg.n_loops > 1:
        tags.append(f"loops-{cfg.n_loops}")
    if cfg.n_streams > 1:
        tags.append(f"streams-{cfg.n_streams}")
    if cfg.n_experts > 1:
        tags.append(f"moe-{cfg.n_experts}e-k{cfg.top_k}")
    if cfg.attn_type == "mla":
        tags.append("mla")
    if args.qk_norm:
        tags.append("qk-norm")

    with Monitor(
        name=args.name,
        config=run_config,
        runs_dir=args.runs_dir,
        tags=tags,
        run_type="pretrain",
        wandb_project=args.wandb_project,
    ) as mon:
        def emit(msg: str) -> None:
            mon.log_text(msg)
            print(msg, flush=True)

        gpu_name = (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else ("Apple Silicon (MPS)" if device.type == "mps" else "CPU")
        )
        peak_tflops = args.peak_tflops or load_cached_peak_tflops(args.runs_dir, gpu_name)
        emit(
            f"device={gpu_name} | params={n_params / 1e6:.2f}M"
            + (f" (active={n_active_params / 1e6:.2f}M)" if n_active_params != n_params else "")
            + f" | attn={cfg.attn_type} | batch_tokens={batch_tokens:,}"
            + (
                f" | peak={peak_tflops:.1f} TFLOPS"
                if peak_tflops
                else " | peak=unmeasured (run scripts/bench_gpu.py for MFU)"
            )
        )
        emit(f"preparing token shard: dataset={args.dataset} target={args.shard_tokens:,} tok")
        train_bin, val_bin = prepare_token_shard(args.data_dir, args.dataset, args.shard_tokens)
        train_loader = MemmapLoader(train_bin, args.batch_size, args.seq_len)
        val_loader = MemmapLoader(val_bin, args.batch_size, args.seq_len)
        emit(f"shard ready: train={len(train_loader.data):,} tok | val={len(val_loader.data):,} tok")

        optimizers = build_optimizers(
            raw_model,
            name=args.optim,
            lr=args.lr,
            muon_lr=args.muon_lr,
        )
        base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

        model: torch.nn.Module = raw_model
        if use_compile:
            emit("compiling model with torch.compile (first step takes ~15s)...")
            model = torch.compile(raw_model)

        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        prompt_text = "The architecture of modern transformers relies on"
        prompt_ids = torch.tensor([enc.encode_ordinary(prompt_text)], dtype=torch.long, device=device)

        total_tokens = 0
        t_window = time.perf_counter()
        window_tokens = 0

        for step in range(1, args.steps + 1):
            mult = get_lr_mult(step - 1, args.steps, args.warmup, args.schedule)
            for opt, lrs in zip(optimizers, base_lrs):
                for g, base_lr in zip(opt.param_groups, lrs):
                    g["lr"] = base_lr * mult
                opt.zero_grad(set_to_none=True)

            loss_accum = 0.0
            for _ in range(args.grad_accum):
                x, y = train_loader.next_batch(device)
                with autocast_ctx(device):
                    _, loss = model(x, targets=y)
                    scaled = loss / args.grad_accum
                scaled.backward()
                loss_accum += loss.item() / args.grad_accum

            grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item()
            for opt in optimizers:
                opt.step()

            total_tokens += batch_tokens
            window_tokens += batch_tokens

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elif device.type == "mps":
                    torch.mps.synchronize()
                dt = max(1e-6, time.perf_counter() - t_window)
                tok_s = window_tokens / dt
                mfu = (tok_s * flops_per_tok) / (peak_tflops * 1e12) * 100.0 if peak_tflops else None
                vram_gb = (
                    torch.cuda.max_memory_allocated() / 1024**3
                    if device.type == "cuda"
                    else (torch.mps.current_allocated_memory() / 1024**3 if device.type == "mps" else 0.0)
                )

                metrics: dict[str, float] = {
                    "loss": round(loss_accum, 4),
                    "grad_norm": round(grad_norm, 4),
                    "lr": optimizers[0].param_groups[0]["lr"],
                    "tok_per_sec": round(tok_s, 1),
                    "vram_gb": round(vram_gb, 2),
                }
                if mfu is not None:
                    metrics["mfu"] = round(mfu, 2)
                if cfg.n_experts > 1 and raw_model.last_aux_loss is not None:
                    metrics["aux_loss"] = round(float(raw_model.last_aux_loss.item()), 4)
                if cfg.n_experts > 1 and raw_model.last_max_expert_load is not None:
                    metrics["expert_max_load"] = round(float(raw_model.last_max_expert_load.item()), 4)

                if raw_model.loop_gate is not None:
                    # 0 means later passes are ignored; it grows as the model starts using them
                    metrics["loop_gate"] = round(float(raw_model.loop_gate.abs().mean().item()), 4)
                if cfg.n_streams > 1:
                    # Share of each stream that comes from the other streams, averaged over sublayers
                    with torch.no_grad():
                        mixes = [m for b in raw_model.blocks for m in (b.mix_attn, b.mix_mlp)]
                        off_diag = [1.0 - m.weights()[2].diagonal().mean().item() for m in mixes]
                    metrics["stream_mixing"] = round(sum(off_diag) / len(off_diag), 4)

                if step % args.eval_every == 0 or step == args.steps:
                    val_loss = eval_val_loss(raw_model, val_loader, device)
                    metrics["val_loss"] = round(val_loss, 4)

                    with autocast_ctx(device):
                        gen = raw_model.generate(prompt_ids, max_new_tokens=64, temperature=0.8, top_p=0.9)
                    completion = enc.decode(gen[0, prompt_ids.size(1) :].tolist())
                    mon.log_sample(
                        step=step,
                        prompt=prompt_text,
                        completion=completion,
                        meta={"val_loss": round(val_loss, 3), "temp": 0.8},
                    )
                    raw_model.train()

                mon.log(step=step, tokens=total_tokens, metrics=metrics)
                msg = (
                    f"step={step:04d}/{args.steps} | loss={metrics['loss']:.4f}"
                    + (f" | val={metrics['val_loss']:.4f}" if "val_loss" in metrics else "")
                    + f" | grad={grad_norm:.2f} | tok/s={tok_s / 1e3:.1f}k"
                    + (f" | mfu={mfu:.1f}%" if mfu is not None else "")
                    + f" | vram={vram_gb:.1f}G"
                )
                emit(msg)

                t_window = time.perf_counter()
                window_tokens = 0

        emit(f"training complete | total_tokens={total_tokens:,}")

        if args.save:
            ckpt_path = mon.run_dir / "model.pt"
            save_model(raw_model, ckpt_path)
            emit(f"saved model -> {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
