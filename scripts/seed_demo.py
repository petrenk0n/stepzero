"""Seed realistic pretraining and RLVR runs into runs/ for dashboard testing."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path


def _write_run(
    runs_dir: Path,
    run_id: str,
    meta: dict,
    config: dict,
    metrics: list[dict],
    samples: list[dict],
    logs: list[str] | None = None,
) -> None:
    run_dir = runs_dir / run_id
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text(
        "".join(json.dumps(m) + "\n" for m in metrics), encoding="utf-8"
    )
    (run_dir / "samples.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in samples), encoding="utf-8"
    )
    if logs:
        (run_dir / "train.log").write_text("\n".join(logs) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    runs_dir = parser.parse_args().runs_dir
    rng = random.Random(42)
    now = datetime.now(timezone.utc)

    # 1. Baseline 150M GQA + AdamW
    base_metrics = []
    tokens_per_step = 524_288
    for i in range(1, 121):
        step = i * 25
        t = step / 3000
        loss = 10.6 * math.exp(-step / 260) + 2.98 + 0.55 * (1 - t) ** 1.4 + rng.gauss(0, 0.025)
        if step == 1450:
            loss += 0.42  # realistic mid-run spike without QK-norm
        val_loss = loss + 0.06 + rng.gauss(0, 0.01)
        lr = 6e-4 * (step / 200)
        if step >= 200:
            lr = 6e-4 * (0.1 + 0.45 * (1 + math.cos(math.pi * (step - 200) / 2800)))
        grad_norm = 0.72 + 0.45 * math.exp(-step / 500) + abs(rng.gauss(0, 0.09))
        if step == 1450:
            grad_norm = 4.85
        tok_s = 148_500 + rng.gauss(0, 1_800)
        mfu = 43.2 + rng.gauss(0, 0.6)
        base_metrics.append(
            {
                "step": step,
                "tokens": step * tokens_per_step,
                "wall_time": round(step * 3.53, 1),
                "ts": (now - timedelta(hours=3, seconds=(3000 - step) * 3.5)).timestamp(),
                "loss": round(loss, 4),
                "val_loss": round(val_loss, 4) if step % 100 == 0 else None,
                "lr": round(lr, 7),
                "grad_norm": round(grad_norm, 4),
                "tok_per_sec": round(tok_s, 1),
                "mfu": round(mfu, 2),
                "vram_gb": round(21.4 + rng.gauss(0, 0.08), 2),
            }
        )
    base_metrics = [{k: v for k, v in m.items() if v is not None} for m in base_metrics]
    base_samples = [
        {
            "step": 200,
            "prompt": "The architecture of modern transformers relies on",
            "completion": " the way to the time and a small number of the system in which it is used to make a lot of sense for the first time.",
            "meta": {"tok_s": 212.4, "temp": 0.8},
        },
        {
            "step": 1500,
            "prompt": "The architecture of modern transformers relies on",
            "completion": " rotary positional embeddings and grouped-query attention to reduce key-value cache memory while maintaining sequence modeling quality across long contexts.",
            "meta": {"tok_s": 214.1, "temp": 0.8},
        },
        {
            "step": 3000,
            "prompt": "The architecture of modern transformers relies on",
            "completion": " pre-normalized residual streams, SwiGLU feed-forward blocks, and grouped-query attention. Together these choices improve training stability and lower decode-time memory bandwidth.",
            "meta": {"tok_s": 215.8, "temp": 0.8},
        },
    ]
    _write_run(
        runs_dir,
        "20261204-160000_150m-gqa-adamw",
        {
            "id": "20261204-160000_150m-gqa-adamw",
            "name": "150m-gqa-adamw",
            "type": "pretrain",
            "status": "completed",
            "tags": ["milestone-1", "baseline", "fineweb-edu"],
            "host": "local-gpu",
            "git_sha": "a1c9f04",
            "created_at": (now - timedelta(hours=4)).isoformat(),
            "updated_at": (now - timedelta(hours=3)).isoformat(),
        },
        {
            "model": {
                "params_m": 152,
                "n_layers": 12,
                "d_model": 768,
                "n_heads": 12,
                "n_kv_heads": 4,
                "d_ff": 2048,
                "vocab_size": 50304,
                "seq_len": 2048,
                "norm": "rmsnorm",
                "qk_norm": False,
                "rope_theta": 10000,
                "mlp": "swiglu",
            },
            "optim": {
                "name": "adamw",
                "lr": 6e-4,
                "weight_decay": 0.1,
                "betas": [0.9, 0.95],
                "schedule": "cosine",
                "grad_clip": 1.0,
            },
            "train": {
                "batch_tokens": 524288,
                "dtype": "bfloat16",
                "compile": True,
                "dataset": "fineweb-edu-10B",
            },
        },
        base_metrics,
        base_samples,
        logs=[
            "[16:00:01] host=local-gpu gpu=RTX-5090 (32.6GB) torch=2.15.0+cu134",
            "[16:00:04] model initialized: 152.4M params (12L, d=768, H=12, KV=4, SwiGLU, RoPE)",
            "[16:00:18] torch.compile warmup complete (14.2s) | bf16 peak=230.9 TFLOPS",
            "[16:05:54] step=0100 | loss=5.8214 | val=5.8902 | grad=1.08 | tok/s=147.8k | mfu=43.0%",
            "[16:31:10] step=0500 | loss=3.8920 | val=3.9511 | grad=0.81 | tok/s=149.1k | mfu=43.4%",
            "[17:25:42] WARN step=1450 | grad_norm spike 4.85 -> clipped to 1.00 (no qk_norm)",
            "[17:28:15] step=1500 | loss=3.2140 | val=3.2715 | grad=0.76 | training complete",
            "[18:56:30] step=3000 | loss=2.9841 | val=3.0412 | grad=0.71 | mfu=43.2% | vram=21.4GB",
            "[18:56:34] training complete | total_tokens=1.57B | elapsed=2h 56m",
        ],
    )

    # 2. Ablation: 150M GQA + Muon + QK-Norm (lower loss, smoother grad norms, higher MFU)
    muon_metrics = []
    for i in range(1, 121):
        step = i * 25
        t = step / 3000
        loss = 10.6 * math.exp(-step / 215) + 2.81 + 0.48 * (1 - t) ** 1.55 + rng.gauss(0, 0.018)
        val_loss = loss + 0.045 + rng.gauss(0, 0.008)
        lr = 0.02 * min(1.0, step / 150)
        if step >= 2400:
            lr = 0.02 * (1 - (step - 2400) / 600) + 1e-4
        grad_norm = 0.54 + 0.25 * math.exp(-step / 400) + abs(rng.gauss(0, 0.045))
        tok_s = 164_200 + rng.gauss(0, 1_500)
        mfu = 47.9 + rng.gauss(0, 0.5)
        muon_metrics.append(
            {
                "step": step,
                "tokens": step * tokens_per_step,
                "wall_time": round(step * 3.19, 1),
                "ts": (now - timedelta(hours=1, seconds=(3000 - step) * 3.2)).timestamp(),
                "loss": round(loss, 4),
                "val_loss": round(val_loss, 4) if step % 100 == 0 else None,
                "lr": round(lr, 6),
                "grad_norm": round(grad_norm, 4),
                "tok_per_sec": round(tok_s, 1),
                "mfu": round(mfu, 2),
                "vram_gb": round(20.8 + rng.gauss(0, 0.06), 2),
            }
        )
    muon_metrics = [{k: v for k, v in m.items() if v is not None} for m in muon_metrics]
    muon_samples = [
        {
            "step": 1500,
            "prompt": "The architecture of modern transformers relies on",
            "completion": " RMSNorm, QK-Norm, and rotary embeddings to prevent attention logit growth at scale while keeping optimizer updates well-conditioned.",
            "meta": {"tok_s": 228.5, "temp": 0.8},
        },
        {
            "step": 3000,
            "prompt": "The architecture of modern transformers relies on",
            "completion": " orthogonalized matrix updates like Muon alongside QK-Norm and WSD learning rate schedules, yielding faster convergence per FLOP without mid-training loss spikes.",
            "meta": {"tok_s": 231.0, "temp": 0.8},
        },
    ]
    _write_run(
        runs_dir,
        "20261204-174500_150m-gqa-muon-qknorm",
        {
            "id": "20261204-174500_150m-gqa-muon-qknorm",
            "name": "150m-gqa-muon-qknorm",
            "type": "pretrain",
            "status": "completed",
            "tags": ["milestone-1", "muon", "qk-norm", "wsd"],
            "host": "local-gpu",
            "git_sha": "b4e2d19",
            "created_at": (now - timedelta(hours=2)).isoformat(),
            "updated_at": (now - timedelta(minutes=45)).isoformat(),
        },
        {
            "model": {
                "params_m": 152,
                "n_layers": 12,
                "d_model": 768,
                "n_heads": 12,
                "n_kv_heads": 4,
                "d_ff": 2048,
                "vocab_size": 50304,
                "seq_len": 2048,
                "norm": "rmsnorm",
                "qk_norm": True,
                "rope_theta": 10000,
                "mlp": "swiglu",
            },
            "optim": {
                "name": "muon+adamw",
                "lr": 0.02,
                "weight_decay": 0.05,
                "betas": [0.9, 0.95],
                "schedule": "wsd",
                "grad_clip": 1.0,
            },
            "train": {
                "batch_tokens": 524288,
                "dtype": "bfloat16",
                "compile": True,
                "dataset": "fineweb-edu-10B",
            },
        },
        muon_metrics,
        muon_samples,
        logs=[
            "[17:45:01] host=local-gpu gpu=RTX-5090 (32.6GB) torch=2.15.0+cu134",
            "[17:45:04] model initialized: 152.4M params (qk_norm=True, optim=muon+adamw, schedule=wsd)",
            "[17:45:17] torch.compile warmup complete (13.1s) | Newton-Schulz steps=5",
            "[17:50:20] step=0100 | loss=5.4102 | val=5.4619 | grad=0.74 | tok/s=163.9k | mfu=47.8%",
            "[18:11:44] step=0500 | loss=3.5418 | val=3.5910 | grad=0.61 | tok/s=164.6k | mfu=48.0%",
            "[19:04:12] step=1500 | loss=2.9912 | val=3.0384 | grad=0.55 | training complete",
            "[19:52:08] step=2400 | entering WSD linear cooldown (600 steps)",
            "[20:24:01] step=3000 | loss=2.8114 | val=2.8569 | grad=0.52 | mfu=47.9% | vram=20.8GB",
            "[20:24:05] training complete | -0.173 loss vs baseline | elapsed=2h 39m",
        ],
    )

    # 3. RLVR / GRPO multi-turn agent run (Milestone 4 preview)
    rl_metrics = []
    for i in range(1, 81):
        step = i * 5
        t = step / 400
        reward = 0.24 + 0.56 * (1 - math.exp(-step / 130)) + rng.gauss(0, 0.022)
        reward = max(0.0, min(1.0, reward))
        kl = 0.008 + 0.032 * (1 - math.exp(-step / 140)) + rng.gauss(0, 0.003)
        entropy = 0.68 * math.exp(-step / 340) + 0.19 + rng.gauss(0, 0.012)
        resp_len = 240 + 290 * (1 - math.exp(-step / 160)) + rng.gauss(0, 14)
        loss = -0.02 + 0.08 * math.exp(-step / 100) + rng.gauss(0, 0.015)
        grad_norm = 0.42 + abs(rng.gauss(0, 0.08))
        rl_metrics.append(
            {
                "step": step,
                "tokens": step * 65_536,
                "wall_time": round(step * 6.8, 1),
                "ts": (now - timedelta(minutes=40) + timedelta(seconds=step * 6.8)).timestamp(),
                "loss": round(loss, 4),
                "reward": round(reward, 4),
                "pass_at_1": round(max(0.0, min(1.0, reward - 0.03 + rng.gauss(0, 0.015))), 4),
                "kl": round(max(0.0, kl), 5),
                "entropy": round(max(0.05, entropy), 4),
                "response_len": round(resp_len, 1),
                "grad_norm": round(grad_norm, 4),
                "lr": 1e-6,
                "tok_per_sec": round(18_400 + rng.gauss(0, 420), 1),
                "mfu": round(31.4 + rng.gauss(0, 0.9), 2),
                "vram_gb": round(26.9 + rng.gauss(0, 0.2), 2),
            }
        )
    rl_samples = [
        {
            "step": 50,
            "prompt": "Fix the off-by-one bug in binary_search(nums, target) and verify with pytest.",
            "completion": "I changed right = len(nums) to len(nums) - 1, which should fix the loop bound.",
            "reward": 0.0,
            "kl": 0.014,
            "advantage": -0.84,
            "turns": [
                {"role": "user", "content": "Fix the off-by-one bug in binary_search(nums, target) and verify with pytest."},
                {"role": "assistant", "content": "Let me inspect search.py first.", "tool_call": "read_file(path='search.py')"},
                {"role": "tool", "masked": True, "content": "def binary_search(nums, target):\n    l, r = 0, len(nums)\n    while l < r:\n        m = (l + r) // 2\n        if nums[m] == target: return m\n        elif nums[m] < target: l = m + 1\n        else: r = m - 1\n    return -1"},
                {"role": "assistant", "content": "Updated r = len(nums) - 1 without running pytest. Done!"},
            ],
            "meta": {"verifier": "pytest (1/4 failed)", "group_size": 8},
        },
        {
            "step": 400,
            "prompt": "Fix the off-by-one bug in binary_search(nums, target) and verify with pytest.",
            "completion": "Fixed the half-open interval mismatch (`else: r = m`) and verified all 4 edge cases pass in pytest.",
            "reward": 1.0,
            "kl": 0.036,
            "advantage": 1.28,
            "turns": [
                {"role": "user", "content": "Fix the off-by-one bug in binary_search(nums, target) and verify with pytest."},
                {"role": "assistant", "content": "Reading search.py and its tests.", "tool_call": "read_file(path='search.py')"},
                {"role": "tool", "masked": True, "content": "def binary_search(nums, target):\n    l, r = 0, len(nums)\n    while l < r:\n        m = (l + r) // 2\n        if nums[m] == target: return m\n        elif nums[m] < target: l = m + 1\n        else: r = m - 1\n    return -1"},
                {"role": "assistant", "content": "With half-open `[l, r)`, setting `r = m - 1` skips `nums[m - 1]`. Changing `else: r = m`.", "tool_call": "edit_file(path='search.py', old='else: r = m - 1', new='else: r = m')"},
                {"role": "tool", "masked": True, "content": "Edited search.py cleanly."},
                {"role": "assistant", "content": "Running pytest to verify boundary cases.", "tool_call": "run_shell(cmd='pytest -q')"},
                {"role": "tool", "masked": True, "content": "4 passed in 0.04s"},
                {"role": "assistant", "content": "Fixed the half-open bound (`r = m`) so `nums[m - 1]` is never skipped; all 4 pytest cases pass."},
            ],
            "meta": {"verifier": "pytest (4/4 passed)", "group_size": 8},
        },
    ]
    _write_run(
        runs_dir,
        "20261204-182000_qwen3b-grpo-agent",
        {
            "id": "20261204-182000_qwen3b-grpo-agent",
            "name": "qwen3b-grpo-agent",
            "type": "rlvr",
            "status": "running",
            "tags": ["milestone-4", "grpo", "multi-turn", "verifiers"],
            "host": "local-gpu",
            "git_sha": "c9f8e11",
            "created_at": (now - timedelta(minutes=40)).isoformat(),
            "updated_at": now.isoformat(),
        },
        {
            "model": {
                "base": "Qwen2.5-3B-Instruct",
                "lora_rank": 32,
                "lora_alpha": 64,
                "seq_len": 4096,
            },
            "rl": {
                "algo": "grpo",
                "group_size": 8,
                "kl_coef": 0.02,
                "clip_eps": 0.2,
                "mask_tool_tokens": True,
                "max_turns": 6,
            },
            "optim": {
                "name": "adamw",
                "lr": 1e-6,
                "grad_clip": 1.0,
            },
        },
        rl_metrics,
        rl_samples,
        logs=[
            "[18:20:02] loading Qwen2.5-3B-Instruct + LoRA(r=32, alpha=64) in bf16",
            "[18:20:09] rollout engine ready | group_size=8 | max_turns=6 | mask_tool_tokens=True",
            "[18:25:42] step=0050 | reward=0.412 | pass@1=0.381 | kl=0.0178 | entropy=0.61 | len=318",
            "[18:37:10] step=0150 | reward=0.618 | pass@1=0.589 | kl=0.0291 | entropy=0.47 | len=412",
            "[18:48:24] step=0250 | reward=0.719 | pass@1=0.692 | kl=0.0348 | entropy=0.38 | len=468",
            "[18:59:51] step=0350 | reward=0.768 | pass@1=0.741 | kl=0.0372 | entropy=0.31 | len=504",
            "[19:05:18] step=0400 | reward=0.786 | pass@1=0.758 | kl=0.0384 | entropy=0.28 | len=516 | vram=26.9GB",
        ],
    )
    print(f"Seeded 3 runs into {runs_dir.resolve()}")


if __name__ == "__main__":
    main()
