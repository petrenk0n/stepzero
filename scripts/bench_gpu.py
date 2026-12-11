"""Measure your local GPU's real BF16/FP16 GEMM peak TFLOPS for accurate MFU math."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch


def _save_peak_tflops(device_name: str, tflops: float, runs_dir: Path = Path("runs")) -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / ".gpu_peak_tflops.json"
    path.write_text(
        json.dumps({"device": device_name, "tflops": round(tflops, 2)}, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    print(f"PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        use_bf16 = torch.cuda.is_bf16_supported()
        # Measure in the precision train_m1.py trains in, so MFU has a matching denominator.
        dtype = torch.bfloat16 if use_bf16 else torch.float32
        dtype_name = "BF16" if use_bf16 else "FP32"
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"Device:  {name} | CUDA {torch.version.cuda} | Cap {cap} | VRAM {vram_gb:.1f} GB")
        n = 8192 if vram_gb >= 12 else 4096
        a = torch.randn(n, n, device=device, dtype=dtype)
        b = torch.randn(n, n, device=device, dtype=dtype)
        fn = torch.compile(lambda x, y: x @ y)
        for _ in range(5):
            fn(a, b)
        torch.cuda.synchronize()
        iters = 50
        t0 = time.perf_counter()
        for _ in range(iters):
            fn(a, b)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        tflops = (2 * n**3) / dt / 1e12
        preset = "medium" if vram_gb >= 40 else ("small" if vram_gb >= 20 else "tiny")
        _save_peak_tflops(name, tflops)
        print(f"Peak compiled {dtype_name} GEMM ({n}x{n}): {tflops:.1f} TFLOPS")
        print(f"Saved baseline to runs/.gpu_peak_tflops.json (used automatically for MFU)")
        print(f"Recommended flags: --preset {preset} --peak-tflops {tflops:.1f}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        dtype = torch.float32
        n = 4096
        a = torch.randn(n, n, device=device, dtype=dtype)
        b = torch.randn(n, n, device=device, dtype=dtype)
        for _ in range(5):
            _ = a @ b
        torch.mps.synchronize()
        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = a @ b
        torch.mps.synchronize()
        dt = (time.perf_counter() - t0) / iters
        tflops = (2 * n**3) / dt / 1e12
        _save_peak_tflops("Apple Silicon (MPS)", tflops)
        print("Device:  Apple Silicon (MPS)")
        print(f"Peak FP32 GEMM ({n}x{n}): {tflops:.1f} TFLOPS")
        print("Saved baseline to runs/.gpu_peak_tflops.json (used automatically for MFU)")
        print(f"Recommended flags: --preset tiny --peak-tflops {tflops:.1f}")
    else:
        print("Device:  CPU only (no CUDA or Apple MPS detected)")
        print("Recommended flags: --preset tiny --steps 50 --no-compile")


if __name__ == "__main__":
    main()
