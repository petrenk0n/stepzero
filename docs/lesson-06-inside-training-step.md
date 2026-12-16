# Lesson 06: Inside one training step

**Files:** `scripts/train_m1.py` (`autocast_ctx`, `main`), `scripts/bench_gpu.py`

A training step is about five lines of Python. Four things decide whether it runs at `15%` or `50%` of your GPU's speed, and whether it fits in VRAM at all: **BF16 mixed precision**, **gradient accumulation**, **activation memory budgeting**, and **`torch.compile`**.

## 1. Mixed precision (`BF16` vs `FP16` vs `FP32`)

Every floating-point format splits its bits between **exponent** (how large or small a number can be) and **mantissa** (how many decimal digits of precision it keeps):

| Format | Bytes | Range (exponent) | Why it's used |
| --- | --- | --- | --- |
| `FP32` | 4 | Wide (`±3.4e38`) | Master weights, optimizer states (`m`, `v`), and `RMSNorm` variance |
| `FP16` | 2 | Narrow (`±65,504`) | Half the memory of `FP32`, but training in it needs a `GradScaler` to keep small gradients from underflowing to zero |
| `BF16` | 2 | **Same as `FP32`** | Default on modern NVIDIA GPUs (Ampere / Ada / Blackwell): fast Tensor Cores, no `GradScaler` needed |

In `scripts/train_m1.py`, `autocast_ctx` wraps the forward pass so matrix multiplies run in `bfloat16` while master weights and optimizer updates stay in `float32`. Hardware without `BF16` (Apple Silicon, older NVIDIA GPUs, CPU) trains in `float32`:

```python
def autocast_ctx(device: torch.device):
    if uses_bf16(device):  # CUDA with BF16 support
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()
```

There is no `FP16` path, and that is deliberate. This trainer has no `GradScaler`, and `FP16` without one does not fail loudly. We forced it on an RTX 5090 for a 700-step `tiny` run on TinyStories and compared:

| Precision | Optimizer | Final validation loss |
| --- | --- | --- |
| `FP32` | Muon | `2.06` |
| `FP16`, no `GradScaler` | AdamW | `3.34` |
| `FP16`, no `GradScaler` | Muon | `6.46` (reached `3.35` at step 200, then climbed) |

The loss never became `NaN` in either `FP16` run, so nothing flags the problem. AdamW trains to a worse model and Muon falls apart. An earlier version of StepZero used `FP16` on Apple Silicon and had this bug.

## 2. Gradient accumulation: big batches on one GPU

Language models train more smoothly with large effective batch sizes. In our `small` preset, each optimizer step averages across `65,536` tokens (`batch_size = 16`, `grad_accum = 4`, `seq_len = 1024`).

Fitting all `64` sequences into a single forward pass would quadruple activation VRAM and overflow a 24–32 GB GPU. **Gradient accumulation** runs `4` smaller micro-batches back-to-back instead. PyTorch adds their gradients into the same `.grad` buffers, and `opt.step()` is called once:

```mermaid
flowchart LR
    Z["zero_grad()"] --> M["4× micro-batches<br/>forward + (loss / 4).backward()<br/>gradients accumulate in .grad"]
    M --> C["clip_grad_norm_(1.0)<br/>cap total gradient norm"]
    C --> S["opt.step()<br/>1 weight update on 65,536 tokens"]
```

The loop in `scripts/train_m1.py`:

```python
for opt in optimizers:
    opt.zero_grad(set_to_none=True)

loss_accum = 0.0
for _ in range(args.grad_accum):
    x, y = train_loader.next_batch(device)
    with autocast_ctx(device):
        _, loss = model(x, targets=y)
        scaled = loss / args.grad_accum
    scaled.backward()
    loss_accum += loss.item() / args.grad_accum

params = raw_model.parameters()
grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip).item()
for opt in optimizers:
    opt.step()
```

PyTorch sums `.grad` across micro-batches, so dividing the loss by `grad_accum` turns that sum into the average gradient of one full `65,536`-token batch. Without the division, your effective learning rate is multiplied by `grad_accum` and nothing warns you.

## 3. Where your VRAM actually goes

Training memory splits into two buckets:
- **Static model + optimizer state (~16 bytes per parameter for FP32 AdamW):**
  - `4N` bytes for master weights (`FP32`)
  - `4N` bytes for gradients
  - `8N` bytes for AdamW's two running averages (`m` and `v`, both `FP32`)
  - For our `114M` `small` model, that is `~1.8 GB`.
- **Forward activations (scales with `batch_size × seq_len × n_layers`):**
  - Backprop needs intermediate tensors from every layer (`RMSNorm`, `SwiGLU`, `lm_head` logits `(B, T, 50304)`).
  - At `batch_size = 16, seq_len = 1024`, those saved activations take `~10 GB`. That is why our `small` run on an RTX 5090 peaks around `11.9 GB` VRAM even though the FP32 master weights are only `456 MB` (`228 MB` when cast to BF16 for inference).

Shrinking `batch_size` by `2×` and doubling `grad_accum` keeps the same effective batch while cutting activation VRAM in half.

## 4. `torch.compile` and MFU

In standard eager PyTorch, every small operation (`RMSNorm`, `RoPE`, `SiLU`, residual adds) launches its own GPU kernel, writes its intermediate tensor out to VRAM, and reads it right back.

**`torch.compile(raw_model)`** traces the forward and backward graphs on step 1 (about 15 seconds of warmup on our RTX 5090) and fuses adjacent operations into custom Triton kernels so intermediate values stay inside fast on-chip SRAM.

A GPU can sit at 100% utilization while stalled on Python or memory bandwidth. To measure how much of its time goes to useful math, we log **MFU (Model FLOPs Utilization)**:

$$
\text{MFU} = \frac{\text{tokens/sec} \times \left(6 N_{\text{non-emb}} + 12 L H D T\right)}{\text{Peak Hardware FLOPs/sec}}
$$

In `lab/model.py`, `flops_per_token()` computes that PaLM/Chinchilla numerator. `scripts/bench_gpu.py` measures your GPU's matrix-multiply ceiling in the same precision it trains in and caches it in `runs/.gpu_peak_tflops.json`, so `scripts/train_m1.py` computes MFU against your own hardware (as a rough guide, `35–55%` on a single GPU is good).

```widget
training-step-lab
```

## 5. Run the `torch.compile` ablation

First measure your GPU's peak TFLOPS, then run two short `60`-step runs on the same data and seed, one compiled (default) and one eager (`--no-compile`):

```run
kind: bench_gpu
```

```run
kind: train_m1
name: m1-step-compiled
optim: adamw
steps: 60
compile: true
```

```run
kind: train_m1
name: m1-step-eager
optim: adamw
steps: 60
compile: false
```

`scripts/train_m1.py` only compiles on CUDA, so on Apple Silicon or CPU these two runs are the same and you will see no difference.

Select both training runs in the sidebar and compare **Metrics → Throughput (`tok/s`)**, **MFU**, and **Peak VRAM**. Step 1 is slower with `torch.compile` (compilation warmup), and every step afterward runs faster.

## 6. Check yourself

1. **Missing `grad_accum` division:** Suppose you set `grad_accum = 4` and forget to divide `loss` by `4` before calling `loss.backward()`. What happens to the gradients before clipping?

   <details>
   <summary>Show answer</summary>

   Because PyTorch sums `.grad` across micro-batches, every parameter's gradient ends up `4×` too large (effectively `4×` the learning rate, or constantly hitting `grad_clip = 1.0`). Dividing `loss` by `grad_accum` makes the accumulated gradient the mean over all micro-batches.

   </details>

2. **Fitting a bigger batch in VRAM:** Your run hits `CUDA out of memory` at `batch_size = 16, grad_accum = 2`. How can you keep the same `32`-sequence effective batch size while cutting activation memory in half?

   <details>
   <summary>Show answer</summary>

   Halve the micro-batch and double gradient accumulation: `batch_size = 8, grad_accum = 4`. Each micro-batch holds half as many forward activations in VRAM, while `8 × 4 = 32` sequences still contribute to every optimizer step.

   </details>

3. **Why `BF16` replaced `FP16` for LLM training:** Both `BF16` and `FP16` take 2 bytes per number. Why does `BF16` train Transformers without needing a `GradScaler`?

   <details>
   <summary>Show answer</summary>

   `BF16` keeps the same 8-bit exponent range as `FP32` (roughly `1e-38` to `3.4e38`) by trading away mantissa precision, whereas `FP16` has only a 5-bit exponent (roughly `6e-5` to `65,504` at full precision). In `FP16`, small gradients underflow to zero, so a `GradScaler` multiplies the loss up before `backward()` and divides the gradients back down afterward. `BF16` can represent those small values directly, so it needs no scaler.

   </details>

## Further reading

- Horace He, [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html). How to tell whether you are bound by compute, memory bandwidth, or overhead.
- PyTorch docs, [Automatic Mixed Precision](https://docs.pytorch.org/docs/stable/amp.html) and the [torch.compile tutorial](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html).
- Andrej Karpathy, [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU). Adds mixed precision, `torch.compile`, and gradient accumulation one at a time and measures each.
- Stanford [CS336: Language Modeling from Scratch](https://cs336.stanford.edu/). A full course on building and profiling this stack.
