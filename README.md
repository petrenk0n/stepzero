![StepZero: train small LLMs on your own hardware, with lessons and a live dashboard](./assets/banner.png)

StepZero is a small PyTorch codebase, a set of lessons that walk through it, and a local
dashboard where you start training runs, watch them live, and then try the model you
trained. The code covers tokenization, pretraining a modern decoder-only Transformer
(including mixture-of-experts, latent attention, local attention, loops, and multiple
residual streams), PPO, supervised fine-tuning, LoRA, DPO, RL with a verifiable reward
(GRPO), a toy model-safety lab, evaluation, and cleaning training data. You
can work through it on your own or with a coding agent: [`AGENTS.md`](./AGENTS.md) tells
the agent how to set up your machine and how to teach.

![Two pretraining runs compared in the StepZero dashboard](./assets/metrics-preview.png)

<sub>AdamW and Muon on TinyStories: 700 steps each of the `tiny` preset, about 20 seconds per run on an RTX 5090.</sub>

## Who it's for

Anyone who wants to understand how LLMs learn, and who learns best by changing one thing
and watching what happens. You don't need an ML background. Lessons define each term the
first time it appears, and [`docs/GLOSSARY.md`](./docs/GLOSSARY.md) collects them.

## What's in the repo

| Path | What it is |
| --- | --- |
| `lab/model.py` | Decoder-only Transformer: RMSNorm, QK-Norm, RoPE, SwiGLU, GQA, MLA, Sparse MoE, KV/MLA cache, local attention, looped blocks, multiple residual streams |
| `lab/optim.py` | AdamW, and Muon for the 2-D weight matrices |
| `lab/monitor.py` | Run logger that appends JSONL under `runs/<id>/`. No dependencies |
| `lab/rl.py` | Vectorized CartPole physics + CleanRL-style ActorCritic, GAE, and PPO from scratch |
| `lab/post_train.py` | Byte chat tokenizer with `-100` masking, `LoRALinear` (apply & merge), and `dpo_loss` |
| `lab/rlvr.py` | Multi-turn tool rollouts, verifiers, group advantages, and the GRPO loss |
| `lab/safety.py` | Toy agents for refusals and prompt injection, activation probes, refusal ablation, and a sparse autoencoder |
| `lab/tokenizer.py` | Byte-pair encoding from scratch: learn merges, encode, decode |
| `lab/evals.py` | A closed-book arithmetic task, exact-match grading, and confidence intervals |
| `lab/data.py` | Exact and near-duplicate removal, quality filters, and a deliberately dirty corpus |
| `scripts/train_m1.py` | Pretraining on FineWeb-Edu or TinyStories, with `tiny`, `small`, and `medium` presets |
| `scripts/train_ppo.py` | Fast PPO training and clipping/entropy ablations logging live into the dashboard |
| `scripts/train_sft.py` | Multi-turn tool-use SFT with masked (`-100`) vs unmasked ablation |
| `scripts/train_instruct.py` | Fine-tunes the TinyStories model you pretrained to write a story about a requested topic |
| `scripts/train_dpo.py` | LoRA vs full-weight DPO and `β` KL-regularization ablations |
| `scripts/train_grpo.py` | RL with a verifiable reward (GRPO), with baseline, group-size, KL, verifier, and sampler-precision ablations |
| `scripts/train_safety.py` | Trains a toy agent, attacks it, probes it, and ablates its refusals |
| `scripts/train_tokenizer.py` | Trains a BPE tokenizer, then the same small model on its tokens, reporting bits per byte |
| `scripts/eval_study.py` | Trains one model and scores it six ways, with an optional leaked test set |
| `scripts/data_study.py` | Trains the same model on a clean corpus, a dirty one, and the dirty one cleaned |
| `scripts/bench_gpu.py` | Measures your GPU's actual matmul throughput, so MFU numbers mean something |
| `scripts/verify_model.py` | Prints parameter breakdown and step-0 random loss (`≈ ln(vocab_size)`) on your device |
| `scripts/bench_kv_cache.py` | Benchmarks prefill vs decode throughput and `KVCache` speedup with exact-match verification |
| `scripts/generate.py` | Continues a prompt with a pretrained model, or sends a message to a saved chat model |
| `scripts/seed_demo.py` | Writes a few example runs with made-up data, to explore the dashboard before training |
| `tests/` | Tests for the model, tokenizer, RL, post-training, RLVR, safety, evaluation, and data-cleaning code, plus property tests for the bugs fixed so far |
| `dashboard/tests/` | Server security, CSS, and lesson-rendering tests |
| `dashboard/` | Bun + React app: metrics, samples, logs, config diffs, and the lessons |
| `docs/` | Lessons, the glossary, and the Beyond StepZero reference page |

## Getting started

**With an agent.** Open the repo in Claude Code, Codex, Cursor, [Otis](https://github.com/TrianglLabs/otis), or any agent that
reads `AGENTS.md`, and ask it to set up StepZero and start Lesson 00. It checks your
hardware, installs PyTorch, benchmarks the GPU, runs the tests, and starts the dashboard.

**By hand.**

```bash
git clone https://github.com/petrenk0n/stepzero.git
cd stepzero

# Python and PyTorch. RTX 50-series cards need CUDA 12.8+ wheels.
uv venv --python 3.12 && source .venv/bin/activate
uv pip install torch numpy tiktoken datasets pytest

# Run the tests, then measure your GPU
PYTHONPATH=. pytest
PYTHONPATH=. python scripts/bench_gpu.py

# Build and start the dashboard (binds to 127.0.0.1:8080 by default)
cd dashboard && bun install && bun run build && bun run start
```

Open http://localhost:8080. To explore the dashboard before you've trained anything, run
`python scripts/seed_demo.py` from the repo root. It writes a few example runs with
made-up data.

## Your first experiment

Train the same model twice, changing only the optimizer. In the dashboard, click
**+ New** in the Runs sidebar, pick a preset, and start one run with AdamW and one with
Muon.

![The New training run dialog](./assets/new-run-preview.png)

Or run the same thing from a terminal:

```bash
PYTHONPATH=. python scripts/train_m1.py --preset small --name m1-adamw --optim adamw --steps 200
PYTHONPATH=. python scripts/train_m1.py --preset small --name m1-muon  --optim muon  --steps 200
```

Both runs use the same data and seed. Select them in the sidebar to overlay their loss,
gradient norm, throughput, and memory, and open the Config tab to confirm the optimizer
is the only difference.

Pick the preset that fits your GPU:

| Preset | Parameters | Hardware |
| --- | --- | --- |
| `tiny` | ~28.8M | Laptops, Apple Silicon, 8–16 GB GPUs |
| `small` | ~114M | 24–32 GB GPUs (RTX 3090, 4090, 5090) |
| `medium` | ~277M | 32–80 GB GPUs |

Run `scripts/bench_gpu.py` once before training so `train_m1.py` automatically loads
your GPU's measured peak TFLOPS for MFU (or pass `--peak-tflops` explicitly).

## Try the model you trained

`train_m1.py` saves the trained weights to `runs/<id>/model.pt` when it finishes (pass
`--no-save` to skip). Open the run's Rollouts tab, type the start of a text, and the
model continues it.

![The Try your model panel continuing "Once upon a time" with a short story](./assets/try-model-preview.png)

Or from a terminal:

```bash
PYTHONPATH=. python scripts/generate.py --run <run-id> --prompt "Once upon a time"
```

For a first model that writes readable text quickly, train on TinyStories. About 700
steps of the `tiny` preset takes about 20 seconds on an RTX 5090, or a few minutes on an Apple Silicon laptop, and produces
short children's stories that mostly hold together:

```bash
PYTHONPATH=. python scripts/train_m1.py --preset tiny --dataset tinystories --steps 700 --name my-first-model
```

These are base models that continue text. They are not chat assistants.

The post-training scripts (SFT, DPO, GRPO, the safety agents, and the evaluation study)
save their models too. Those are 1.2M-parameter chat models trained on one narrow task
each. The same panel sends them a message, runs the tool call if they make one, and shows
the reply. `scripts/train_instruct.py` (Lesson 11) fine-tunes your TinyStories model so
that `Write a story about a robot.` gets a story about a robot more often than not.

## Logging from your own scripts

Any PyTorch script can write runs the dashboard will pick up:

```python
from lab import Monitor

with Monitor("my-run", config={"lr": 3e-4}) as mon:
    mon.log(step=100, tokens=6_553_600, metrics={"loss": 3.42, "tok_per_sec": 202_000})
    mon.log_sample(step=100, prompt="The transformer", completion=" uses attention.")
    mon.log_text("step 100: eval complete | val_loss=3.38")
```

Each run writes `run.json`, `config.json`, `metrics.jsonl`, `samples.jsonl`, and
`train.log` to `runs/<id>/`. The dashboard streams new lines as they arrive.

## Lessons

Lessons open in the dashboard's Labs tab with in-browser diagrams and plots alongside
runnable experiment cards. Every card includes a **Show code** button to inspect the exact
Python script and `lab/` module behind it before you click **Run** (or launch from the
**+ New** button, your terminal, or a coding agent). Everything streams into Metrics,
Rollouts, and Logs.

![Lesson 05 in the Labs tab: an interactive KV-cache plot above a runnable benchmark card](./assets/labs-preview.png)

Available now:

- **00 · How a model learns.** Loss, gradients, and learning rate, with interactive plots.
- **01 · Sizing a model and the forward pass.** Where the parameters go, and a KV-cache
  calculator.
- **02 · Tokenization.** Byte-pair encoding from scratch, what vocabulary size costs and
  buys, and three tokenizers compared in bits per byte.
- **03 · Training stability.** Pre-Norm, RMSNorm fp32 upcasting, `1/sqrt(2L)` init, and
  QK-Norm with a high-LR ablation.
- **04 · Modern attention.** RoPE relative rotations, Grouped-Query Attention, and Flash
  SDPA with a GQA vs MHA ablation.
- **05 · Inference and the KV cache.** Prefill vs decode, static `KVCache`, temperature
  and top-p sampling, and a live cache speedup benchmark.
- **06 · Inside one training step.** BF16 mixed precision, gradient accumulation, VRAM
  accounting, `torch.compile`, and MFU with a compiled vs eager ablation.
- **07 · Optimizers and learning-rate schedules.** AdamW, hybrid Muon (Newton-Schulz
  orthogonalization), and WSD vs Cosine schedules with a live AdamW vs Muon ablation.
- **08 · Mixture-of-Experts (MoE).** Top-k routing, active vs total parameters, Switch
  load-balancing loss, and a Dense vs MoE / expert-collapse ablation.
- **09 · Multi-Head Latent Attention (MLA).** Low-rank KV compression (`c_kv`), decoupled
  RoPE, static `MLACache`, and a GQA vs MLA ablation.
- **10 · Policy gradients and PPO.** Advantages, GAE, PPO clipping, and entropy on a
  zero-dependency vectorized CartPole environment with clipping and entropy ablations.
- **11 · SFT and `-100` loss masking.** Multi-turn chat templates, masking prompt and
  tool-output tokens, and a masked vs unmasked SFT ablation with live Rollouts. Then the
  same recipe on the TinyStories model you pretrained, against a model trained from scratch.
- **12 · LoRA from scratch and DPO.** Low-rank `W + (α/r) B @ A` adapters, zero-overhead
  weight merging, preference pairs, and LoRA vs full fine-tune and `β` KL-drift ablations.
- **13 · RLVR and GRPO.** Multi-turn tool rollouts scored by a verifier, group-relative
  advantages, and the KL penalty, starting from a model fine-tuned on sloppy demonstrations.
- **14 · Model safety, reward hacking, and prompt injection.** A verifier that gets gamed,
  four toy agents attacked through their tool output, activation probes, and why a
  refusal-ablated ("abliterated") model is a dangerous agent. Ends with three shorter
  sections: interpreting a frozen model (with a sparse autoencoder on the toy agent),
  chain-of-thought monitoring as models write less of their reasoning, and model files
  that run code when loaded.
- **15 · Evaluation.** One model scored six ways, error bars, seed noise, a leaked test
  set, and what to ask of any reported number.

- **16 · Training data.** Exact and near-duplicate removal, quality filters, and one model
  trained on a clean corpus, a dirty one, and the dirty one cleaned.
- **17 · Local attention, loops, and multiple residual streams.** Three architecture changes
  from 2025 and 2026 models, each as a config flag with an ablation against the baseline.

Topics past that point live on a reference page, **Beyond StepZero**
([`docs/beyond-stepzero.md`](./docs/beyond-stepzero.md), also in the Labs dropdown). It
covers speculative decoding and multi-token prediction (including GLAD-MTP), comparing
models across tokenizers in bits per byte, MoE balancing without an auxiliary loss, low-bit weights (NVFP4, MXFP8),
multi-GPU training with DDP and FSDP, norm-constrained optimizers (MuonH), serving many requests at once,
the mismatch between the engine that samples and the engine that trains, and training agents in real
environments with a hosted model. Each topic has a short
reading list and most have an interactive visual, with nothing to train.

## Running on a remote GPU

If your GPU lives on a separate Linux machine or a rented cloud box, run StepZero there
and open the dashboard from your laptop. You can read lessons, launch runs, and watch
live metrics without keeping a terminal open.

**Over Tailscale.** Bind the dashboard to your GPU box's Tailscale address and point
`STEPZERO_PYTHON` at your PyTorch venv if it lives outside `.venv/`:

```bash
cd dashboard
HOST=$(tailscale ip -4) STEPZERO_PYTHON=/path/to/venv/bin/python bun run start
```

Open `http://<tailscale-ip>:8080` from any device on your tailnet. To keep it running
across reboots without logging into the desktop, wrap it in a `systemd --user` service
and run `sudo loginctl enable-linger $USER`.

**Over SSH.** Keep the server bound to `127.0.0.1` on the GPU box and forward port `8080`
from your laptop:

```bash
ssh -N -L 8080:127.0.0.1:8080 user@gpu-box
```

Then open http://localhost:8080 locally.

## Security

The dashboard has no authentication. By default it binds to `127.0.0.1`, validates the
`Host` header against loopback and the configured `HOST` (blocking DNS rebinding), sends
no cross-origin CORS headers, and rejects cross-origin `POST`/`DELETE` requests. Its runner
only executes allowlisted scripts from `scripts/` with validated arguments (no arbitrary
shell execution), one job at a time. Generating text loads only a `model.pt` saved by a
run under `runs/`, with a bounded prompt and sampling settings. Set `READ_ONLY=1` to
disable launching jobs, generating text, or deleting runs from the UI. When running on a remote GPU box, bind only to a private
address such as a Tailscale IP—don't expose it to the internet.

## Credits

StepZero takes its approach from Sebastian Raschka's
*Build a Large Language Model (From Scratch)* and Andrej Karpathy's
[nanochat](https://github.com/karpathy/nanochat). nanochat is a compact reference for
running the whole pipeline. StepZero moves slower and explains more, and it's built
around lessons and a dashboard rather than the smallest possible codebase.

The architecture and training topics in later milestones also draw heavily on open
engineering write-ups and technical reports that brought these techniques into modern
practice—including DeepSeek's V2/V3/R1 reports (MLA, sparse MoE, GRPO), Reflection AI's
[Beam 2 pretraining write-up](https://reflection.ai/blog/pretraining-beam2) (multi-stream
residuals, interleaved local/global attention, `GLAD-MTP`, `MuonH`, aux-loss-free MoE),
and Thinking Machines' [Inkling 2 Mini write-up](https://thinkingmachines.ai/news/inkling-2-mini/)
(looped Transformers for deeper per-token reasoning, native low-bit training, and
pruning/distillation).

## License

[MIT](./LICENSE)
