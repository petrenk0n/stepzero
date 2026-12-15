# StepZero agent instructions

StepZero is a local PyTorch codebase, a set of interactive lessons, and a local dashboard for running and comparing small LLM training experiments. When a user opens this repo and asks for help getting set up or working through the lessons, handle the environment setup cleanly and explain concepts in plain engineering English.

## 1. First-run setup

Follow these steps in order, and ask before installing system-wide services or modifying SSH/firewall settings:

1. **Inspect hardware and tools:**
   - Check GPU (`nvidia-smi` on Linux/Windows, Apple Silicon MPS on macOS, or CPU fallback).
   - Check available runtimes: `python3`, `uv`, `bun` (or `node`).
   - Ask whether the user is training locally on this machine or remotely on a separate GPU box (over SSH or Tailscale).
2. **Set up Python and PyTorch:**
   - Prefer `uv` virtualenvs (`uv venv`).
   - On NVIDIA Blackwell (`sm_120`, e.g., RTX 5090), install PyTorch CUDA 12.8+ wheels (`cu128` or newer).
   - Install project dependencies (`numpy`, `tiktoken`, `datasets`, `pytest`) into the venv.
3. **Benchmark the user's hardware:**
   - Run `PYTHONPATH=. python scripts/bench_gpu.py`. It measures real GEMM throughput in the precision training uses (BF16 on CUDA, FP32 elsewhere) and saves the result to `runs/.gpu_peak_tflops.json` so `scripts/train_m1.py` computes MFU against the user's hardware automatically.
   - Record the GPU name, VRAM, peak TFLOPS, and recommended preset (`tiny` / `small` / `medium`) in `NOTES.md`.
4. **Run the test suites:**
   - Run `PYTHONPATH=. pytest -v` (model, RL, post-training, and property tests) and `cd dashboard && bun test` (server security, CSS, and lesson rendering property tests).
5. **Build and start the dashboard (`:8080`):**
   - `cd dashboard && bun install && bun run build && bun run start` (binds to `127.0.0.1:8080` by default).
   - Optionally run `python scripts/seed_demo.py` if the user wants sample runs before starting their first real run.
   - On a remote Linux GPU box over Tailscale, offer to bind `HOST=<tailscale-ip>` (never exposed to LAN or the public internet) and configure a `systemd --user` service with `loginctl enable-linger`.
6. **Start Lesson 00:**
   - Direct the user to `http://<host>:8080` -> **Labs** -> **Lesson 00: How a model learns**.
7. **Let them try a model early:**
   - `scripts/train_m1.py` saves `runs/<id>/model.pt` when a run finishes. For a quick first result, suggest `--preset tiny --dataset tinystories --steps 700` (a few minutes on a laptop), then have the user open that run's **Rollouts** tab and use **Try your model**, or run `scripts/generate.py --run <id> --prompt "..."`. These are base models that continue text, not chat assistants.

## 2. Teaching guidelines

- **Don't assume ML jargon.** Define every training term (`weights`, `loss`, `gradient`, `backprop`, `learning rate`, `RMSNorm`, `RoPE`, `GQA`, `QK-Norm`, `MFU`, `Muon`, `KL`, `-100` masking, `LoRA`, `DPO`) in plain engineering English the first time it appears, and add new terms to `docs/GLOSSARY.md`.
- **Keep lessons concrete and visual.** Each lesson in `docs/lesson-XX-*.md` should include plain-English intuition, Mermaid diagrams (` ```mermaid `) for tensor shapes or data flow, an interactive widget (` ```widget `) when sliders clarify the math, annotated code from `lab/` and `scripts/`, a runnable experiment card (` ```run `), 3 short "Check yourself" questions with collapsible `<details><summary>Show answer</summary>...</details>` blocks, and a closing `## Further reading` list of 3-6 primary sources (more for a broad lesson such as Lesson 14, grouped by topic) (papers, and write-ups or videos from the people who built the technique).
- **Hypothesis -> run -> dissect.** Frame runs as controlled ablations (change one variable, compare curves in Metrics, inspect ConfigDiff, and record a short note in `NOTES.md`).
- **Focus on mental models over boilerplate.** Emphasize architecture tradeoffs, reading training curves, and catching silent ML bugs (masking bugs, off-by-one shifts, causal leaks, LR instability).

## 3. Repository layout

```text
stepzero/
  lab/
    model.py        # Scratch Transformer (RMSNorm, QK-Norm, RoPE, SwiGLU, GQA, MLA, MoE, KV/MLA cache, local attention, loops, residual streams)
    optim.py        # Hybrid Muon (Newton-Schulz) + fused AdamW
    rl.py           # Vectorized CartPole physics + ActorCritic, GAE, and PPO
    post_train.py   # Byte chat tokenizer (-100 masking), LoRALinear (apply/merge), dpo_loss, save_chat_model
    rlvr.py         # Multi-turn tool rollouts, verifiers, group advantages, and the GRPO loss
    safety.py       # Toy agents for refusal and prompt injection, probes, refusal ablation, sparse autoencoder
    tokenizer.py    # Byte-pair encoding from scratch: train merges, encode, decode
    evals.py        # Closed-book arithmetic task, exact-match grading, Wilson intervals
    data.py         # Exact and near dedup, quality filters, and a deliberately dirty corpus
    monitor.py      # Zero-dep append-only JSONL run logger (runs/<run_id>/)
  scripts/
    bench_gpu.py      # Measures peak GEMM TFLOPS (BF16 or FP32) and saves runs/.gpu_peak_tflops.json
    verify_model.py   # Prints parameter breakdown and step-0 random loss
    bench_kv_cache.py # Benchmarks prefill vs decode and verifies cached vs uncached match
    train_m1.py       # Pretraining loop (dense, MoE, MLA; AdamW or Muon); saves runs/<id>/model.pt
    generate.py       # Continues a prompt (pretrained model) or replies to a message (saved chat model)
    train_ppo.py      # PPO training and clipping/entropy ablations
    train_sft.py      # Multi-turn tool-use SFT with masked (-100) vs unmasked ablation
    train_instruct.py # Fine-tunes a pretrained TinyStories model to write a story about a requested topic
    train_dpo.py      # LoRA vs full-weight DPO and beta drift ablations
    train_grpo.py     # GRPO with a verifiable reward; baseline, group-size, KL, verifier, sampler-precision ablations
    train_safety.py   # Trains a toy agent, attacks it, probes it, and ablates its refusals
    train_tokenizer.py # Trains a BPE tokenizer and a small model on it; reports bits per byte
    eval_study.py     # Trains one model and scores it six ways, with an optional leaked test set
    data_study.py     # Trains one model on a clean corpus, a dirty one, and the dirty one cleaned
    seed_demo.py      # Seeds example runs for UI preview
  tests/
    test_model.py      # Dense, MoE (including top-1 router grad), MLA, RoPE, KV/MLA cache, local attention, loops, streams
    test_rl.py         # VectorCartPole truncation, GAE, eval fairness, and PPO update tests
    test_post_train.py # SFT -100 masking, LoRA zero-init/merge, and DPO math/disjoint split tests
    test_rlvr.py       # Verifiers, group advantages, batched sampling, sampler log-probs, rollout masks, GRPO loss
    test_safety.py     # Safety dataset semantics, attack outcomes, probes, ablation scope, sparse autoencoder
    test_tokenizer.py  # BPE round-trips, merge order, word boundaries, unforgeable role tokens
    test_evals.py      # Wilson intervals, disjoint splits, deterministic grading
    test_data.py       # Exact and near dedup, quality filters, dirty corpus mix, test-set overlap
    test_instruct.py   # Instruction examples and masking, toy tools, saved chat model round trip
    test_properties.py # Property-based regression tests for ML, RL, and post-training invariants
  docs/
    lesson-XX-*.md  # Lessons rendered in the dashboard's Labs tab
    GLOSSARY.md     # Searchable glossary (also drives inline hover tooltips)
    beyond-stepzero.md # Reference page: advanced topics with in-browser visuals and reading
  dashboard/
    server.ts       # Bun server: /api/runs, /api/gpu, /api/docs, /api/source, /api/jobs, /api/generate, /api/stream
    tests/
      properties.test.ts # Live server security, Tailwind CSS, KaTeX, and docs hygiene property tests
    src/
      components/
        DocsViewer.tsx     # Markdown, KaTeX, Mermaid, inline widgets, runner cards, glossary tooltips
        LessonRunner.tsx   # Allowlisted script runner cards with Show code source inspector
        LessonWidgets.tsx  # Interactive SVG lesson widgets
        NewRunModal.tsx    # Launch training runs and ablations from the Runs sidebar
        MetricChart.tsx    # Synchronized crosshair multi-run overlay charts
        RolloutViewer.tsx  # Try your model prompt box, plus the sample and multi-turn (-100 masked) inspector
        LogViewer.tsx      # Filterable monospace train.log stream
        ConfigDiff.tsx     # Side-by-side ablation hyperparameter diff
  NOTES.md          # Experiment notebook and roadmap (also shown in Labs tab)
```

## 4. Extension contracts

- **Logging from any PyTorch script:** Use `from lab import Monitor` (`with Monitor(name, config=..., run_type="pretrain"|"sft"|"dpo"|"ppo"|"rlvr") as mon:`). It writes `run.json`, `config.json`, `metrics.jsonl`, `samples.jsonl`, and `train.log` under `runs/<run_id>/`. The dashboard picks up new runs over SSE automatically.
- **Adding a lesson:** Add `docs/lesson-XX-topic.md`. It appears automatically in `/api/docs` and the Labs dropdown.
- **Adding a widget:** Add a memoized component in `dashboard/src/components/LessonWidgets.tsx`, register it in `WIDGETS`, embed it with a fenced ` ```widget ` block, and run `bun run build` in `dashboard/`.
- **Security rules:** `dashboard/server.ts` must bind to `127.0.0.1` by default, validate the `Host` header against loopback and the configured `HOST` (blocking DNS rebinding), send no wildcard CORS headers, reject cross-origin `POST`/`DELETE` requests, require `application/json` on `POST /api/jobs` and `POST /api/generate`, enforce HTTP methods on `/api/*` and SPA routes, execute only allowlisted scripts from `scripts/` with validated typed arguments (one job at a time), and honor `READ_ONLY=1`. `/api/generate` only loads `model.pt` from a validated run id under `runs/`, bounds the prompt length and sampling settings, runs one request at a time, and refuses while a training job is active.

## 5. Verification and engineering guardrails

Before declaring any change complete, run:
- `PYTHONPATH=. pytest -v`
- `cd dashboard && bun run build && bun test`

When fixing a bug or adding a new model, RL loop, or dashboard behavior, add a property test to `tests/test_properties.py` or `dashboard/tests/properties.test.ts` that checks the underlying invariant across varied inputs rather than a single hardcoded case.

Key invariants to preserve:
- **ML and RL correctness:** Never renormalize `top_k == 1` MoE weights (`p / p = 1` kills router gradients). Handle RL time-limit truncations separately from terminations (bootstrap from pre-reset `final_obs` and cut GAE at `done`). Evaluate parallel RL envs on each env's first episode only. A looped block needs one KV-cache slot per layer application (`len(cfg.layer_schedule)`), not per stored layer. A fresh loop gate or stream mixer must leave the model the same function as the plain one. Stream-mixing weights and loop gates go in their own optimizer group, never to Muon. Keep train and validation splits strictly disjoint. In RLVR, always report a metric the reward does not optimize (Pass@1 against the real answer) next to the verifier reward. Apply any learned per-element gain (such as QK-Norm) before RoPE, never after, so attention depends only on relative position. Save and load weights through `save_model` / `load_model` in `lab/model.py`. Never hardcode a single GPU's peak TFLOPS for MFU—read `runs/.gpu_peak_tflops.json` or omit MFU when unmeasured.
- **UI and CSS:** Any custom Tailwind v4 palette class (`bg-c1`..`bg-c6`) used in `dashboard/src/` must be declared as `--color-c*` inside `@theme inline` in `dashboard/src/index.css`. Keep all dependencies in `dashboard/package.json` pinned to exact versions.
- **Mixed precision:** Train in BF16 where the GPU supports it and FP32 everywhere else. Never autocast to FP16: there is no `GradScaler`, and without one Muon diverges and AdamW ends at a worse loss with no error.
- **Safety lesson (Lesson 14):** Keep it synthetic. The tools are strings, the "harmful" actions are a fixed word list, and nothing is executed. Explain refusal ablation as a mechanism and a risk, on the toy model only: do not add instructions, scripts, or links for removing refusals from real models. State plainly where a result is a toy demonstration and where published evidence is thin. Report the range seen across runs, not the best run.
- **Docs accuracy and formatting:** Verify parameter counts, formulas, and architecture references against code and primary papers before writing (e.g., Gemma 3 uses QK-Norm, not Gemma 2; DeepSeek uses MLA, not GQA; `lm_head` gradients are dense, not sparse). Don't claim features that aren't implemented: runs save final weights only (`runs/<id>/model.pt`), with no intermediate checkpoints; the post-training scripts save a chat model plus `chat.json` through `save_chat_model`, and the PPO, tokenizer, and data-study scripts save nothing. Check that every Further reading link resolves and points to the intended source before adding it. Use ASCII `-` inside code spans (never Unicode `−`), multi-line `$$\n...\n$$` for display KaTeX, indented `<details>` inside Check yourself lists, and match `README.md`'s understated tone.

