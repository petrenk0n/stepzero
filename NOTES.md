# StepZero Lab Notebook

Log every experiment in a few lines: **hypothesis → config delta → curves / MFU / VRAM → what surprised you**.

## Hardware baseline

Run `PYTHONPATH=. python scripts/bench_gpu.py` (or click **Run** in Lesson 05) and record your machine here so every MFU number has an accurate denominator:

- **GPU:** *(e.g. RTX 5090 32 GB, RTX 4090 24 GB, Apple M3 Max)*
- **Peak compiled BF16 GEMM:** *(e.g. `230.9 TFLOPS` on RTX 5090)*

## Milestone 1: Modern dense LLM

- [ ] **Lesson 01 (`verify_model.py`):** Confirm parameter breakdown and step-0 random loss `≈ ln(50,304) = 10.83`
- [ ] **Lesson 02 (`QK-Norm on vs off`):** `--no-qk-norm --lr 0.002` — observe `grad_norm` and loss spikes at high LR
- [ ] **Lesson 03 (`GQA vs MHA`):** `--n-kv-heads` equal to `n_heads` vs default GQA — compare val loss, throughput, and VRAM
- [ ] **Lesson 04 (`bench_kv_cache.py`):** Measure prefill vs decode tok/s and confirm exact cached/uncached match
- [ ] **Lesson 05 (`torch.compile on vs off`):** `--compile` vs `--no-compile` — compare throughput and MFU after warmup
- [ ] **Lesson 06 (`AdamW vs Muon`):** `--optim muon`, same steps and seed — compare val loss and convergence speed
- [ ] **First model you can try (`TinyStories`):** `--preset tiny --dataset tinystories --steps 700` — then open the run's **Rollouts** tab and use **Try your model** (or `scripts/generate.py --run <id>`) to have it continue a story
- [ ] **Longer run (optional):** 1,500–3,000 steps on FineWeb-Edu — watch coherent English emerge in **Rollouts**

## Milestone 2: Frontier architectures

- [ ] **Lesson 07 (`Dense vs Sparse MoE`):** `--n-experts 8 --top-k 2 --aux-loss-coef 0.01` — compare `val_loss` at matched active parameters
- [ ] **Lesson 07 (`Expert collapse`):** `--n-experts 8 --top-k 2 --aux-loss-coef 0.0` — watch `expert_max_load` climb without load balancing
- [ ] **Lesson 08 (`GQA vs MLA`):** `--attn-type mla --kv-lora-rank 128` — compare val loss at `3.2×` smaller KV cache

## Milestone 3: RL foundations (PPO)

- [ ] **Lesson 09 (`PPO baseline`):** `scripts/train_ppo.py --clip-eps 0.2 --ent-coef 0.01` — solve CartPole (`500/500`) in seconds
- [ ] **Lesson 09 (`No PPO clipping`):** `--clip-eps 10.0 --lr 0.002` — observe KL spikes and instability without trust-region clipping
- [ ] **Lesson 09 (`Zero entropy bonus`):** `--ent-coef 0.0` — watch policy entropy drop earlier during training

## Milestone 4: Post-training, alignment, and model safety

- [ ] **Lesson 10 (`SFT masked vs unmasked`):** `scripts/train_sft.py` with default `-100` masking vs `--no-mask-prompt` — compare assistant-only `val_loss`, exact-match `pass_at_1`, and masked Rollouts
- [ ] **Lesson 11 (`LoRA vs Full-FT DPO`):** `scripts/train_dpo.py --lora-rank 8` vs `--lora-rank 0` — compare `reward_margin`, `pass_at_1`, and trainable parameter count
- [ ] **Lesson 11 (`DPO β ablation`):** `scripts/train_dpo.py --beta 0.01` vs `--beta 0.1` — watch `log_ratio_drift` climb when the reference tether weakens

## Planned roadmap (upcoming lessons)

### Milestone 4 (continued): RLVR and model safety
- [ ] **Lesson 12 · RLVR and GRPO:** group-relative advantages (no value head), deterministic verifiers, multi-turn tool rollouts
- [ ] **Lesson 13 · Model safety, reward hacking, and alignment failures:** reward hacking / specification gaming, KL drift & sycophancy, refusal vs helpfulness tradeoffs, prompt-injection / tool-output boundaries, and basic activation probing

### Milestone 5: Frontier upgrades and multi-GPU scaling
- [ ] **Lesson 14 · Modern residual, attention, and loop hybrids:** multi-stream residuals (`mHC`, as detailed in [Reflection AI's Beam 2 write-up](https://reflection.ai/blog/pretraining-beam2)), interleaved local (sliding-window) + global attention, and **Looped Transformers** (weight-tied recurrent depth, as used in [Thinking Machines' Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/))
- [ ] **Lesson 15 · Multi-Token Prediction (MTP), `MuonH`, aux-loss-free MoE, and BPB:** MTP heads & speculative decoding (`GLAD-MTP` / DeepSeek MTP), weight-norm-constrained Muon (`MuonH`), dynamic router bias without `aux_loss`, native low-bit training notes (`NVFP4`/`MXFP8`), and tokenizer-independent Bits-per-Byte (`BPB`) evaluation
- [ ] **Lesson 16 · Multi-GPU scaling:** DDP vs FSDP2 (weight, gradient, and optimizer sharding)
