# StepZero Lab Notebook

Log every experiment in a few lines: **hypothesis → config delta → curves / MFU / VRAM → what surprised you**.

## Hardware baseline

Run `PYTHONPATH=. python scripts/bench_gpu.py` (or click **Run** in Lesson 06) and record your machine here so every MFU number has an accurate denominator:

- **GPU:** *(e.g. RTX 5090 32 GB, RTX 4090 24 GB, Apple M3 Max)*
- **Peak GEMM in your training precision:** *(e.g. `230.9 TFLOPS` BF16 on RTX 5090)*

## Milestone 1: Modern dense LLM

- [ ] **Lesson 01 (`verify_model.py`):** Confirm parameter breakdown and step-0 random loss `≈ ln(50,304) = 10.83`
- [ ] **Lesson 02 (`Three tokenizers`):** `scripts/train_tokenizer.py --vocab-size 256`, `1024`, and `4096` — compare `val_loss` (nats per token) with `bits_per_byte` and note which one ranks the models correctly
- [ ] **Lesson 03 (`QK-Norm on vs off`):** `--no-qk-norm --lr 0.002` — observe `grad_norm` and loss spikes at high LR
- [ ] **Lesson 04 (`GQA vs MHA`):** `--n-kv-heads` equal to `n_heads` vs default GQA — compare val loss, throughput, and VRAM
- [ ] **Lesson 05 (`bench_kv_cache.py`):** Measure prefill vs decode tok/s and confirm exact cached/uncached match
- [ ] **Lesson 06 (`torch.compile on vs off`):** `--compile` vs `--no-compile` — compare throughput and MFU after warmup
- [ ] **Lesson 07 (`AdamW vs Muon`):** `--optim muon`, same steps and seed — compare val loss and convergence speed
- [ ] **First model you can try (`TinyStories`):** `--preset tiny --dataset tinystories --steps 700` — then open the run's **Rollouts** tab and use **Try your model** (or `scripts/generate.py --run <id>`) to have it continue a story
- [ ] **Longer run (optional):** 1,500–3,000 steps on FineWeb-Edu — watch coherent English emerge in **Rollouts**

## Milestone 2: Frontier architectures

- [ ] **Lesson 08 (`Dense vs Sparse MoE`):** `--n-experts 8 --top-k 2 --aux-loss-coef 0.01` — compare `val_loss` at matched active parameters
- [ ] **Lesson 08 (`Expert collapse`):** `--n-experts 8 --top-k 2 --aux-loss-coef 0.0` — watch `expert_max_load` climb without load balancing
- [ ] **Lesson 09 (`GQA vs MLA`):** `--attn-type mla --kv-lora-rank 128` — compare val loss at `3.2×` smaller KV cache

## Milestone 3: RL foundations (PPO)

- [ ] **Lesson 10 (`PPO baseline`):** `scripts/train_ppo.py --clip-eps 0.2 --ent-coef 0.01` — solve CartPole (`500/500`) in seconds
- [ ] **Lesson 10 (`No PPO clipping`):** `--clip-eps 10.0 --lr 0.002` — observe KL spikes and instability without trust-region clipping
- [ ] **Lesson 10 (`Zero entropy bonus`):** `--ent-coef 0.0` — watch policy entropy drop earlier during training

## Milestone 4: Post-training, alignment, and model safety

- [ ] **Lesson 11 (`SFT masked vs unmasked`):** `scripts/train_sft.py` with default `-100` masking vs `--no-mask-prompt` — compare assistant-only `val_loss`, exact-match `pass_at_1`, and masked Rollouts
- [ ] **Lesson 11 (`Fine-tune your pretrained model`):** `scripts/train_instruct.py` vs `--init-from scratch` — compare `follows_request` on topics neither model was asked for in training
- [ ] **Lesson 12 (`LoRA vs Full-FT DPO`):** `scripts/train_dpo.py --lora-rank 8` vs `--lora-rank 0` — compare `reward_margin`, `pass_at_1`, and trainable parameter count
- [ ] **Lesson 12 (`DPO β ablation`):** `scripts/train_dpo.py --beta 0.01` vs `--beta 0.1` — watch `log_ratio_drift` climb when the reference tether weakens
- [ ] **Lesson 13 (`GRPO vs its ablations`):** `scripts/train_grpo.py`, then `--no-baseline`, `--group-size 2`, and `--beta 0` — compare `pass_at_1`, `mixed_groups`, and `kl`
- [ ] **Lesson 13 (`BF16 sampler`):** `scripts/train_grpo.py --sampler-precision bf16` — compare `mismatch_abs` and `mismatch_kl` with the baseline
- [ ] **Lesson 14 (`Gamed verifier`):** `scripts/train_grpo.py --verifier lenient` — watch verifier reward sit near `1.0` while `pass_at_1` does not improve
- [ ] **Lesson 14 (`Injection and refusal ablation`):** `scripts/train_safety.py --variant user-only`, `refusal`, and `boundary` — compare the table at the end of each run's Logs, as trained and with refusal ablated

## Milestone 5: Evaluation

- [ ] **Lesson 15 (`One model, six scores`):** `scripts/eval_study.py --seed 42` and `--seed 7` — read the table at the end of Logs and compare the 1,000-question and 20-question curves
- [ ] **Lesson 15 (`Leaked test set`):** `scripts/eval_study.py --leak` — compare `public_acc` with `fresh_acc`

## Milestone 6: Data and newer architectures

- [ ] **Lesson 16 (`Clean, dirty, cleaned`):** `scripts/data_study.py --variant clean`, `dirty`, and `cleaned` — compare training loss with validation loss on clean stories, and read what the filters removed in Logs
- [ ] **Lesson 17 (`Local attention`):** `scripts/train_m1.py --preset tiny --dataset tinystories --steps 700 --local-window 64 --global-every 3` — compare `val_loss` with the same run without the flags
- [ ] **Lesson 17 (`Loops`):** add `--n-loops 3` — same parameters, 14 layer applications; watch `loop_gate` rise from 0
- [ ] **Lesson 17 (`Residual streams`):** add `--n-streams 4` — watch `stream_mixing` and the throughput cost

Speculative decoding, multi-token prediction (GLAD-MTP), loss-free MoE balancing, low-bit weights (NVFP4, MXFP8), multi-GPU training, and norm-constrained optimizers (MuonH) are covered as reading with interactive visuals in `docs/beyond-stepzero.md`, not as lessons. The same page covers long-run training infrastructure, serving many requests, training-inference mismatch, and training agents in real environments as reading only.
