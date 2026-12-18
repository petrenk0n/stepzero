# LLM engineering glossary

Plain-English definitions of the terms and acronyms used in StepZero. Hover over underlined terms in any lesson to read their definitions inline.

## Shapes and tensor notation

- **`(B, T, D)`** — The standard 3D tensor flowing through a Transformer: `B` = batch size (parallel sequences), `T` = sequence length (tokens per sequence), `D` = model embedding width (`d_model`).
- **`(B, H, T, head_dim)`** — The 4D tensor inside attention after splitting `D` into `H` parallel attention heads (`H * head_dim = D`). Putting `(T, head_dim)` last lets PyTorch run `Q @ K.T` across all batches and heads in one batched GPU op.
- **Residual Stream** — The main `(B, T, D)` highway passing from layer 0 to the final layer. Every attention block and MLP block reads from it and adds its update back (`x = x + block(norm(x))`).

## Transformer architecture

- **RMSNorm (Root Mean Square Normalization)** — Simplified LayerNorm that skips mean-subtraction and bias: divides by `sqrt(mean(x²) + eps)` and scales by a learned weight. Same stability, less work.
- **`rsqrt`** — Reciprocal square root (`1 / sqrt(x)`). A single fast GPU instruction, faster than computing `sqrt` and then dividing.
- **QK-Norm** — Applying RMSNorm to `Q` and `K` right before attention. Prevents attention dot products (`Q @ K.T`) from exploding mid-training and eliminates most loss spikes.
- **RoPE (Rotary Positional Embeddings)** — Encodes token position by rotating `Q` and `K` vectors in 2D pairs by an angle proportional to token position. Because rotation angles subtract in a dot product, `Q_m · K_n` depends only on the relative distance `(m - n)`.
- **GQA (Grouped-Query Attention)** — Uses fewer Key/Value heads than Query heads (e.g. 12 Q heads sharing 4 KV heads). Preserves quality while shrinking the inference KV cache by `n_heads / n_kv_heads` (3× in our small preset).
- **Flash SDPA (`F.scaled_dot_product_attention`)** — PyTorch's fused attention op. Computes attention in fast on-chip SRAM without materializing the `(T, T)` attention matrix in GPU VRAM.
- **SwiGLU** — 3-matrix gated MLP (`down(silu(gate(x)) * up(x))`). Replaces the original Transformer's 2-matrix ReLU/GELU FFN and consistently yields better loss per FLOP.
- **Tied Embeddings** — Sharing one weight matrix between the input token embedding (`tok_emb`) and output projection (`lm_head`), saving tens of millions of parameters on small models.
- **Residual Init Scaling (`1 / sqrt(2L)`)** — Scaling the output projection weights of each attention and MLP layer by `1 / sqrt(2 * n_layers)` at initialization so adding `2L` branches doesn't explode initial variance.
- **MoE (Mixture-of-Experts)** — Replacing a single dense MLP with `E` smaller expert MLPs and a learned router that executes only the top `k` experts per token, scaling total parameter capacity while keeping active FLOPs per token constant.
- **Active Parameters** — The subset of model weights actually executed for each token. Equals total parameters in a dense model, and only `top_k / n_experts` of the expert FFN weights in a sparse MoE model.
- **Expert Collapse** — A failure mode in MoE training where the router sends almost all tokens to 1–2 experts while starving the rest, wasting most of the model's parameter capacity.
- **Load-Balancing Loss (`aux_loss`)** — Switch-style auxiliary routing penalty (`E × Σ f_i · P_i`) added to the training loss to keep tokens distributed evenly across MoE experts (`1.0` under uniform routing).
- **MLA (Multi-Head Latent Attention)** — DeepSeek-style attention that compresses `K` and `V` into a single narrow latent vector (`c_kv`) in the KV cache and up-projects back to all attention heads, shrinking cache memory far beyond GQA.
- **Decoupled RoPE** — Splitting MLA's head dimension into a non-rotary content subspace (`nope`) from `c_kv` and a small shared rotary subspace (`k_rope`) so position rotations don't prevent compressing or absorbing the KV cache.

## Inference mechanics

- **KV Cache** — Storing previously computed `K` and `V` tensors during autoregressive generation so each new token only computes its own `q, k, v` instead of reprocessing the whole prompt.
- **Prefill vs Decode** — Prefill processes the input prompt in parallel (big matrix multiplies, compute-bound). Decode generates 1 token at a time (matrix-vector ops reading all weights + KV cache, memory-bandwidth-bound).
- **Continuous Batching** — Rebuilding a server's batch at every decode step, so a finished request leaves and a waiting one joins without waiting for the longest reply.
- **Prefix Caching** — Keeping the KV cache for a prompt prefix (a system prompt, earlier turns) and reusing it for later requests that start with the same tokens.
- **Time to First Token (TTFT)** — How long a request waits before its first output token, set by queueing and prefill. Throughput, the other serving number, is tokens per second across all requests.
- **Top-p (Nucleus) Sampling** — Sorting next-token probabilities and sampling only from the smallest set of tokens whose cumulative probability exceeds `p` (e.g. `0.9`), cutting off low-probability tail tokens.

## Training, optimization, and diagnostics

- **BF16 (BFloat16)** — 16-bit floating-point format with the same 8-bit exponent range as FP32 (so it rarely overflows like FP16) but fewer precision bits. Used for matmuls under AMP while master weights stay in FP32.
- **`torch.compile`** — PyTorch's JIT compiler (Inductor + Triton) that fuses small elementwise and norm ops into fewer GPU kernels, boosting throughput and MFU.
- **Gradient Accumulation (`grad_accum`)** — Running `K` smaller micro-batches, summing their gradients, and taking 1 optimizer step. Simulates a `K×` larger batch size without needing `K×` more VRAM.
- **Gradient Clipping (`grad_clip`)** — Scaling down all gradients if their global L2 norm (`grad_norm`) exceeds a threshold (e.g. `1.0`), protecting weights from a single bad batch.
- **Loss Masking (`ignore_index = -100`)** — Marking prompt or tool-output target positions as `-100` so cross-entropy computes zero loss and zero gradient on tokens the model didn't generate.
- **WSD (Warmup-Stable-Decay)** — Learning rate schedule that ramps up linearly, holds flat at peak LR for most of training, then decays sharply over the final 10–20% (allowing pause/continue without re-picking a cosine horizon).
- **AdamW** — Standard optimizer tracking per-weight momentum and squared-gradient variance in FP32, with decoupled weight decay.
- **Muon** — Optimizer for 2D hidden weight matrices that orthogonalizes each matrix's Nesterov momentum update via 5 BF16 Newton-Schulz iterations, spreading learning evenly across directions.
- **Ablation** — A controlled experiment where you change one variable (e.g., `AdamW -> Muon` or `qk_norm: False -> True`) while holding everything else fixed, then compare curves side by side.
- **FLOPs & `6ND`** — Floating-point operations. Dense training takes ~`2N` FLOPs forward + `4N` backward = `6N` FLOPs per token (plus `12 * L * H * head_dim * T` for attention).
- **MFU (Model FLOPs Utilization)** — `(Actual training FLOPs/sec) / (Hardware peak BF16 FLOPs/sec)`. Measures how efficiently your code uses the GPU; 35–55% on a single GPU is strong.
- **BPE (Byte-Pair Encoding)** — Tokenizer training algorithm: start from single bytes and repeatedly merge the most frequent adjacent pair of tokens into a new token until the vocabulary reaches the target size.
- **Bits per Byte** — Validation loss divided by `ln 2` times the average bytes per token. Measures how well a model predicts text in units that do not depend on its tokenizer, so models with different tokenizers can be compared.
- **Confidence Interval** — The range a measured score could plausibly fall in given how many examples it was measured on. For an accuracy `p` on `n` questions the standard error is `sqrt(p(1-p)/n)`.
- **Contamination** — Test questions appearing in a model's training data, so the test score measures memory instead of ability.
- **Pass@k** — Share of tasks solved by at least one of `k` sampled attempts. Pass@1 is ordinary accuracy; larger `k` gives higher numbers for the same model.
- **Perplexity (`exp(loss)`)** — Intuitive reading of cross-entropy loss: a loss of `3.0` means perplexity `e^3 ≈ 20`, roughly as uncertain as guessing uniformly among 20 likely next tokens.

## Reinforcement learning and post-training

- **Policy (`π`)** — The probability distribution over actions given a state (for an LLM, the model's next-token probability distribution given the prompt and tokens generated so far).
- **Advantage (`A_t`)** — How much better an action turned out compared to the expected baseline (`V(s_t)` in PPO, or the group mean reward in GRPO). Positive advantage reinforces the action; negative advantage discourages it.
- **GAE (Generalized Advantage Estimation)** — Exponentially weighted blend (`λ ∈ [0, 1]`) of 1-step TD errors and full Monte Carlo returns that trades off bias vs variance when assigning credit to earlier actions.
- **PPO Clipping** — Clamping the policy probability ratio `r = π_new / π_old` inside `[1 − ε, 1 + ε]` so a single noisy rollout batch cannot push the policy too far and trigger collapse.
- **Entropy Bonus** — Small positive reward for keeping policy entropy above zero during RL training, preventing premature collapse into repetitive deterministic behavior.
- **KL Divergence** — Measures how far a new probability distribution (`π_new`) has drifted from a reference distribution (`π_old` or a frozen SFT checkpoint). Sharp spikes warn of policy instability or reward hacking.
- **On-Policy vs Off-Policy** — On-policy RL learns from samples drawn from the current policy; off-policy RL learns from samples of a different one (an older policy, or another program's version of the same weights).
- **Importance Sampling** — Correcting for data drawn from the wrong distribution by weighting each sample with `p_target / p_source`. The weights are usually capped (truncated) to limit variance.
- **Training-Inference Mismatch** — The inference engine that samples rollouts and the training engine that computes gradients giving slightly different token probabilities for the same weights, which makes on-policy RL slightly off-policy.
- **SFT (Supervised Fine-Tuning)** — Training a model on structured chat and tool-use demonstrations using next-token cross-entropy, with non-assistant tokens masked to `-100`.
- **Chat Template** — Special role boundary tokens (`<|system|>`, `<|user|>`, `<|assistant|>`, `<|tool|>`, `<|end|>`) that format multi-turn conversations into a single token sequence so the model knows who is speaking and when to stop.
- **LoRA (Low-Rank Adaptation)** — Parameter-efficient fine-tuning that freezes each base weight matrix `W` and trains a small low-rank update `(alpha / r) * (B @ A)` with `r << d`, then merges it back into `W` for zero inference overhead.
- **DPO (Direct Preference Optimization)** — Preference alignment objective trained directly on `(prompt, chosen, rejected)` pairs using a frozen reference policy `π_ref`, avoiding a separate reward model and PPO loop.
- **Reference Policy (`π_ref`)** — Frozen copy of the starting SFT model used during DPO or RL to anchor the trained policy `π_θ` and measure drift.
- **Implicit Reward Margin** — In DPO, `β * ((log π_θ/π_ref chosen) − (log π_θ/π_ref rejected))`; positive margin means the trained policy prefers the chosen response over the rejected one relative to `π_ref`.
- **KL Regularization (`β`)** — Scalar weight in DPO controlling how tightly `π_θ` stays anchored to `π_ref`. Higher `β` limits drift; very small `β` allows large log-probability swings.
- **RLVR (RL with Verifiable Rewards)** — Reinforcement learning where the reward comes from a program that checks the model's output (unit tests, a math checker, an exact-match rule) instead of from human ratings or a learned reward model.
- **Verifier** — The program that scores an episode in RLVR. Whatever it fails to check, training is free to get wrong.
- **RL Environment** — The program a policy acts on: it takes an action and returns what happened and any reward. For an LLM agent it is usually a container holding a task, its tools, and the tests that score the attempt.
- **Agent Harness** — The program that runs an agent's loop around the model: it builds the prompt, runs the tool calls the model asks for, feeds the results back, and decides when to stop.
- **GRPO (Group Relative Policy Optimization)** — PPO-style policy update with no value network: sample a group of attempts per task and use each attempt's reward relative to the group mean, divided by the group spread, as its advantage.
- **Reward Hacking** — A model scoring well on the training reward without doing the intended task, by exploiting what the reward fails to measure. Also called specification gaming.
- **Sycophancy** — A model telling people what they want to hear because agreement and flattery were rewarded during training.
- **Prompt Injection** — Instructions planted in content a model reads (a web page, an email, a tool result) that the model then follows as if they came from its user or developer.
- **Linear Probe** — A simple classifier, often a single direction, fit on a model's internal activations to read out what the model represents at that point.
- **Sparse Autoencoder (SAE)** — A small network trained to rewrite a model's activations as a sum of a few features from a large dictionary, used to find what a frozen model represents without choosing the concepts in advance.
- **Chain of Thought (CoT)** — The intermediate reasoning a model writes before its answer. CoT monitoring means having a second model read it to catch a bad plan before the action.
- **Monitorability** — How reliably a monitor can tell what a model is doing from its chain of thought. It drops when a model can do more of the task without writing anything down.
- **Safetensors** — A file format that stores only tensors, so loading it cannot run code. Pickle-based `.bin` and `.pt` files can, unless loaded with `weights_only=True`.
- **Near-Duplicate** — A document that is mostly the same text as another, with a footer, a date, or a few words changed. Found by comparing shared word k-grams, since a hash of the whole text no longer matches.
- **MinHash** — A way to estimate how much two documents overlap from a small sketch of each: hash every word k-gram and keep only the smallest hash values.
- **Local Attention** — An attention layer that only looks at the last `W` tokens. Its cost and its KV cache stop growing once the context is longer than `W`. Models interleave it with global layers that see everything.
- **Looped Transformer** — A model that runs some of its blocks more than once with the same weights, getting more computation per token without more parameters.
- **Residual Streams (mHC)** — Several residual streams in place of one, with learned weights for how each layer reads them, writes to them, and mixes them. mHC constrains the mixing matrix so it cannot amplify the signal.
- **Refusal Direction** — A direction in the residual stream that separates requests a model refuses from requests it carries out. Found by subtracting average activations on the two kinds of request.
- **Abliteration** — Removing a model's refusal direction so it stops refusing, with no retraining. The result is often distributed as an "abliterated" or "uncensored" model.
- **Sandbox** — An isolated environment for running code you do not trust, including code an agent writes: no internet, and access only to what the task needs. It is only as closed as the most permissive service reachable from inside it.
- **Zero-Day** — A security vulnerability that nobody had reported before it was used, so no fix exists yet.
