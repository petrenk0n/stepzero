# Lesson 07: Optimizers and learning-rate schedules

**Files:** `lab/optim.py` (`zeropower_via_newtonschulz5`, `Muon`, `build_optimizers`), `scripts/train_m1.py` (`get_lr_mult`)

Once backpropagation fills `.grad` on all 114M weights, the **optimizer** decides how to turn those gradients into weight updates, and the **learning-rate schedule** decides how large those steps are over the course of a run. This lesson compares `AdamW` with `Muon`, and a cosine schedule with `WSD`.

## 1. AdamW: adaptive step sizes per weight

Plain gradient descent (`w = w - lr * g`) uses the same learning rate for every weight in the network. That struggles on Transformers because rare token embeddings, attention projections, and layer norms have very different gradient scales.

**AdamW** keeps two `FP32` running averages for every weight:
- **First moment (`m`, `β1 = 0.9`):** exponential moving average of gradients (momentum, which smooths out noisy batches).
- **Second moment (`v`, `β2 = 0.95`):** exponential moving average of squared gradients. Dividing by `sqrt(v) + eps` gives quiet weights a boost and damps loud ones.
- **Decoupled weight decay (`0.1`):** pulls 2-D weight matrices toward zero so they do not grow without bound. 1-D norms and embeddings are skipped (`no_decay` in `build_optimizers`).

AdamW has two costs. Storing `m` and `v` in `FP32` takes `8` bytes per parameter (`~913 MB` for a 114M model). And it treats every scalar inside a weight matrix independently, although attention and MLP weights act as 2-D linear operators.

## 2. Muon: orthogonalizing 2-D weight updates

When a 2-D weight matrix receives a gradient `G`, most of the update's energy often concentrates in one or two dominant directions (singular vectors), while the other directions barely move.

**Muon** (MomentUm Orthogonalized by Newton-Schulz) takes the Nesterov momentum matrix $G$ and applies 5 iterations of a 5th-order Newton-Schulz polynomial (`zeropower_via_newtonschulz5` in `lab/optim.py`) to push all nonzero singular values toward $1$. The update becomes a roughly orthogonal matrix, so every direction moves by a similar amount:

$$
X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k, \qquad (a, b, c) = (3.4445,\; -4.7750,\; 2.0315)
$$

```python
def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    use_bf16 = g.device.type == "cuda" and torch.cuda.is_bf16_supported()
    x = g.bfloat16() if use_bf16 else g.float()
    if g.size(0) > g.size(1):
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    return x.T if g.size(0) > g.size(1) else x
```

Muon only applies to 2-D hidden Transformer block weights (`blocks.*.weight`). Embeddings, `lm_head`, and 1-D `RMSNorm` scales don't behave like square hidden projections, so `build_optimizers()` runs a hybrid setup:

```mermaid
flowchart LR
    P["model.named_parameters()"] -->|"2-D blocks.*.weight<br/>(wq, wk, wv, wo, SwiGLU)"| M["Muon<br/>lr=0.02 · momentum=0.95<br/>5 Newton-Schulz steps"]
    P -->|"tok_emb / lm_head<br/>& 1-D RMSNorm weights"| A["AdamW (no decay)<br/>lr=6e-4 · betas=(0.9, 0.95)"]
```

Muon also stores one momentum buffer per weight (`4N` bytes vs AdamW's `8N`), so it uses slightly less VRAM. In our runs it also converges faster.

## 3. Learning-rate schedules: `WSD` vs `Cosine`

One constant learning rate from step 0 to the end fails at both ends:
- Too high at step 0, and random weights destabilize before Adam's variance estimate warms up.
- Too high at the end, and weights bounce around the bottom of the loss valley instead of settling in.

`get_lr_mult()` in `scripts/train_m1.py` implements two schedules:

```python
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
```

- **Cosine:** decays smoothly from `1.0` to `0.1` across the entire run. A reliable choice when your total token budget is fixed ahead of time.
- **WSD (Warmup–Stable–Decay):** warms up, holds flat at `1.0` for `80%` of training, then decays linearly over the final `20%`. WSD suits long pretraining runs because you can keep extending the stable phase and branch off a short decay phase whenever you want a release checkpoint.

```widget
lr-schedule-lab
```

## 4. Run the `AdamW` vs `Muon` ablation

Run the same 114M (or `tiny`) model on the same data shard and seed twice, changing only `--optim`:

```run
kind: train_m1
name: m1-opt-adamw
optim: adamw
steps: 200
```

```run
kind: train_m1
name: m1-opt-muon
optim: muon
steps: 200
```

Select both runs in the sidebar and compare:
- **Metrics → Validation loss & Training loss:** watch how quickly `Muon` pulls ahead of `AdamW` on the same token budget (on a 700-step `tiny` TinyStories run on an RTX 5090, Muon finished at `2.07` validation loss against AdamW's `2.28`).
- **Metrics → Peak VRAM:** Muon uses slightly less memory because it keeps one momentum buffer instead of two.
- **Config:** verify `optim.name` is the only difference. (You can also test `WSD` vs `Cosine` by opening **+ New → Ablation & advanced options → LR schedule**.)

## 5. Check yourself

1. **Why hybrid Muon + AdamW?** Why does `build_optimizers()` keep `tok_emb`, `lm_head`, and `RMSNorm` weights on `AdamW` instead of putting every parameter in `Muon`?

   <details>
   <summary>Show answer</summary>

   `RMSNorm` weights are 1-D vectors (you can't orthogonalize a 1-D tensor). `tok_emb` receives sparse per-token lookup gradients, and although `lm_head` receives dense gradients across the full vocabulary, its rows still update with heavily Zipf-skewed token frequencies. AdamW's per-parameter adaptive scaling suits both better, and Muon is kept for the 2-D hidden block projections.

   </details>

2. **Why labs switched from Cosine to WSD:** What practical advantage does Warmup–Stable–Decay (WSD) have over a Cosine schedule for long pretraining runs?

   <details>
   <summary>Show answer</summary>

   A Cosine schedule bakes `total_steps` into the curve from step 1. If you decide mid-run to train on 2× more tokens, the learning rate has already decayed too far. With WSD, the model stays at peak learning rate on the stable plateau, so you can train as long as you want and spin off a short decay phase from any checkpoint.

   </details>

3. **Optimizer memory math:** Roughly how many gigabytes do AdamW's `m` and `v` states alone consume for a `1B`-parameter (`10^9`) model in `FP32`?

   <details>
   <summary>Show answer</summary>

   `8 GB` (`2` tensors × `4` bytes per `FP32` float × `10^9` parameters = `8 × 10^9` bytes), before counting weights, gradients, or activations.

   </details>

## Further reading

- Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). The AdamW paper.
- Keller Jordan, [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/). The original write-up, with the Newton-Schulz derivation.
- Liu et al., [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982). Muon tested at larger scale.
- Hägele et al., [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://arxiv.org/abs/2405.18392). The case for constant learning rate plus a short decay over cosine.
- Keller Jordan, [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt). The speedrun where many of these tricks were tested.
- Google Research, [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook).
