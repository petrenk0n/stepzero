# Lesson 02: Training stability

**Files:** `lab/model.py` (`RMSNorm`, `GroupedQueryAttention`, `TransformerBlock`, `Transformer.__init__`)

Deep Transformers fail silently before they fail loudly. By the time your loss curve turns into `NaN`, activation scales and attention logits have usually been drifting for hundreds of steps. This lesson walks through the three mechanisms in `lab/model.py` that keep training stable at high learning rates.

## 1. Why deep models blow up

Every layer in our model reads from and writes back into a shared `(B, T, D)` vector called the **residual stream**:

```python
x = x + self.attn(self.norm1(x), cos, sin, kv_cache)
x = x + self.mlp(self.norm2(x))
```

In a 12-layer model, `24` sublayers add their outputs onto `x`. In an 80-layer model, `160` sublayers do. If each sublayer adds an independent signal with variance `1`, the stream's variance grows linearly with depth (`1 + 2L`). Unchecked, activations become huge, softmax saturates to hard `0`s and `1`s, and gradients either vanish or explode.

Modern LLMs also put normalization **before** each sublayer (**Pre-Norm**) instead of after the residual add (**Post-Norm** from the 2017 Transformer):

```mermaid
flowchart LR
    subgraph Post["Post-Norm (2017)"]
        direction LR
        P1["x"] --> P2["x + Block(x)"] --> P3["Norm"]
    end
    subgraph Pre["Pre-Norm (lab/model.py)"]
        direction LR
        R1["x"] --> R2["x + Block(RMSNorm(x))"]
    end
```

With **Pre-Norm**, the backward pass has an unobstructed highway straight from the final loss back to `tok_emb` through every `+` node, so training is far less sensitive to learning-rate warmup. (`scripts/train_m1.py` still uses a short 25-step warmup.)

## 2. RMSNorm and fp32 upcasting

Instead of classic LayerNorm (which subtracts the mean, divides by standard deviation, and adds a learned bias), modern Transformers use **RMSNorm**—it only rescales each token vector by its root-mean-square magnitude:

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{D}\sum_{i=1}^{D} x_i^2 + \varepsilon}} \odot \gamma
$$

```python
class RMSNorm(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Upcast to fp32 for variance stability, then cast back
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)
```

Two details matter here:
- **No mean subtraction, no bias:** dropping both gives the same stability as LayerNorm with fewer memory reads and slightly faster kernels.
- **`x.float()` upcasting:** during BF16/FP16 training, squaring activations (`x.pow(2)`) in 16-bit precision loses accuracy and can underflow or overflow. Upcasting to fp32 inside the norm costs almost nothing and eliminates a common source of silent `NaN`s.

## 3. Residual initialization scaling (`1 / sqrt(2L)`)

At step 0, weights are initialized with `std = 0.02`. Without adjustment, adding `2L` sublayers into the residual stream still multiplies initial activation variance by `2L`.

In `Transformer.__init__` (`lab/model.py`), we scale only the two matrices in each block that **write back** into the residual stream—`attn.wo` and `mlp.w_down`—by $1 / \sqrt{2L}$:

$$
\sigma_{\text{resid}} = \frac{0.02}{\sqrt{2L}}
$$

```python
self.apply(self._init_weights)
# Scale residual projections by 1/sqrt(2*n_layers) for clean initial variance
resid_std = 0.02 / math.sqrt(2 * cfg.n_layers)
for block in self.blocks:
    nn.init.normal_(block.attn.wo.weight, mean=0.0, std=resid_std)
    nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=resid_std)
```

Because each branch now contributes variance proportional to `1 / (2L)`, summing `2L` branches adds total variance `2L × (1 / 2L) = 1`. Layer 12 starts at roughly the same activation scale as layer 1, and step-0 loss lands right at `ln(vocab_size) ≈ 10.83`.

## 4. QK-Norm: stopping attention logit spikes

Pre-Norm and `1 / sqrt(2L)` keep step 0 clean, but another failure mode shows up **mid-training**—especially at higher learning rates or larger scales.

Inside attention, scores come from the dot product `Q · K / sqrt(head_dim)`. As `wq` and `wk` weights grow during training, those dot products grow quadratically with weight magnitude. Once a few attention logits climb into the tens or hundreds, softmax collapses onto a single token (`[0, 0, ..., 1.0, ..., 0]`), attention entropy drops near zero, and `grad_norm` spikes.

**QK-Norm** (used in Qwen3, Gemma 3, and ViT-22B) applies `RMSNorm` to `Q` and `K` per head right before RoPE:

```python
if self.q_norm is not None:
    q = self.q_norm(q)
    k = self.k_norm(k)

q = apply_rope(q, cos, sin)
k = apply_rope(k, cos, sin)
```

Normalizing `Q` and `K` keeps their magnitudes bounded no matter how large `wq` and `wk` grow, allowing higher learning rates without loss spikes.

```widget
stability-lab
```

## 5. Run the QK-Norm ablation

Stress-test the model at a high learning rate (`lr = 2e-3`, more than 3× our normal `6e-4`) twice—once with QK-Norm on, once with `--no-qk-norm`. Run both cards below (one after the other) and overlay them in **Metrics**:

```run
kind: train_m1
name: m1-highlr-qknorm
optim: adamw
lr: 0.002
steps: 200
qk_norm: true
```

```run
kind: train_m1
name: m1-highlr-no-qknorm
optim: adamw
lr: 0.002
steps: 200
qk_norm: false
```

Select both runs in the sidebar and check:
- **Metrics → Gradient norm & Training loss:** watch whether the `--no-qk-norm` run exhibits sharper `grad_norm` spikes or slower/noisier loss convergence at `lr = 2e-3`.
- **Config:** confirm `model.qk_norm` (`true` vs `false`) is the only difference between the two runs.

## 6. Check yourself

1. **Which matrices get `1 / sqrt(2L)` scaling?** Why does `Transformer.__init__` rescale `attn.wo` and `mlp.w_down`, rather than `attn.wq` or `mlp.w_gate`?

   <details>
   <summary>Show answer</summary>

   Because `attn.wo` and `mlp.w_down` are the final projections whose outputs are **added directly onto the residual stream** (`x = x + ...`). Scaling them down by `1 / sqrt(2L)` controls how much variance each sublayer injects into `x`, while leaving internal projections at standard scale.

   </details>

2. **Why `x.float()` in `RMSNorm`?** If the whole model trains in `bfloat16`, why do we cast `x` to `float32` inside `RMSNorm.forward` and then cast back?

   <details>
   <summary>Show answer</summary>

   `bfloat16` has only 7 mantissa bits of precision. Squaring values and averaging them across `d_model` in 16-bit can introduce rounding drift or overflow/underflow in the variance denominator. Doing the reduction in `float32` is nearly free (norms are memory-bound and tiny compared to matmuls) and keeps gradients numerically clean.

   </details>

3. **Diagnosing a spike:** Mid-way through a long run, you see `grad_norm` suddenly jump from `0.6` to `18.0` and `loss` jump from `3.1` to `6.4` before partially recovering. You didn't change the learning rate. What mechanism in attention commonly causes this, and which flag in `ModelConfig` mitigates it?

   <details>
   <summary>Show answer</summary>

   **Attention logit growth / entropy collapse**: `Q` and `K` magnitudes drift upward, making `Q · K` dot products huge so softmax collapses to a one-hot spike and produces massive gradients. Enabling **`qk_norm=True`** bounds `Q` and `K` norms before attention and prevents logit explosion.

   </details>

## Further reading

- Zhang and Sennrich, [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467). The RMSNorm paper.
- Xiong et al., [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745). Why Pre-Norm trains more stably than Post-Norm.
- Henry et al., [Query-Key Normalization for Transformers](https://arxiv.org/abs/2010.04245). The QK-Norm paper.
- Andrej Karpathy, [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU). Covers the `1/sqrt(2L)` residual init and checking step-0 loss.
