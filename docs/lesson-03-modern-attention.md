# Lesson 03: Modern attention

**Files:** `lab/model.py` (`precompute_rope`, `apply_rope`, `GroupedQueryAttention`)

Attention is the only place in a Transformer where tokens talk to each other—MLPs process each token completely independently. Most modern decoder-only LLMs (Llama 3, Qwen, Gemma, Mistral) combine three upgrades over the 2017 attention block: **RoPE**, **Grouped-Query Attention (GQA)**, and **Flash SDPA** (while DeepSeek-V2/V3 push KV compression further with MLA, covered in Lesson 08).

## 1. What attention actually computes

For each token vector `x` in the residual stream, attention projects it into three roles:
- **Query (`Q`):** what this token is looking for.
- **Key (`K`):** what this token advertises to other tokens.
- **Value (`V`):** the information this token passes forward if selected.

Each token at position $m$ scores every earlier token $n \le m$ using the scaled dot product, applies softmax to turn those scores into weights summing to $1$, and returns the weighted sum of $V$:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M_{\text{causal}}\right) V
$$

The **causal mask** ($M_{\text{causal}}$ sets future positions $n > m$ to $-\infty$) prevents a token from peeking ahead during training.

Here is the exact path inside `GroupedQueryAttention.forward()` (`lab/model.py`):

```mermaid
flowchart LR
    X["x<br/>(B, T, D)"] --> P["wq / wk / wv<br/>split into heads"]
    P --> N["QK-Norm<br/>(RMSNorm on Q, K)"]
    N --> R["RoPE<br/>rotate Q, K by pos"]
    R --> C["KVCache<br/>(inference only)"]
    C --> S["Flash SDPA<br/>is_causal, enable_gqa"]
    S --> O["wo<br/>(B, T, D)"]
```

## 2. RoPE: position by rotation

On its own, attention has no notion of order. Without position information, the score between `"dog"` and `"bites"` is the same in `"dog bites man"` and `"man bites dog"`, so the model cannot tell who bit whom.

Early models added a learned position vector onto `tok_emb`. Modern LLMs use **Rotary Positional Embeddings (RoPE)** instead: split each head's `head_dim` into `head_dim / 2` pairs of numbers `(x1, x2)` and rotate each 2D pair by an angle proportional to its token position `pos`.

```python
def precompute_rope(seq_len: int, head_dim: int, theta: float = 10_000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos = torch.arange(seq_len).float()
    angles = torch.outer(pos, freqs)  # (T, head_dim/2)
    return torch.cos(angles), torch.sin(angles)

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out_even = x1 * cos - x2 * sin
    out_odd = x1 * sin + x2 * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)
```

Why rotation works so well:
- **Exact relative distance:** when $Q$ at position $m$ is rotated by $m\omega$ and $K$ at position $n$ is rotated by $n\omega$, their inner product depends **only on $(m - n)$** (asserted directly in `tests/test_model.py`):

$$
\langle R_m q,\; R_n k \rangle = q^\top R_{n - m} k
$$

  Token 10 attending to token 7 sees the same geometric relationship as token 500 attending to token 497.
- **Multi-scale clocks:** early pairs rotate quickly (`ω ≈ 1`, sharp local syntax over 1–5 tokens), while later pairs rotate slowly (`ω ≈ 1/10000`, coarse long-range document structure).
- **Zero extra parameters:** `rope_cos` and `rope_sin` are deterministic buffers—nothing to learn or store in checkpoints.

## 3. Grouped-Query Attention (GQA)

In classic **Multi-Head Attention (MHA)**, if you have `12` Query heads, you also compute and cache `12` Key heads and `12` Value heads. During autoregressive generation, reading that KV cache from GPU memory for every single generated token is the main speed bottleneck.

**Grouped-Query Attention (GQA)** keeps all `12` Query heads, but shares a smaller number of Key/Value heads across groups of queries:
- **MHA (`n_kv_heads = n_heads`):** `12` Q heads, `12` KV heads (`1:1`). Largest KV cache.
- **GQA (`n_kv_heads = 4` in our `small` preset):** `12` Q heads share `4` KV heads (`3:1`). **3× smaller KV cache** with almost identical loss.
- **MQA (`n_kv_heads = 1`):** all `12` Q heads share `1` KV head (`12:1`). Smallest KV cache, slight quality tradeoff.

```widget
rope-gqa
```

Notice how `lab/model.py` implements GQA without wasting memory duplicating `K` and `V`:

```python
q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)     # (B, H, T, D)
k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B, Hkv, T, D)
v = self.wv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
...
y = F.scaled_dot_product_attention(
    q, k, v, is_causal=is_causal, enable_gqa=(self.n_rep > 1)
)
```

Passing `enable_gqa=True` tells PyTorch's FlashAttention kernel to index each shared KV head directly on-chip rather than calling `repeat_interleave` to materialize full-size copies in VRAM.

## 4. Flash SDPA: why attention fits in VRAM

Written naively in PyTorch, attention computes `scores = (q @ k.transpose(-2, -1)) / sqrt(d)`, which materializes a `(B, H, T, T)` matrix in GPU VRAM. Doubling context length `T` quadruples attention memory (`O(T²)`).

`F.scaled_dot_product_attention` dispatches to **FlashAttention** on CUDA GPUs. It computes the **same mathematical output** by tiling `Q`, `K`, and `V` into small blocks that stay inside ultra-fast on-chip SRAM, running an online softmax as blocks stream past—cutting attention memory from `O(T²)` down to `O(T)` and running several times faster because it avoids round-tripping the huge score matrix to HBM VRAM.

## 5. Run the GQA vs MHA ablation

Train two identical models on the same data and seed, changing only `n_kv_heads`—one using our default GQA ratio, and one using full MHA (`n_kv_heads = n_heads`). Run both cards below and compare them in **Metrics** and **Config**:

```run
kind: train_m1
name: m1-attn-gqa
optim: adamw
steps: 200
```

```run
kind: train_m1
name: m1-attn-mha
optim: adamw
steps: 200
n_kv_heads: mha
```

Select both runs in the sidebar and check:
- **Metrics → Validation loss & Training loss:** how close is GQA to full MHA even with 3× fewer KV heads?
- **Metrics → Throughput & Peak VRAM:** compare `tok/s` and memory footprint.
- **Config:** check `model.n_kv_heads` and `model.params_m` to see the exact architectural delta.

## 6. Check yourself

1. **RoPE invariance:** You shift both a Query token at position `m = 12` and a Key token at position `n = 5` forward by 100 tokens (`m = 112`, `n = 105`). What happens to their RoPE-rotated dot product `Q_m · K_n`?

   <details>
   <summary>Show answer</summary>

   It stays **identical**. Rotating `Q` by `m·ω` and `K` by `n·ω` shifts their angle difference to `(m - n)·ω`. Since `(112 - 105) = (12 - 5) = 7`, the relative angle and dot product do not change at all.

   </details>

2. **Why `enable_gqa=True` matters:** In `GroupedQueryAttention`, why pass `enable_gqa=True` to `F.scaled_dot_product_attention` instead of doing `k = k.repeat_interleave(n_rep, dim=1)` before calling attention?

   <details>
   <summary>Show answer</summary>

   `repeat_interleave` allocates and writes `n_rep` full copies of `K` and `V` in GPU VRAM (wasting memory and bandwidth). `enable_gqa=True` lets the fused Flash SDPA kernel read each shared KV head directly without materializing duplicate tensors.

   </details>

3. **KV-cache scaling:** Suppose you double `n_kv_heads` from `4` to `8` on a 12-layer model (keeping `n_heads = 16`, `d_model = 1024`, `seq_len = 4096`). What happens to the inference KV-cache memory per request?

   <details>
   <summary>Show answer</summary>

   It **doubles** (`2×`). KV-cache size is `2 × n_layers × B × n_kv_heads × seq_len × head_dim × bytes_per_elem`, which scales linearly with `n_kv_heads` (and is completely independent of `n_heads` once `head_dim` is fixed).

   </details>

## Further reading

- Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864). The RoPE paper.
- Ainslie et al., [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245). The GQA paper.
- Dao et al., [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135).
- Lilian Weng, [The Transformer Family Version 2.0](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/). A survey of attention and position-encoding variants.
