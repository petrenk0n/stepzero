# Lesson 08: Multi-Head Latent Attention (MLA)

**Files:** `lab/model.py` (`MultiHeadLatentAttention`, `MLACache`), `scripts/train_m1.py`

In Lesson 03, Grouped-Query Attention (GQA) shrank the inference KV cache by sharing fewer Key/Value heads across Query heads (`3×` smaller than MHA in our model). **Multi-Head Latent Attention (MLA)**—introduced in DeepSeek-V2 and DeepSeek-V3—pushes KV-cache compression much further by caching a single **low-rank compressed latent vector** per token instead of separate per-head `K` and `V` tensors.

## 1. The core idea: cache the bottleneck, not the heads

Even with GQA (`4` KV heads × `head_dim = 64`), every token at every layer still caches `2 × 4 × 64 = 512` floats (`K` and `V`). At 32k–128k context and large batch sizes, that cache eats tens of gigabytes of VRAM and bottlenecks decode bandwidth.

MLA compresses the token vector `x` down into a single narrow **latent vector `c_kv`** (`kv_lora_rank = 128` in our model), caches **only `c_kv`** (plus one tiny shared RoPE key), and expands `c_kv` back into **all `12` full-expressivity heads** via learned up-projections `w_uk` and `w_uv`:

```mermaid
flowchart LR
    X["x (B, T, 768)"] --> DKV["w_dkv → RMSNorm<br/>c_kv (B, T, 128)"]
    X --> KR["w_kr → RoPE<br/>k_rope (B, T, 32)"]
    DKV --> Cache["MLACache<br/>stores ONLY 128 + 32 = 160 floats"]
    KR --> Cache
    Cache --> Up["w_uk, w_uv expand to all 12 heads"]
    Up --> SDPA["Flash SDPA"]
```

Compare what gets cached per token, per layer on our `small` preset (`12` Q heads, `head_dim = 64`):

| Attention | What is cached per token per layer | Floats / tok / layer | Reduction vs MHA |
| --- | --- | --- | --- |
| **MHA** (`12` KV heads) | `12` K heads + `12` V heads | `1,536` | `1.0×` |
| **GQA** (`4` KV heads) | `4` K heads + `4` V heads | `512` | `3.0×` |
| **MLA** (`rank=128, rope=32`) | `c_kv (128)` + shared `k_rope (32)` | **`160`** | **`9.6×`** (`3.2×` smaller than GQA) |

## 2. Why MLA needs decoupled RoPE

There is one subtle catch with compressing `K` into `c_kv`: **RoPE is position-dependent**.

If you applied RoPE *after* multiplying `c_kv` by `w_uk`, you could no longer fold `w_uk` into the query projection during fast inference (because the position-dependent rotation matrix sits in between `wq` and `w_uk`). If you skipped RoPE altogether, attention would lose relative position awareness.

DeepSeek's fix is **Decoupled RoPE**: split each head's `head_dim = 64` into two clean subspaces:
- **Content subspace (`nope_dim = 32`, no RoPE):** comes from the compressed latent $c_t^{\text{KV}}$ via $W^{UK}$ and $W^{Q,\text{nope}}$.
- **Position subspace (`rope_dim = 32`, with RoPE):** per-head $q_t^R$ and a **single shared $k_t^R$** across all heads, rotated by token position with `apply_rope()`:

$$
c_t^{\text{KV}} = \text{RMSNorm}\!\left(W^{DKV} x_t\right) \in \mathbb{R}^{d_c}, \qquad k_t^{R} = \text{RoPE}\!\left(W^{KR} x_t\right) \in \mathbb{R}^{d_r}
$$

Then concatenate them (`q = cat([q_nope, q_rope])`, `k = cat([k_nope, k_rope])`) right before Flash SDPA:

```python
q_nope = self.wq_nope(x).view(b, t, self.n_heads, self.nope_dim).transpose(1, 2)
q_rope = apply_rope(self.wq_rope(x).view(b, t, self.n_heads, self.rope_dim).transpose(1, 2), cos, sin)

c_kv = self.kv_norm(self.w_dkv(x))                       # (B, T, kv_lora_rank)
k_rope = apply_rope(self.w_kr(x).view(b, 1, t, self.rope_dim), cos, sin).squeeze(1)

if kv_cache is not None:
    c_kv, k_rope = kv_cache.update(self.layer_idx, c_kv, k_rope)

k_nope = self.w_uk(c_kv).view(b, total_t, self.n_heads, self.nope_dim).transpose(1, 2)
v = self.w_uv(c_kv).view(b, total_t, self.n_heads, self.head_dim).transpose(1, 2)
k_rope_h = k_rope[:, None, :, :].expand(b, self.n_heads, total_t, self.rope_dim)

q = torch.cat((q_nope, q_rope), dim=-1)
k = torch.cat((k_nope, k_rope_h), dim=-1)
```

In production serving engines (like DeepSeek's inference stack), the linear up-projection `w_uk` can even be **absorbed directly into `wq_nope`** (`q_nope @ w_uk` once on the current token), so attention computes `Q · c_kv` directly against the compressed cache without ever materializing `k_nope` in VRAM.

One difference in this lab: with `qk_norm` on (the default), `lab/model.py` also applies QK-Norm to each subspace (omitted from the snippet above). The norm on `k_nope` runs after `w_uk` and is not linear, so the absorption trick only applies as written when QK-Norm is off. The rope-side norms run before the rotation, because a learned gain applied after RoPE would break its relative-position property.

```widget
mla-cache
```

## 3. Run the GQA vs MLA ablation

Train the same model on the same data and seed twice—once with our default **GQA** (`4` KV heads, `512` cached floats/tok/layer) and once with **MLA** (`kv_lora_rank = 128`, `160` cached floats/tok/layer):

```run
kind: train_m1
name: m2-attn-gqa
optim: adamw
steps: 200
attn_type: gqa
```

```run
kind: train_m1
name: m2-attn-mla
optim: adamw
steps: 200
attn_type: mla
kv_lora_rank: 128
```

Select both runs in the sidebar and compare:
- **Metrics → Validation loss & Training loss:** MLA matches (and at larger scales often beats) GQA quality despite caching **3.2× fewer floats per token**, because `w_uk` and `w_uv` still give all `12` heads distinct projections.
- **Config:** inspect `model.attn_type`, `model.kv_lora_rank`, and `model.params_m`.

## 4. Check yourself

1. **MLA KV-cache formula:** On a 12-layer model with `kv_lora_rank = 128` and `rope_head_dim = 32`, how many floats per token per layer does `MLACache` store? Does increasing `n_heads` from `12` to `24` increase the `MLACache` size?

   <details>
   <summary>Show answer</summary>

   It stores **`128 + 32 = 160` floats per token per layer** (`c_kv` + the single shared `k_rope`). Increasing `n_heads` from `12` to `24` adds **zero bytes** to `MLACache` because both `c_kv` and `k_rope` are shared across all heads—only the up-projection matrices `w_uk` and `w_uv` grow.

   </details>

2. **Why decouple RoPE into `q_rope` / `k_rope`?** Why couldn't MLA just compress `x` into `c_kv`, expand `k = w_uk(c_kv)`, and apply standard RoPE to all `head_dim` dimensions of `k`?

   <details>
   <summary>Show answer</summary>

   Because RoPE applies a position-dependent rotation matrix `R_n` to `k`. If `R_n` sits after `w_uk`, then during inference `w_uk` can no longer be algebraically merged ("absorbed") into `wq`, forcing the server to decompress every cached token's `K` vector back to full head width at every decode step. Splitting out a small dedicated `k_rope` keeps the content path `c_kv` purely linear and absorbable.

   </details>

3. **Combining MoE + MLA:** Why do modern frontier architectures like DeepSeek-V3 pair **Sparse MoE** with **MLA** in the same model?

   <details>
   <summary>Show answer</summary>

   They attack the two opposite bottlenecks of large LLMs: **MoE** solves the **compute bottleneck** (scaling total model capacity without scaling active FLOPs per token), while **MLA** solves the **inference memory-bandwidth bottleneck** (shrinking the KV cache by ~10× vs MHA so long contexts and large serving batches fit in VRAM).

   </details>

## Further reading

- DeepSeek, [DeepSeek-V2](https://arxiv.org/abs/2405.04434). The paper that introduced MLA and decoupled RoPE.
- DeepSeek, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437). MLA combined with MoE at scale.
- Ainslie et al., [GQA](https://arxiv.org/abs/2305.13245). The baseline MLA is compared against.
