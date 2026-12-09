# Lesson 07: Mixture-of-Experts (MoE)

**Files:** `lab/model.py` (`MoELayer`, `Transformer.active_params`), `scripts/train_m1.py`

In a dense Transformer, every token runs through **100% of the weights**—so doubling the model's knowledge doubles both training FLOPs and inference latency. **Mixture-of-Experts (MoE)** breaks that coupling: you replace each layer's single large SwiGLU MLP with `E` smaller expert MLPs and let a learned **router** pick only the top `k` experts for each token.

## 1. Active vs total parameters

Remember from Lesson 01 that ~75% of a Transformer block's weights live in the SwiGLU MLP. MoE swaps that single MLP for a bank of experts (for example, `n_experts = 8`, `top_k = 2`), sizing each expert's hidden width to `d_ff / top_k` so each token still executes the **same active FLOPs** as the dense baseline while accessing **`4×` more MLP capacity**:

```mermaid
flowchart LR
    X["Token vector x<br/>(D = 768)"] --> R["Router Linear(D → 8)<br/>softmax → pick top-2"]
    R -->|"w1 = 0.62"| E2["Expert 2 (SwiGLU)"]
    R -->|"w2 = 0.38"| E5["Expert 5 (SwiGLU)"]
    R -.->|"skipped (6 experts)"| S["Experts 0,1,3,4,6,7"]
    E2 --> Sum["Weighted sum<br/>w1·E2(x) + w2·E5(x)"]
    E5 --> Sum
```

On our `small` preset (`12` layers, `d_model = 768`):
- **Dense baseline:** `114.15M` total parameters, `114.15M` active per token.
- **8-expert, top-2 MoE (`d_ff_expert = 1024`):** **`~284M` total parameters**, still **`~114M` active per token**.

That's why modern frontier models (DeepSeek-V3 671B / 37B active, Qwen3-MoE, Mixtral) can hold massive world knowledge while staying fast to serve—the tradeoff is **VRAM**, because all `E` experts still have to live in memory even when only `k` run per token.

## 2. Inside `MoELayer` (`lab/model.py`)

Here is the complete forward pass of `MoELayer` in `lab/model.py`:

```python
logits = self.router(x_flat)  # (N, E)
probs = F.softmax(logits.float(), dim=-1)
topk_probs, topk_idx = torch.topk(probs, self.top_k, dim=-1)  # (N, K)
if self.top_k == 1:
    topk_weights = topk_probs.to(x.dtype)
else:
    topk_weights = (topk_probs / topk_probs.sum(dim=-1, keepdim=True)).to(x.dtype)

# Switch load-balancing loss: E * sum(f_i * P_i); equals 1.0 under uniform routing
counts = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts).float()
f = counts / (n_tokens * self.top_k)
p_mean = probs.mean(dim=0)
self.last_aux_loss = self.n_experts * (f * p_mean).sum()

out = torch.zeros_like(x_flat)
for e, expert in enumerate(self.experts):
    token_idx, k_slot = torch.where(topk_idx == e)
    if token_idx.numel() == 0:
        continue
    y_e = expert(x_flat[token_idx])
    out.index_add_(0, token_idx, y_e * topk_weights[token_idx, k_slot, None])
```

Two details are easy to miss:
- **Renormalizing `topk_weights`:** after keeping only the top `k` probabilities, we divide by their sum so the chosen experts' weights add to `1.0`—otherwise the MLP output shrinks by the sum of the kept probabilities, which is less than `1`. (With `top_k = 1` the code skips this step: dividing one weight by itself always gives `1`, which would cut the router off from the language-model loss.)
- **Why `eval` ignores `aux_loss`:** during training, `Transformer.forward()` adds `aux_loss_coef * aux_mean` to the loss to guide the router. During validation (`eval_val_loss`), it computes pure cross-entropy so `val_loss` stays apples-to-apples comparable against dense models.

## 3. Expert collapse and the load-balancing loss

Without a balancing term, MoE routers suffer from a rich-get-richer feedback loop called **expert collapse**:
1. By random chance at step 0, Expert 1 gets slightly more tokens than the others.
2. Because it gets more gradient updates, Expert 1 improves faster than the idle experts.
3. The router notices Expert 1 produces lower loss and sends *even more* tokens to it—until 1–2 experts handle nearly all tokens and the other 6 experts stay dead weight.

The **Switch Transformer auxiliary loss** breaks that loop:

$$
\mathcal{L}_{\text{aux}} = E \sum_{i=1}^{E} f_i \, P_i
$$

- $f_i$ is the actual fraction of tokens routed to expert $i$.
- $P_i$ is the average router probability assigned to expert $i$.
- Under perfectly uniform routing ($f_i = P_i = 1/E$), $\mathcal{L}_{\text{aux}} = E \cdot E \cdot (1/E^2) = 1.0$. If routing collapses onto one expert ($f_0 \approx 1, P_0 \approx 1$), $\mathcal{L}_{\text{aux}}$ shoots up toward $E$ (`8.0`), penalizing the router directly through $P_i$.

*(Note: some newer frontier models like DeepSeek-V3 replace `aux_loss` with an auxiliary-loss-free dynamic router bias—adjusting a tiny per-expert bias term after each step rather than adding a gradient term to the loss.)*

```widget
moe-router
```

## 4. Run the Dense vs MoE & collapse ablation

Run three `150`-step comparisons on the same data and seed:
1. **Dense baseline** (`114M` active / `114M` total on `small`),
2. **Balanced 8-expert, top-2 MoE** (`aux_loss_coef = 0.01`),
3. **Unbalanced MoE** (`aux_loss_coef = 0.0` — watch `expert_max_load` climb as routing collapses).

```run
kind: train_m1
name: m2-dense-base
optim: adamw
steps: 150
```

```run
kind: train_m1
name: m2-moe-8e-k2
optim: adamw
steps: 150
n_experts: 8
top_k: 2
aux_loss_coef: 0.01
```

```run
kind: train_m1
name: m2-moe-no-aux
optim: adamw
steps: 150
n_experts: 8
top_k: 2
aux_loss_coef: 0.0
```

Overlay all three in **Metrics** and inspect:
- **Validation loss:** compare `m2-moe-8e-k2` against `m2-dense-base` at the same active parameter budget.
- **MoE load-balance loss (`aux_loss`) & Busiest expert share (`expert_max_load`):** watch `m2-moe-8e-k2` hold near uniform (`1 / 8 = 0.125`) while `m2-moe-no-aux` drifts upward.
- **Config:** check `model.params_m` vs `model.active_params_m`.

## 5. Check yourself

1. **Why MoE still needs more VRAM:** An 8-expert, top-2 MoE runs only 25% of its MLP weights per token. Why does it still take significantly more GPU VRAM than the matched-FLOPs dense baseline?

   <details>
   <summary>Show answer</summary>

   Because **all 8 experts' weights, gradients, and optimizer states must stay resident in VRAM** at all times—any token in the next batch could route to any expert. Sparsity saves compute (FLOPs/token), not parameter memory.

   </details>

2. **Minimum value of Switch `aux_loss`:** For `n_experts = 8`, what is the value of `E · Σ(f_i · P_i)` when tokens and router probabilities are distributed completely evenly across all 8 experts? What happens if all tokens collapse onto a single expert?

   <details>
   <summary>Show answer</summary>

   When perfectly balanced (`f_i = P_i = 1/8` for all 8 experts), `aux_loss = 8 × 8 × (1/64) = 1.0`. If all tokens and probability mass collapse onto 1 expert (`f_0 = P_0 = 1`), `aux_loss = 8 × 1 = 8.0`.

   </details>

3. **Why keep the router on AdamW when training with Muon?** In `lab/optim.py`, `build_optimizers()` excludes `"router"` from Muon and puts it on AdamW. Why?

   <details>
   <summary>Show answer</summary>

   The router is a tiny, highly rectangular gate (`d_model × n_experts`, e.g. `768 × 8`) whose columns directly compete via softmax to balance traffic across experts. Orthogonalizing its update with Muon distorts those relative gate scales; keeping it on AdamW preserves smooth, stable routing.

   </details>

## Further reading

- Fedus et al., [Switch Transformers](https://arxiv.org/abs/2101.03961). Top-1 routing and the load-balancing loss used in this lesson.
- DeepSeek, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437). A production MoE model.
- Wang et al., [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664). Balancing with a per-expert bias instead of an extra loss.
- Hugging Face, [Mixture of Experts Explained](https://huggingface.co/blog/moe). A readable overview with history.
