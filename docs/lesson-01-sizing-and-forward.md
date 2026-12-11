# Lesson 01: Sizing a model and the forward pass

**Files:** `lab/model.py` (`ModelConfig`, `Transformer.forward`)

## 1. Where the parameters live

Before any gradient step runs, you define a **`ModelConfig`**. Its numbers set:
1. The shape of every weight matrix in the model (and therefore the total parameter count).
2. How much VRAM the model uses during training and inference.
3. How fast it runs on your GPU's Tensor Cores.

The `114.15M` parameters in `lab/model.py` are distributed like this:

| Component | Shape / Formula | Params | Share |
| --- | --- | --- | --- |
| **Token Embeddings** (`tok_emb`) | `50,304 × 768` *(tied with `lm_head`)* | `38.63M` | `33.8%` |
| **12× Attention** (`wq, wk, wv, wo`) | `12 × (768×768 + 2×768×256 + 768×768)` | `18.87M` | `16.5%` |
| **12× SwiGLU MLP** (`gate, up, down`) | `12 × (3 × 768 × 2048)` | `56.62M` | `49.6%` |
| **RMSNorms** (25 norms total) | tiny 1D vectors | `0.02M` | `<0.1%` |

Two things to notice:
- Most of an LLM's "knowledge" lives in the MLPs (`~75%` of the Transformer block weights, `~50%` of the whole model).
- `seq_len`, `rope_theta`, and `norm_eps` add no parameters. They control context window, RoPE rotation speeds, and numerical stability.

```widget
model-sizer
```

## 2. Six rules for choosing `ModelConfig`

1. **Aspect Ratio (`d_model / n_layers ≈ 64 to 128`):**
   - Keeps models neither too deep-and-skinny (slow latency, unstable) nor too wide-and-shallow (weaker multi-step reasoning).
   - Ours: `768 / 12 = 64` · Llama 3 8B: `4096 / 32 = 128` · GPT-3 175B: `12288 / 96 = 128`.
2. **`head_dim` is almost always `64` or `128`:**
   - This is a convention more than a law: small models usually use `64`, and models of 7B and up usually use `128` (Llama 3 8B: `4096 / 32 = 128`). Once you pick `d_model`, `n_heads = d_model // head_dim`.
3. **GQA Ratio (`n_heads / n_kv_heads ≈ 3× to 8×`):**
   - `n_kv_heads` must evenly divide `n_heads`. Ours is `12 / 4 = 3×`; Llama 3 8B is `32 / 8 = 4×`; Llama 3 70B is `64 / 8 = 8×`.
4. **SwiGLU `d_ff ≈ (8/3) × d_model` (rounded to a multiple of 64/128):**
   - Original Transformers had 2 MLP matrices with `4 × d_model` (`2 × 4 = 8`). SwiGLU has 3 matrices (`gate, up, down`), so `(8/3)` keeps the same parameter budget (`3 × 8/3 = 8`). For `d_model = 768`, `768 × 8/3 = 2048` with no rounding.
5. **Pad dimensions to multiples of `64` or `128`:**
   - GPT-2's tokenizer has `50,257` tokens, but we set `vocab_size = 50,304` (`+47` unused slots) because `50,304` divides evenly by `64` and `128`. nanoGPT pads its vocabulary the same way. GPU kernels tend to run best on round sizes, though the gain from this one change is small.
6. **`tie_embeddings`:**
   - **Small models (<1B):** tie `tok_emb` and `lm_head` (otherwise embeddings eat half the model). **Large models (7B+):** untie them. Embeddings become a small share of total weights and untying slightly improves quality.

## 3. Walking through `Transformer.forward()` (`lab/model.py`)

```mermaid
flowchart LR
    I["Token IDs idx<br/>(B, T)"] --> E["tok_emb<br/>(B, T, 768)"]
    E --> B["12× TransformerBlock<br/>x = x + GQA(norm(x))<br/>x = x + SwiGLU(norm(x))<br/>stays (B, T, 768)"]
    B --> N["Final RMSNorm<br/>(B, T, 768)"]
    N --> H["lm_head (tied)<br/>(B, T, 50304)"]
    H --> L["Cross-Entropy Loss<br/>ignore -100"]
```

This 20-line method is the whole forward pass:

```python
# idx:     (B, T)        integer token IDs, e.g. (16, 1024)
# targets: (B, T)        same tokens shifted right by 1, with -100 where masked

x = self.tok_emb(idx)    # (B, T, D) = (16, 1024, 768)  <- enters the residual stream

for block in self.blocks:
    # Each block does:
    #   x = x + attn(norm1(x))
    #   x = x + mlp(norm2(x))
    x = block(x, cos, sin, kv_cache)   # shape NEVER changes: stays (B, T, D)

x = self.norm(x)         # final RMSNorm before projecting to vocabulary
logits = self.lm_head(x) # (B, T, vocab_size) = (16, 1024, 50304)

# Flatten (B, T) into one list of B*T token predictions and score against targets
loss = F.cross_entropy(
    logits.view(-1, logits.size(-1)),  # (B*T, vocab_size)
    targets.view(-1),                  # (B*T,)
    ignore_index=-100,                 # ignore masked prompt / tool tokens
)
```

### Why every LLM starts at loss ≈ `ln(vocab_size)`
At step 0, weights are random, so the model assigns roughly equal probability $1 / V$ to every token in the vocabulary ($V = 50{,}304$):

$$
\mathcal{L}_0 = -\ln\!\left(\frac{1}{V}\right) = \ln(50{,}304) \approx 10.83
$$

- **Sanity check:** If you launch a new pretraining run and step-0 loss is `2.0` or `45.0` instead of `~10.83`, something is broken (data leakage, bad init scale, or wrong loss calculation).

## 4. Verify on your hardware

Run `scripts/verify_model.py` below (or from the repo root in your terminal / coding agent) to see the parameter breakdown and step-0 random loss (`≈ 10.83`) on your device:

```run
kind: verify_model
preset: small
```

## 5. Check yourself

1. **Embedding math and step-0 loss:** You double `vocab_size` from `50,304` to `100,608` (keeping `d_model = 768` and `tie_embeddings = True`). Roughly how many million parameters did you add, and what should your step-0 loss start at now?

   <details>
   <summary>Show answer</summary>

   You added `50,304 × 768 ≈ 38.6M` parameters (counted once because `tok_emb` and `lm_head` are tied; if untied it would be `~77.3M`). At step 0, random weights spread probability uniformly across the vocabulary, so expected loss shifts from `ln(50,304) ≈ 10.83` up to `ln(100,608) ≈ 11.52` (a shift of `+ln(2) ≈ +0.693`).

   </details>

2. **SwiGLU width:** Why does `d_ff` use `8/3 × d_model` for SwiGLU instead of the classic `4 × d_model` from the original Transformer?

   <details>
   <summary>Show answer</summary>

   A classic Transformer MLP has 2 matrices (`up` and `down`), so `4 × d_model` uses `2 × 4 = 8` matrix-units of parameters. SwiGLU adds a third gating matrix (`gate`, `up`, `down`), so shrinking the hidden width to `(8/3) × d_model` keeps the same parameter budget (`3 × 8/3 = 8`).

   </details>

3. **Spot the bug:** Suppose you start training a new 150M model from random weights and within the first few dozen steps the loss is already `0.02`. What bug did you most likely write in your dataloader (`x` and `targets`)?

   <details>
   <summary>Show answer</summary>

   You forgot to shift `targets` by 1 token (`targets = x` instead of `x = chunk[:-1], y = chunk[1:]`), so the model copies the current input token to the output instead of predicting the next one. This is a common data-leakage bug, and it raises no error.

   </details>

## Further reading

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762). The original Transformer paper.
- Andrej Karpathy, [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY). The forward pass built one piece at a time.
- Jay Alammar, [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/). Diagrams of every tensor in the forward pass.
- Anthropic, [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html). Where the "residual stream" view comes from.
