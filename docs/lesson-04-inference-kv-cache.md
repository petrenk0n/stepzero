# Lesson 04: Inference and the KV cache

**Files:** `lab/model.py` (`KVCache`, `Transformer.generate`), `scripts/bench_kv_cache.py`

Training and inference run the same Transformer math, but their hardware bottlenecks are opposites. Understanding why generation splits into **prefill** and **decode**—and how `KVCache` works—explains why GQA exists, why long contexts slow down, and how sampling controls model output.

## 1. Two phases of generation: prefill vs decode

When you hand a model a 128-token prompt and ask it to write 96 new tokens, inference runs in two distinct phases:

```mermaid
flowchart LR
    P["Prompt (128 tokens)<br/>Prefill: 1 parallel forward pass<br/>Compute-bound · sets TTFT"] --> C["Populate KVCache<br/>store K, V for all 128 tokens"]
    C --> D["Decode loop (1 token at a time)<br/>Append 1 K, V per step<br/>Memory-bandwidth-bound"]
    D -->|"next token"| D
```

- **Prefill (parallel, compute-bound):** all `T` prompt tokens run through the model at once in a single batched matrix multiply, just like a training forward pass. GPU Tensor Cores stay saturated, throughput is thousands of tokens per second, and this phase determines **time to first token (TTFT)**.
- **Decode (sequential, memory-bandwidth-bound):** because token `t + 1` depends on token `t`, generation produces **one token per forward pass**. For each single token, the GPU still has to stream every weight matrix and the entire KV cache out of VRAM—spending most of its time waiting on memory bandwidth rather than doing math.

## 2. How `KVCache` works (`lab/model.py`)

Without a cache, generating token `129`, then `130`, then `131` means feeding the entire sequence (`129`, `130`, `131` tokens) back through the model every single step. That wastes `O(T²)` work recomputing Keys and Values for earlier tokens that **never change** (because causal attention forbids past tokens from ever looking at future tokens).

`KVCache` in `lab/model.py` pre-allocates one static tensor for `K` and one for `V` across all layers up front—avoiding repeated `torch.cat` allocations and memory fragmentation during decoding:

```python
class KVCache:
    def __init__(self, n_layers, batch_size, n_kv_heads, max_seq_len, head_dim, device, dtype):
        shape = (n_layers, batch_size, n_kv_heads, max_seq_len, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.pos = 0

    def update(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor):
        t = k_new.size(2)
        end = self.pos + t
        self.k[layer_idx, :, :, self.pos : end, :] = k_new
        self.v[layer_idx, :, :, self.pos : end, :] = v_new
        return self.k[layer_idx, :, :, :end, :], self.v[layer_idx, :, :, :end, :]
```

Two subtle details in `Transformer.forward()` make cached decode mathematically identical to a full forward pass:
1. **RoPE offset:** `pos_offset = kv_cache.pos` slices `rope_cos[pos_offset : pos_offset + t]`. Without that offset, every decoded token would be rotated as if it were position `0`, producing gibberish.
2. **Causal flag during single-token decode:** during decode (`t == 1`), the single new Query token is already at the latest position and is allowed to attend to *all* cached Keys `0..pos`, so `is_causal` is `False` (whereas prefill with `t > 1` keeps `is_causal=True`).

We verify numerical equivalence (within `1e-4`–`1e-5` floating-point tolerance) between cached prefill+decode and an uncached forward pass directly in `tests/test_model.py`.

## 3. Temperature and top-p sampling

At the end of each decode step, `lm_head` produces one score (**logit**) for every token in the `50,304`-word vocabulary. `Transformer.generate()` turns those logits into the next token ID:

```python
next_logits = logits[:, -1, :].float()
if temperature <= 0.0:
    next_id = next_logits.argmax(dim=-1, keepdim=True)
else:
    probs = F.softmax(next_logits / temperature, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        mask = (cum_probs - sorted_probs) > top_p
        sorted_probs = sorted_probs.masked_fill(mask, 0.0)
        sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
        sampled = torch.multinomial(sorted_probs, num_samples=1)
        next_id = sorted_idx.gather(-1, sampled)
```

- **Greedy (`temperature = 0`):** always picks the single highest-scoring token (`argmax`). Deterministic, useful for tests and verification.
- **Temperature ($T$):** divides raw logits $z$ before softmax—$T < 1$ sharpens the distribution (more predictable); $T > 1$ flattens it (more random):

$$
p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$
- **Top-p / nucleus sampling:** sorts tokens from most to least likely, keeps the smallest prefix whose probabilities sum past `top_p`, zeros out the long tail of unlikely tokens, and renormalizes. Subtracting `sorted_probs` (`cum_probs - sorted_probs > top_p`) ensures we always keep at least one token—including the boundary token that crosses `top_p`.

```widget
kv-sampling
```

To feel these settings on a real model, open the **Rollouts** tab of any finished pretraining run and use **Try your model**. Generate from the same prompt at temperature `0.2` and then `1.3`, then lower top-p to `0.5`, and compare how repetitive or scattered the text gets.

## 4. Benchmark KV cache on your hardware

Run `scripts/bench_kv_cache.py` below to measure prefill throughput vs decode throughput, compare cached vs uncached greedy generation, and verify exact token-for-token equivalence on your own hardware:

```run
kind: bench_kv_cache
preset: small
```

Notice two things in the output:
- **Prefill tok/s is much higher than decode tok/s** — even with `KVCache`, decode is limited by reading weights + cache from VRAM once per token.
- **Exact match: PASS** — `KVCache` is a pure systems optimization; it does not approximate or change the model's predictions.

## 5. Check yourself

1. **RoPE offset bug:** Suppose you implement `KVCache`, your prefill step works, and then every generated token after the prompt turns into repetitive nonsense. You check `Transformer.forward()` and realize you passed `rope_cos[:t]` instead of `rope_cos[pos_offset : pos_offset + t]`. Why did that break generation?

   <details>
   <summary>Show answer</summary>

   During decode, `t = 1`, so `rope_cos[:1]` always rotates every new token's `Q` and `K` by position `0` instead of its true position `kv_cache.pos`. Attention then sees the new token as sitting at the start of the prompt rather than at the end of the sequence.

   </details>

2. **Why decode is memory-bound:** Why is generating 128 tokens sequentially at `batch_size = 1` far slower than running a single 128-token prefill forward pass, even though both process 128 tokens?

   <details>
   <summary>Show answer</summary>

   In prefill, the GPU loads each weight matrix from VRAM **once** and multiplies it against all 128 token vectors at once (high arithmetic intensity, compute-bound). In `batch_size = 1` decode, the GPU must stream every weight matrix and the growing KV cache from VRAM **128 separate times** to multiply against a single token vector each step (memory-bandwidth-bound).

   </details>

3. **Why `cum_probs - sorted_probs > top_p`?** In top-p sampling, why subtract `sorted_probs` before comparing against `top_p` instead of just writing `mask = cum_probs > top_p`?

   <details>
   <summary>Show answer</summary>

   If the #1 most probable token already has probability `0.95` and `top_p = 0.90`, `cum_probs > top_p` would mask out **every** token (including the top one) and divide by zero. Subtracting `sorted_probs` checks the cumulative probability *before* adding each token, guaranteeing the top token and the boundary token that crosses `top_p` are always kept.

   </details>

## Further reading

- kipply, [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/). Works out KV-cache size and why decode is memory-bound.
- Holtzman et al., [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751). The paper that introduced top-p (nucleus) sampling.
- Andrej Karpathy, [nanochat](https://github.com/karpathy/nanochat). A compact end-to-end stack with its own inference engine and KV cache.
