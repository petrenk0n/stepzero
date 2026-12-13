# Lesson 17: Local attention, loops, and multiple residual streams

**Files:** `lab/model.py` (`ModelConfig.is_local`, `ModelConfig.layer_schedule`, `StreamMix`, `Transformer.forward`), `lab/optim.py` (`GATE_LR_MULT`), `scripts/train_m1.py`

The model from Lessons 03 to 09 is a stack of identical blocks. Every block attends over the whole context, runs once, and adds its output to a single residual stream. Models released in 2025 and 2026 change each of those three things:

1. **Local attention.** Most layers look only at recent tokens, and a few look at everything (Gemma 3, Reflection AI's Beam 2).
2. **Loops.** Some blocks run more than once with the same weights (Thinking Machines' Inkling 2 Mini).
3. **Multiple residual streams.** Several streams in parallel, with learned mixing between them (DeepSeek's mHC, and a variant in Beam 2).

Each is a config field in `lab/model.py`, off by default. This lesson turns them on one at a time on the `tiny` preset.

```mermaid
flowchart LR
    E["tok_emb<br/>copied into n streams"] --> P["Prelude<br/>first quarter of blocks, once"]
    P --> M["Middle blocks<br/>local, local, global, ..."]
    M -->|"gate × output, plus prelude output"| M
    M --> F["Final blocks<br/>last quarter, once"]
    F --> H["average streams<br/>norm, lm_head"]
```

## 1. Local and global attention

Full attention has two costs that grow with context length `T`. Scoring every pair of tokens is `O(T²)` compute. And during generation, every layer keeps keys and values for every past token (Lesson 05), so the KV cache is `layers × T`.

A **local** layer attends only to the last `W` tokens. Its cost per token stops growing once the context is longer than `W`, and its cache only ever needs `W` entries. The idea goes back to Longformer (2020). What changed is the ratio. Gemma 3 uses five local layers for every global layer with a 1,024-token window, starting with a local layer. Its report gives the reason as KV-cache memory at long context: in their measurements a global-only model spends 60% extra memory on the cache, and a 3:1 pattern with 1,024-token windows brings that under 15%.

A token can still reach anything in the context, because the global layers are still there. The bet is that most layers do work that only needs nearby text.

In `lab/model.py` the pattern is one line, and the window is one extra term in the attention mask:

```python
def is_local(self, layer_idx: int) -> bool:
    return self.local_window > 0 and (layer_idx + 1) % self.global_every != 0
```

```python
attn_mask = k_pos <= q_pos                                  # causal: no looking ahead
if self.window > 0:
    attn_mask = attn_mask & (k_pos > q_pos - self.window)   # local: only the last W tokens
```

With `global_every = 3`, layers 0 and 1 are local and layer 2 is global, then the pattern repeats.

Two things our version does not do. It applies the window as a mask, so training still computes the full score matrix and is no faster. And `KVCache` still stores every position for local layers. A production implementation skips the masked work and trims the cache, and that is where the saving is. The widget below does the cache arithmetic.

```widget
arch-lab
```

## 2. Looped Transformers

Depth is how many steps of computation a token gets before the model has to commit to an output. More layers means more steps and more parameters. A **looped** Transformer separates the two by running some of its blocks more than once with the same weights. Universal Transformers (2018) did this with a single block.

Inkling 2 Mini is a recent production example. It has 24 stored layers in four blocks of six. The first and last blocks run once and the two middle blocks run three times, giving 48 layer applications per token. Each pass through the middle starts again from the first block's output, and passes after the first also receive the previous pass's result through a gate. The gate starts closed, so at the start of training the model is the same function as the unlooped one.

`Transformer.forward` follows that design:

```python
prelude = x
for loop in range(self.cfg.n_loops):
    if loop > 0:
        # Each pass starts again from the prelude, plus the previous pass's output
        x = prelude + self.loop_gate[loop - 1].to(x.dtype) * x
    for i in range(lo, hi):
        x = self.blocks[i](x, cos, sin, kv_cache, slot)
        slot += 1
```

`lo` and `hi` mark the middle half of the blocks. `loop_gate` is one learned number per extra pass, initialized to zero. `slot` counts layer applications: a block that runs three times needs three KV-cache slots, because it sees different inputs each time.

What it costs: a looped model has the parameters of the short model and the compute of the long one. Thinking Machines reports that their non-looped comparison model cost 7.5% less compute to train, and that the looped one was over 50% more compute-efficient. They also report that looping the middle layers beat looping the last layers on 27 of 28 evaluations.

One of their measurements connects to Lesson 14, Section 8. On a version trained with a variable number of passes, running more passes at inference let the model do more without written reasoning, and the average number of reasoning tokens it used fell from 3,703 at one pass to 1,661 at five. More computation per token inside the model means less of it shows up as text.

## 3. Multiple residual streams

Lesson 03 described the residual stream as the one channel every layer reads from and writes to. Two problems come with it. Everything any layer wants to pass to a later layer has to fit in the same `d_model` numbers. And the stream grows as outputs accumulate: Reflection AI measured the per-token norm of their earlier model's stream rising from about 2 to about 200 across its layers.

**Hyper-Connections** (2024) replace the single stream with `n` streams. Each sublayer reads a learned mix of the streams, writes its output back to each stream with a learned weight, and a learned matrix mixes the streams with each other. **mHC** (DeepSeek, 2025) fixed an instability in that design. Left unconstrained, the mixing matrices multiply through the depth of the network and can amplify the signal by a factor of thousands. mHC forces each mixing matrix to be **doubly stochastic**: all entries non-negative, every row and every column summing to 1. Such a matrix can move signal between streams but cannot grow it. Beam 2 uses four streams in a related design and reports a 20 to 25% compute-efficiency gain for under 0.1% more parameters.

`StreamMix` in `lab/model.py` is a static version of mHC with one instance per sublayer:

```python
def weights(self):
    res = torch.exp(self.res.float())
    for _ in range(20):  # Sinkhorn-Knopp: normalize columns, then rows, until both sum to 1
        res = res / res.sum(dim=0, keepdim=True)
        res = res / res.sum(dim=1, keepdim=True)
    return torch.sigmoid(self.pre.float()), 2.0 * torch.sigmoid(self.post.float()), res

def forward(self, x, sublayer):                               # x: (B, T, n, D)
    pre, post, res = (w.to(x.dtype) for w in self.weights())
    out = sublayer(torch.einsum("btnd,n->btd", x, pre))       # read a mix of the streams
    return torch.einsum("ij,btjd->btid", res, x) + post[None, None, :, None] * out.unsqueeze(2)
```

Differences from the paper: in mHC the three sets of weights also depend on the input, and ours are learned constants. The embedding is copied into all `n` streams at the start and the streams are averaged before the final norm. The mHC paper does not describe those two steps, so they are our choice. As with the loop, the starting values make the model the same function as the single-stream one.

The mixing weights and loop gates are a few dozen numbers that steer whole streams. At the learning rate used for weight matrices they would barely move in a short run, so `build_optimizers` puts them in their own group at 30 times the base rate.

## 4. Run the ablations

Five runs of the `tiny` preset on TinyStories, 700 steps each, same data and seed. Each card changes one thing from the baseline, and the last turns on all three.

```run
kind: train_m1
preset: tiny
name: m6-arch-baseline
dataset: tinystories
steps: 700
```

```run
kind: train_m1
preset: tiny
name: m6-arch-local
dataset: tinystories
steps: 700
local_window: 64
global_every: 3
```

```run
kind: train_m1
preset: tiny
name: m6-arch-loops
dataset: tinystories
steps: 700
n_loops: 3
```

```run
kind: train_m1
preset: tiny
name: m6-arch-streams
dataset: tinystories
steps: 700
n_streams: 4
```

```run
kind: train_m1
preset: tiny
name: m6-arch-all
dataset: tinystories
steps: 700
local_window: 64
global_every: 3
n_loops: 3
n_streams: 4
```

Select the runs in the sidebar and check:
- **Metrics → Validation loss:** which changes help, and by how much compared with the gap between two identical runs.
- **Metrics → Throughput:** what each change costs in tokens per second.
- **Metrics → Loop gate and Stream mixing:** both start near zero and rise as the model starts using the loop and moving information between streams.
- **Config:** `model.layer_applications` is 6 for the baseline and 14 for the looped runs, while `model.params_m` stays the same.

Our results on an RTX 5090:

| Run | Parameters | Layer applications | Validation loss | Throughput |
| --- | --- | --- | --- | --- |
| Baseline | 28.76M | 6 | 2.278 | 577K tok/s |
| Baseline, run again | 28.76M | 6 | 2.281 | 572K tok/s |
| Local attention (window 64, global every 3rd) | 28.76M | 6 | 2.248 | 535K tok/s |
| 4 residual streams | 28.76M | 6 | 2.257 | 322K tok/s |
| 3 loops | 28.76M | 14 | 2.237 | 368K tok/s |
| 14 layers, no loop (`--n-layers 14`) | 41.35M | 14 | 2.265 | 356K tok/s |
| All three | 28.76M | 14 | 2.181 | 214K tok/s |

What to take from the table, and what not to:

- **Each change lowered validation loss by more than the gap between two identical runs**, which was 0.003. That gap only measures run-to-run nondeterminism on one seed. We did not repeat the runs across seeds, and Lesson 15 showed how far seeds can move a result.
- **The looped model beat a 14-layer model at the same compute** while storing 12.6M fewer parameters. Over 700 steps the deeper model has more weights to train from the same data. This comparison would have to be rerun at longer training before reading it as "loops are better than layers".
- **Local attention did not hurt, and helped slightly.** TinyStories is short, simple text where nearby context carries most of the signal. On long documents the question is whether the remaining global layers are enough, and this run cannot answer it.
- **Nothing here is free.** Four streams cost 44% of the throughput in our implementation, and three loops cost 36%. The published numbers are compute-efficiency gains at fixed compute on models with billions of parameters. Ours are fixed-step comparisons on a 28.8M model, where the slower runs simply did more work per step.
- **The loop gate reached about 0.12 and stream mixing about 0.10** by step 700. Both were still rising, so 700 steps shows these mechanisms starting to be used, not where they settle.

## 5. Check yourself

1. **Cache arithmetic:** A 12-layer model serves a 32,768-token context. Layers follow the pattern in this lesson with `local_window = 1024` and `global_every = 6`. How large is its KV cache compared with 12 global layers?

   <details>
   <summary>Show answer</summary>

   Two of the 12 layers are global (layers 5 and 11) and ten are local. The global layers cache `2 × 32,768 = 65,536` positions. The local layers need `10 × 1,024 = 10,240`. Together that is `75,776` against `12 × 32,768 = 393,216`, or about 19%. The saving grows with context length, because the local layers' share stays fixed.

   </details>

2. **Loops and the cache:** A 6-layer model loops its middle 4 blocks 3 times. How many KV-cache slots does generation need, and why not 6?

   <details>
   <summary>Show answer</summary>

   14: one block before the loop, `4 × 3 = 12` applications inside it, and one after. A looped block has the same weights on every pass but a different input, so its keys and values differ from pass to pass. Each application caches its own. `KVCache` is sized with `len(cfg.layer_schedule)`.

   </details>

3. **Why doubly stochastic:** A stream-mixing matrix has all entries equal to `0.5` for `n = 4` streams. Apply it at every one of 24 sublayers to four identical streams. What happens to their scale, and what does the mHC constraint change?

   <details>
   <summary>Show answer</summary>

   Each row sums to `2`, so each application doubles identical streams, and 24 applications multiply them by `2^24`, about 17 million. A doubly stochastic matrix has rows that sum to `1`, so identical streams pass through unchanged and no mix of them can exceed the largest input. The mHC paper measured a composite gain near 3,000 in the unconstrained design and about 1.6 with the constraint.

   </details>

## Further reading

Local and global attention:

- Beltagy, Peters, and Cohan, [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150). Sliding-window attention combined with a few global positions.
- Gemma Team, [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786). Five local layers per global layer, with the KV-cache measurements behind the choice.

Looped Transformers:

- Dehghani et al., [Universal Transformers](https://arxiv.org/abs/1807.03819). One block applied repeatedly.
- Thinking Machines, [Introducing Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/). The prelude, looped middle, and gated message this lesson copies, with their compute and reasoning-token measurements.

Residual streams:

- Zhu et al., [Hyper-Connections](https://arxiv.org/abs/2409.19606). Several residual streams with learned connections.
- Xie et al. (DeepSeek), [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880). The doubly stochastic constraint and why the unconstrained version is unstable.
- Reflection AI, [Pretraining Beam 2](https://reflection.ai/blog/pretraining-beam2). Four norm-pinned streams and interleaved local and global attention in an 839B-parameter model.
