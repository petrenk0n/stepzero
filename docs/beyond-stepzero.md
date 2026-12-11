# Beyond StepZero: where to go next

The lessons stop at one GPU and a model you can train in minutes. This page covers six topics that sit just past that line. Several come from two recent write-ups that are worth reading in full: Reflection AI's [Beam 2 pretraining write-up](https://reflection.ai/blog/pretraining-beam2) and Thinking Machines' [Inkling 2 Mini write-up](https://thinkingmachines.ai/news/inkling-2-mini/). Each has a short explanation, a visual you can play with in the browser, and the sources to read. Nothing here trains a model.

## 1. Speculative decoding and multi-token prediction

Lesson 05 showed that decoding is slow because the model produces one token per forward pass. **Speculative decoding** gets several tokens out of one pass of the large model. A small, fast draft model proposes the next few tokens. The large model then scores all of them in a single pass, keeps the longest prefix it agrees with, and corrects the first token it does not. The result is the same text the large model would have written alone.

If the draft is accepted with probability $\alpha$ per token and proposes $\gamma$ tokens per round, the expected number of tokens per large-model pass is:

$$
\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}
$$

Drafting is not free. If one draft token costs a fraction $c$ of a large-model pass, the speedup is that expectation divided by $\gamma c + 1$.

```widget
spec-decode
```

**Multi-token prediction** is the training-side relative. Extra output heads are trained to predict several tokens ahead, not just the next one. DeepSeek-V3 trains with such an objective, and notes the extra heads can be dropped at inference or reused to draft tokens for speculative decoding.

That reuse is what **GLAD-MTP** in Beam 2 is built for: the draft model is a head on the main model itself, with no second network. The write-up describes the weakness of a standard head, which chains draft steps through one shared layer so quality falls off the further it drafts, and three changes to fix it. Each draft step restarts from the main model's final state, carries the previous draft's output forward, and attends over keys and values fixed at the first step. Reflection reports 30 to 50% faster rollout generation from it. In the widget above, a better head moves the acceptance slider to the right at almost no draft cost.

- Leviathan et al., [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192). The method and the formulas above.
- Chen et al., [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318). The same idea, developed independently.
- Gloeckle et al., [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737).
- DeepSeek, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437). Multi-token prediction in a production model.
- Reflection AI, [Beam 2 pretraining write-up](https://reflection.ai/blog/pretraining-beam2). The "Designed for fast inference" section covers GLAD-MTP.

## 2. Bits per byte

Every loss curve in StepZero is in nats per token. That number cannot be compared across models with different tokenizers, because a token is a different amount of text in each. A byte-level model predicts one byte at a time and reports a low loss per token; a model with large tokens predicts several bytes at once and reports a higher one.

**Bits per byte** divides the loss by the amount of text each token covers:

$$
\text{bits per byte} = \frac{\text{loss in nats per token}}{\ln 2 \times \text{average bytes per token}}
$$

Lesson 02 measures this on three tokenizers. The same caution applies inside StepZero: Lessons 11 through 14 use a byte-level tokenizer and the pretraining lessons use GPT-2's, so their losses should not be compared directly.

```widget
bits-per-byte
```

- Reflection AI, [Beam 2 pretraining write-up](https://reflection.ai/blog/pretraining-beam2). Reports validation loss in bits per byte so that models with different tokenizers can be ranked on one chart.
- Andrej Karpathy, [nanochat](https://github.com/karpathy/nanochat). Reports bits per byte during training so results survive a tokenizer change.
- Pagnoni et al., [Byte Latent Transformer](https://arxiv.org/abs/2412.09871). A model that reads bytes directly, the setting where a tokenizer-independent measure is needed.

## 3. Balancing MoE experts without an auxiliary loss

Lesson 08 kept experts evenly loaded by adding a term to the loss. That term pulls on the router's gradients, so it competes with the language-model objective. An alternative leaves the loss alone: give each expert a bias on its routing score, and after every step lower the bias of experts that got more than their share and raise it for those that got less.

```widget
moe-bias-balance
```

- Wang et al., [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664).
- DeepSeek, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437). Uses this strategy at scale.
- Reflection AI, [Beam 2 pretraining write-up](https://reflection.ai/blog/pretraining-beam2). Balances 256 experts with loss-free balancing plus a sequence-level term.

## 4. Fewer bits per weight

Lesson 06 covered 16-bit training. The same question keeps going: how few bits can a weight have? Rounding a trained model to 8 or 4 bits is routine and is how large models run on laptops. Below that, rounding after training stops working, and the model has to be trained with the low-precision weights from the start.

Training in low precision is no longer only a research idea. Inkling 2 Mini was trained and is deployed with most of its weights in **NVFP4**, a 4-bit floating-point format, and its last four layers in **MXFP8**, an 8-bit one. Thinking Machines gives its total footprint as about 20 GB, small enough for a laptop.

```widget
low-bit
```

- Ma et al., [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits](https://arxiv.org/abs/2402.17764). Models trained with weights limited to -1, 0, and 1.
- Micikevicius et al., [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433). A proposal for standard 8-bit floating-point formats for training and inference.
- Thinking Machines, [Inkling 2 Mini write-up](https://thinkingmachines.ai/news/inkling-2-mini/). The "NVFP4 and low-bit quantization" section describes training natively at 4 bits.

## 5. Training on more than one GPU

Two approaches cover most multi-GPU training, and they solve different problems.

- **DDP (Distributed Data Parallel)** puts a full copy of the model on every GPU. Each GPU processes its own slice of the batch, and the gradients are averaged. You get more throughput. The model still has to fit on one GPU.
- **FSDP (Fully Sharded Data Parallel)** splits the weights, gradients, and optimizer state across GPUs. Each GPU holds its share and gathers one layer's full weights only while that layer runs. This costs communication, and it lets the model be larger than any single GPU.

Using the memory budget from Lesson 06 (16 bytes per parameter for weights, gradients, and AdamW state):

```widget
shard-memory
```

- PyTorch tutorials: [Distributed Data Parallel](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html) and [Fully Sharded Data Parallel](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html).
- Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054). Where the sharding idea behind FSDP comes from.
- PyTorch, [TorchTitan](https://github.com/pytorch/torchtitan). A reference codebase for large-scale LLM training.

## 6. Optimizers that hold weight norms fixed

Lesson 07 used Muon for the 2-D weight matrices and AdamW for everything else. **MuonH**, the optimizer Beam 2 was trained with, combines Muon's orthogonalized updates with "Hyperball" norm constraints: every 2-D weight matrix, including the MoE router, is kept at a fixed norm throughout training, and the embeddings and output head use Adam with their row norms fixed. Reflection reports that on a 5.6B-parameter comparison it removed the loss spikes and nearly all the gradient-norm spikes they saw with their previous optimizer.

The idea connects to Lesson 03. QK-Norm and RMSNorm bound activations; a norm-constrained optimizer bounds the weights themselves, so the scale of the network cannot drift during a long run.

- Wen et al., [Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization](https://arxiv.org/abs/2606.16899). The norm-constraint method MuonH builds on.
- Keller Jordan, [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/).
- Reflection AI, [Beam 2 pretraining write-up](https://reflection.ai/blog/pretraining-beam2). Describes MuonH and its effect on training stability.
- Loshchilov et al., [nGPT: Normalized Transformer with Representation Learning on the Hypersphere](https://arxiv.org/abs/2410.01131). A related design that keeps the whole network on a sphere.

## Courses and codebases

- Stanford [CS336: Language Modeling from Scratch](https://cs336.stanford.edu/). The most complete course on building this stack.
- Andrej Karpathy, [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) and [nanochat](https://github.com/karpathy/nanochat).
- Sebastian Raschka, [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch).
- Keller Jordan, [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt). A speedrun where many training tricks are tested against each other.
