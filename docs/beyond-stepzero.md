# Beyond StepZero: where to go next

The lessons stop at one GPU and a model you can train in minutes. This page covers nine topics that sit just past that line. Several come from two recent write-ups that are worth reading in full: Reflection AI's [Beam 2 pretraining write-up](https://reflection.ai/blog/pretraining-beam2) and Thinking Machines' [Inkling 2 Mini write-up](https://thinkingmachines.ai/news/inkling-2-mini/). Each has a short explanation and the sources to read, and the first six have a visual you can play with in the browser. Nothing here trains a model.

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

More GPUs also means longer runs, and a long run needs three things a 20-second run does not.

- **Checkpoints you can resume from.** StepZero saves the final weights and nothing else, which is fine when a crash costs a minute. A run that lasts days saves a **checkpoint** every so often: the weights, the optimizer state, the step count, and where it was in the data. Leave out the optimizer state and the resumed run starts with Adam's moment estimates at zero, so the loss jumps.
- **Data that does not fit on one disk.** `train_m1.py` tokenizes its data into a single file and reads batches from it. A corpus of terabytes is streamed from disk or the network in shards, and shuffled through a buffer because the whole set can never be shuffled at once.
- **Restarts that need no one watching.** With enough machines, one of them failing during a run is the normal case. The launcher restarts every process from the last checkpoint, so the training script has to be written to pick up from one at any time.

- PyTorch, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html). The "general checkpoint" section shows what to save to resume training, and why the optimizer state is part of it.
- PyTorch, [Fault-tolerant Distributed Training with torchrun](https://docs.pytorch.org/tutorials/beginner/ddp_series_fault_tolerance.html). Snapshots, and a training script structured so it can be restarted after a failure.
- Hugging Face, [Stream](https://huggingface.co/docs/datasets/stream). Reading a dataset without downloading it, shuffling through a buffer, and what is lost when a streamed run resumes.

## 6. Optimizers that hold weight norms fixed

Lesson 07 used Muon for the 2-D weight matrices and AdamW for everything else. **MuonH**, the optimizer Beam 2 was trained with, combines Muon's orthogonalized updates with "Hyperball" norm constraints: every 2-D weight matrix, including the MoE router, is kept at a fixed norm throughout training, and the embeddings and output head use Adam with their row norms fixed. Reflection reports that on a 5.6B-parameter comparison it removed the loss spikes and nearly all the gradient-norm spikes they saw with their previous optimizer.

The idea connects to Lesson 03. QK-Norm and RMSNorm bound activations; a norm-constrained optimizer bounds the weights themselves, so the scale of the network cannot drift during a long run.

- Wen et al., [Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization](https://arxiv.org/abs/2606.16899). The norm-constraint method MuonH builds on.
- Keller Jordan, [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/).
- Reflection AI, [Beam 2 pretraining write-up](https://reflection.ai/blog/pretraining-beam2). Describes MuonH and its effect on training stability.
- Loshchilov et al., [nGPT: Normalized Transformer with Representation Learning on the Hypersphere](https://arxiv.org/abs/2410.01131). A related design that keeps the whole network on a sphere.

## 7. Serving many requests at once

Lesson 05 generated text for one prompt with one KV cache. A server answers many people at the same time on the same GPU, and most of the engineering in an inference engine comes from that difference.

- **Continuous batching.** Lesson 05 showed that decode is memory-bound: each step reads every weight to produce one token. Reading the weights once and producing a token for 32 requests costs little more than doing it for one, so a server batches. Requests arrive at different times and finish at different lengths, so the batch is rebuilt at every decode step: a finished request leaves and a waiting one joins, without anyone waiting for the longest reply in the batch.
- **Paged KV memory.** `KVCache` in `lab/model.py` allocates room for `max_seq_len` tokens up front. With hundreds of requests of unknown length, that reserves memory most of them never use. A serving engine hands out the cache in small fixed-size blocks as each request grows, the way an operating system pages memory.
- **Prefix caching.** Many requests start with the same tokens: a system prompt, a set of tool definitions, the earlier turns of a conversation. The engine keeps the KV cache for a prefix it has already computed and reuses it for any later request that starts the same way, so only the new tokens are prefilled.
- **Two numbers to measure.** **Time to first token** is how long a user waits before anything appears, and it is set by queueing and prefill. **Throughput** is tokens per second summed over every request, and it is set by decode and batch size. A bigger batch raises throughput and makes each request slower, so a server is tuned for a target on both.

`scripts/bench_kv_cache.py` measures prefill and decode speed for a single sequence. The serving question is how those numbers change when you raise the batch size, and none of the lessons measure that.

- Yu et al., [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu). Introduces scheduling one decode step at a time, the idea now called continuous batching.
- Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180). The vLLM paper: KV-cache memory handed out in pages.
- Zheng et al., [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104). Introduces RadixAttention, which reuses the KV cache across calls that share a prefix.
- Philip Kiely, [Inference Engineering](https://www.baseten.co/inference-engineering/book/). A book from Baseten on running models in production, with chapters on hardware, software, optimization techniques, and operating a service.
- kipply, [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/). The arithmetic behind why batching decode is nearly free.

## 8. When the sampler and the trainer disagree

Lesson 13's loss depends on a ratio of two probabilities for each sampled token:

$$
\rho_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}
$$

The math assumes the tokens were sampled from $\pi_{\theta_{\text{old}}}$, exactly. In StepZero that holds almost for free. `collect_rollouts` and `action_logprobs` run the same `Transformer` object in the same precision, so the only differences are rounding noise from batching the same sequences differently.

At scale, rollouts are the slow part, so they are generated by an inference engine of the kind in section 7, and the gradients are computed by a separate training engine. The two hold the same weights and still disagree slightly on every probability: different attention kernels, different precision, different batch shapes, a KV cache on one side and none on the other. This is the **training-inference mismatch**. The tokens were drawn from the sampler's distribution, and the loss treats them as if they came from the trainer's. Training that was meant to be **on-policy** (learning from samples of the current policy) is slightly **off-policy** (learning from samples of a different one).

A second source has nothing to do with rounding. When sampling and training run at the same time, the sampler often holds weights that are a few updates old. That is **policy lag**, and it produces the same kind of error.

There are three published responses, and they do not agree on which matters most.

- **Correct for it.** Have the sampler report the probability it actually used for each token, and weight each token's loss by the trainer's probability divided by the sampler's. This is **importance sampling**, the standard correction for data from a different distribution. The weights are capped so one badly mismatched token cannot dominate an update.
- **Remove it.** Make the two engines compute the same numbers, bit for bit. The Miles framework reports reaching exactly zero KL divergence between its sampler and its trainer by using the same attention and matrix kernels on both sides, kernels whose output does not depend on batch size, and matched numeric operations. The post gives the method and does not say what it costs in speed.
- **Train so that it stays small.** Zhang et al. argue the mismatch is not a fixed amount of rounding error. It grows together with gradient noise as training goes on, and lowering the learning rate at the right time keeps it in a safe range.

Lesson 13, section 6, measures this on a StepZero model. With both sides in FP32 the sampler and the trainer agree to rounding error. Run the sampler alone in BF16 and the gap per token grows about 100,000 times, which is still too small to change the result on a model that size.

- Yao et al., [On the Rollout-Training Mismatch in Modern RL Systems](https://openreview.net/forum?id=xsonlP8DRV). Shows that two engines with the same weights give different token probabilities, and proposes truncated importance sampling. The authors' earlier write-up is [Your Efficient RL Framework Secretly Brings You Off-Policy RL Training](https://fengyao.notion.site/off-policy-rl).
- Zheng et al., [Stabilizing Reinforcement Learning with LLMs: Formulation and Practices](https://arxiv.org/abs/2512.01374). Argues the token-level objective is only valid when both the engine discrepancy and policy staleness are small, with experiments on a 30B MoE model.
- RadixArk, [Introducing Miles](https://www.lmsys.org/blog/2025-11-19-miles). The "True On-Policy" section describes the zero-KL setup.
- Zhang et al., [Beyond Precision: Training-Inference Mismatch is an Optimization Problem and Simple LR Scheduling Fixes It](https://arxiv.org/abs/2602.01826). The case that scheduling, not numerics, is the fix.
- Li et al., [On the Origin and Evolution of Training-Inference Mismatch in LLM Reinforcement Learning](https://arxiv.org/abs/2610.40945). Separates each token's error into numerical discrepancy and policy lag.

## 9. Training agents in real environments

Lesson 13's environment is one function. `run_tool` compares the model's tool call with the expected string and returns the task's data or an error. The model acts twice, writes at most 48 tokens, and a verifier compares its final answer with the expected one. The same loop is now used to train agents that work in a real terminal, and every part of it gets heavier.

- **The environment is a machine.** An **RL environment** for an agent is a container with a file system, a shell, and a task. Terminal-Bench 2.0 has 89 of them, each with its own environment, a human-written solution, and tests. The tests are the verifier. The agent runs commands it wrote itself, so the container also has to be the sandbox from Lesson 14.
- **Environments share a contract.** Lesson 10's `VectorCartPole` has two methods that matter, `reset_all()` and `step()`. OpenEnv keeps that shape for agent environments: `reset()` starts an attempt, `step()` takes one action and returns what happened, and `state()` reports where things stand. Each environment ships as a container image, so one environment can be used by different trainers. The project says its APIs may still change.
- **The loop around the model is a program of its own.** In Lesson 13, `collect_rollouts` feeds the tool output back to the model. For a real agent that job belongs to an **agent harness**: it builds the prompt, runs the tool calls the model asks for, feeds the results back, and decides when to stop. Claude Code, Codex, and OpenCode are harnesses. The current approach is to leave the harness unmodified, run it inside the sandbox, and put a proxy between it and the model. The proxy records every sampled token and its log-probability, and the trainer rebuilds the rollout from those records. The GRPO loss needs both, and section 8 is about what goes wrong when they are not the numbers the sampler actually used. A harness also rewrites its own history when a conversation gets long, so the proxy has to keep the exact tokens the model produced and not the text the harness sends later. The harness changes the score, too: one 2.6B model trained this way ended at 48.8% in Claude Code and 64.8% in Mini-SWE-Agent on the same 250 tasks.
- **The loop and the model can be in different places.** Thinking Machines' Tinker holds an open-weight model on its GPUs and exposes a few calls: sample tokens, run a forward and backward pass, take an optimizer step on a LoRA adapter (Lesson 12), and save the result. Your code decides when to make each call, so the training loop can run on your own machine while the sampling, the updates, and the sandboxes run elsewhere.

```mermaid
flowchart LR
    L["Training loop<br/>(your machine)"] -->|"start a group of attempts"| S["Sandboxes<br/>(harness + task + tests)"]
    S -->|"each model request"| P["Capture proxy<br/>(your machine)"]
    P -->|"sample"| M["Hosted model<br/>(sampling, LoRA updates)"]
    S -->|"verifier reward"| L
    L -->|"tokens, log-probs, rewards"| M
```

The loop joins each reward to the tokens of its rollout by rollout ID and asks for one update. The next group of attempts samples from the updated adapter.

Agent Lightning, a framework of about 3,500 lines built around such a proxy, reports raising Qwen3.5-9B from 41.8% to 56.4% on SWE-bench Verified with 6,000 training examples. On the hosted side, Thinking Machines lists a customer's result on Terminal-Bench 2.0: gpt-oss-20b at 3.1% before training, 13.5% after supervised fine-tuning, and 17.0% after RL on top of that.

Three things change at this size that none of the lessons show.

- **Rollouts are slow, and they fail for reasons that are not the policy's fault.** One attempt can run for hundreds of tool calls: [T1](https://arxiv.org/abs/2609.11042) reports rollouts of more than 300. A sandbox can crash or time out, and a long conversation can outgrow the context window before the task is done. A rollout that dies this way says nothing about the policy, and LEGO-RL's authors name crashes next to reward hacking as the things that corrupt the reward. The trainer has to decide what to do with a group when some of its attempts are missing, because the group mean that Lesson 13 uses as a baseline is then taken over whichever attempts survived.
- **Compute.** Tmax is a published training setup, with its environments, reward, and settings all released, that reached 33% on Terminal-Bench 2.0 with a 9B model. It trains on thousands of generated environments, and the TMin authors put a Tmax run at up to 64 H100 GPUs. TMin reports matching the 4B Tmax model on four 48 GB workstation GPUs by training on a small pool of tasks and replacing them as the model improves.
- **The verifier is still the objective.** TMin finds that RL on the verifier's reward alone significantly increases reward hacking, and that adding a judge or task-specific rubrics to the reward brings it back near the untrained model's level. Improving the verifiers alone prevented only some forms of it. This is Lesson 14's lenient verifier with far more room to search, and it is why Lesson 13 reports Pass@1 next to the reward.

- Meta-PyTorch, Hugging Face, and others, [OpenEnv](https://github.com/openenv/OpenEnv). The `reset()` / `step()` / `state()` contract for agent environments, with ready-made environments to read.
- Merrill et al., [Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces](https://arxiv.org/abs/2601.11868). What a real task consists of: an environment, a reference solution, and the tests that grade it.
- He et al., [Agent Lightning v1.0: Towards Harnessed Agentic RL](https://arxiv.org/abs/2608.17528). Names the approach of training through the harness an agent ships with, and lists what goes wrong when the trainer sees only requests and responses.
- Xu et al., [Polar: Agentic RL on Any Harness at Scale](https://arxiv.org/abs/2605.24220), and Du et al., [LEGO-RL: Harness-Native Reinforcement Learning for Coding Agents](https://arxiv.org/abs/2608.17393). The capture proxy at scale. LEGO-RL covers keeping exact tokens when a harness rewrites its history, and defenses against reward hacking inside the sandbox.
- Hugging Face, [The ultimate guide to multi-harness RL](https://huggingface.co/spaces/AdithyaSK/multi-harness-rl). One 2.6B model trained with GRPO across four harnesses, with the tasks and checkpoints released. The [model card](https://huggingface.co/FineEnvs/LFM2.5-2.6B-multiharness-RL) has the per-harness scores.
- Ivison et al., [Tmax: A simple recipe for terminal agents](https://arxiv.org/abs/2606.23321), and Khan et al., [TMin: Efficiently Post-Training Terminal Agents Enables Studying Reward Hacking with Academic Compute](https://arxiv.org/abs/2612.04874). Generated environments and outcome-only RL on open-weight models, then the same result on workstation GPUs, used to measure what reduces reward hacking.
- Thinking Machines, [Tinker](https://thinkingmachines.ai/tinker/). The hosted training API described above. The page lists customers' results, including the Terminal-Bench one.

## Courses and codebases

- Stanford [CS336: Language Modeling from Scratch](https://cs336.stanford.edu/). The most complete course on building this stack.
- Andrej Karpathy, [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) and [nanochat](https://github.com/karpathy/nanochat).
- Sebastian Raschka, [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch).
- Keller Jordan, [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt). A speedrun where many training tricks are tested against each other.
