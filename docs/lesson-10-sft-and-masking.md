# Lesson 10: SFT and -100 loss masking

**Files:** `lab/post_train.py` (`ByteChatTokenizer`, `build_sft_dataset`), `scripts/train_sft.py`

A pretrained Transformer is a document completer, not an assistant. If you ask it *"What is the capital of France?"*, it might continue with *"What is the capital of Germany?"* because that looks like a worksheet from its pretraining corpus.

**Supervised Fine-Tuning (SFT)** turns a base model into a chat and tool-using assistant. The architecture in `lab/model.py` does not change at all—the same `Transformer` and the same cross-entropy loss run. Only two things change: how we format conversations (**chat templates**), and which tokens are allowed to produce gradients (**`-100` loss masking**).

## 1. Chat templates and role boundaries

During pretraining, text is a flat stream separated by `<|endoftext|>`. During SFT, every example is a structured multi-turn transcript wrapped in dedicated role tokens so the model can tell *who* is speaking and *when* to stop:

```mermaid
flowchart LR
    S["&lt;|system|&gt; instructions &lt;|end|&gt;<br/>target = -100"] --> U["&lt;|user|&gt; question &lt;|end|&gt;<br/>target = -100"]
    U --> A1["&lt;|assistant|&gt; CALL calc(...) &lt;|end|&gt;<br/>loss ON"]
    A1 --> T["&lt;|tool|&gt; JSON output &lt;|end|&gt;<br/>target = -100"]
    T --> A2["&lt;|assistant|&gt; Answer: 714 &lt;|end|&gt;<br/>loss ON"]
```

Notice the `<|end|>` token at the end of every assistant turn:
- **Loss must stay ON for the assistant's `<|end|>` token.** If you accidentally mask `<|end|>`, the model never learns when to stop generating and will ramble until it hits `max_new_tokens`.
- **The role header `<|assistant|>` itself is masked (`-100`).** At inference time, your harness appends `<|assistant|>` to trigger a reply; the model only needs to predict what comes *after* it.

## 2. Why we mask non-assistant tokens with `-100`

Remember `Transformer.forward()` in `lab/model.py`:

```python
loss = F.cross_entropy(
    logits.view(-1, logits.size(-1)),
    targets.view(-1),
    ignore_index=-100,
)
```

PyTorch's `ignore_index=-100` tells cross-entropy to skip every position where `target == -100`—contributing **zero loss** and **zero gradient**. Given an indicator mask $m_t \in \{0, 1\}$ that is $1$ only on assistant-generated tokens (plus their `<|end|>` stop token), the SFT objective is:

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{\sum_{t=1}^{T} m_t} \sum_{t=1}^{T} m_t \log p_\theta(y_t \mid x_{\le t})
$$

Why does masking matter so much, especially for tool-using agents?
1. **The model never controls user prompts or tool outputs.** Random request IDs, timestamps, compiler logs, and raw JSON search results often make up **65–85%** of a multi-turn trajectory.
2. **Unmasked loss wastes gradient capacity.** Without `-100` masking, most of every backward pass tries to memorize unpredictable user wording and noisy tool JSON instead of sharpening tool calls and answers.
3. **Unmasked tool outputs teach hallucination.** Training the model to predict `<|tool|>` tokens encourages it to fabricate fake tool outputs instead of stopping after its tool call and waiting for the environment.

In `lab/post_train.py`, `ByteChatTokenizer.encode_conversation()` builds the shifted `(input_ids, targets)` pair in one clean pass:

```python
input_ids = seq[:-1]
raw_targets = seq[1:]
target_mask = is_assistant[1:]

if mask_non_assistant:
    targets = [tok if keep else -100 for tok, keep in zip(raw_targets, target_mask)]
else:
    targets = list(raw_targets)
```

Notice how `is_assistant` is shifted by 1 alongside `raw_targets` (`seq[1:]`): at position `t`, the model reads `input_ids[t]` and predicts `raw_targets[t]`, so the mask must align with the **target** token, not the input token.

```widget
sft-mask-lab
```

## 3. Run the masked vs unmasked SFT ablation

`scripts/train_sft.py` trains a compact `1.2M` `Transformer` (`lab/model.py`) from scratch on synthetic multi-turn tool-use conversations (calculator calls, city lookups, and price quotes with noisy JSON tool outputs). Starting from scratch on a self-contained byte vocabulary lets the experiment run in seconds on any GPU or laptop without downloading a pretrained checkpoint, while keeping the SFT formatting and `-100` masking mechanics identical to production fine-tuning. Roughly **85%** of tokens in each transcript are system, user, or tool-output tokens.

Both runs measure `val_loss` and `pass_at_1` (exact-match final answer accuracy) **strictly on held-out assistant tokens**, so the two curves are an exact apples-to-apples comparison. Click **Show code** in either card to inspect `scripts/train_sft.py` and `lab/post_train.py` before running:

1. **Masked SFT (`mask_prompt: true`):** sets `target = -100` on system, user, and tool-output tokens.
2. **Unmasked SFT (`mask_prompt: false`):** computes cross-entropy on every token in the transcript.

```run
kind: train_sft
name: m4-sft-masked
steps: 280
mask_prompt: true
```

```run
kind: train_sft
name: m4-sft-unmasked
steps: 280
mask_prompt: false
```

Open both runs in **Metrics** and **Rollouts**:
- In **Metrics**, compare `val_loss` and `pass_at_1` (exact match). Masked SFT drops assistant validation loss faster and reaches higher exact-match accuracy because 100% of gradient signal goes into predicting assistant turns.
- In **Rollouts**, inspect a logged trajectory: masked turns are labeled **`masked -100`** so you can see exactly which turns carried loss.

## 4. Check yourself

1. Why do we shift `is_assistant[1:]` when building `targets` instead of using `is_assistant[:-1]`?
   <details>
   <summary>Show answer</summary>

   Because autoregressive next-token prediction asks position `t` (seeing `seq[t]`) to predict `seq[t + 1]`. The loss at position `t` evaluates the predicted token `raw_targets[t] = seq[t + 1]`, so whether that loss counts depends on whether `seq[t + 1]` is an assistant token (`is_assistant[1:]`). Using `is_assistant[:-1]` would be off by one: it would skip the first assistant token and accidentally compute loss on the first token of the next user/tool turn.
   </details>

2. Should the `<|end|>` token right after an assistant response be masked (`-100`) or unmasked?
   <details>
   <summary>Show answer</summary>

   Unmasked. The assistant must learn to emit `<|end|>` as soon as its tool call or final answer finishes. Masking `<|end|>` removes all gradient teaching the model to stop.
   </details>

3. In an agentic coding trajectory where the model runs `pytest` and receives 2,000 tokens of terminal output, what happens if you forget to mask `<|tool|>` tokens during SFT?
   <details>
   <summary>Show answer</summary>

   Over 90% of the step's loss and gradients go toward predicting uncontrollable stdout instead of the assistant's code edits—slowing down learning and pushing the model to hallucinate tool outputs rather than calling the tool cleanly.
   </details>

## Further reading

- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). The InstructGPT paper: SFT followed by RLHF.
- Hugging Face docs, [Chat templates](https://huggingface.co/docs/transformers/chat_templating). How real models format roles and stop tokens.
- Andrej Karpathy, [nanochat](https://github.com/karpathy/nanochat). Includes a chat fine-tuning stage on a model you pretrain yourself.
- Sebastian Raschka, [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch). Chapter 7 covers instruction fine-tuning.
