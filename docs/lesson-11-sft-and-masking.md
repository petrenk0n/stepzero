# Lesson 11: SFT and -100 loss masking

**Files:** `lab/post_train.py` (`ByteChatTokenizer`, `build_sft_dataset`), `scripts/train_sft.py`, `scripts/train_instruct.py`

A pretrained Transformer completes documents. Ask it *"What is the capital of France?"* and it might continue with *"What is the capital of Germany?"*, because that looks like a worksheet from its pretraining corpus.

**Supervised Fine-Tuning (SFT)** turns a base model into an assistant that can chat and call tools. The architecture in `lab/model.py` stays the same: the same `Transformer`, the same cross-entropy loss. Two things change: how conversations are formatted (**chat templates**), and which tokens produce gradients (**`-100` loss masking**).

## 1. Chat templates and role boundaries

During pretraining, text is a flat stream separated by `<|endoftext|>`. During SFT, every example is a multi-turn transcript. Role tokens wrap each turn so the model can tell who is speaking and when to stop:

```mermaid
flowchart LR
    S["&lt;|system|&gt; instructions &lt;|end|&gt;<br/>target = -100"] --> U["&lt;|user|&gt; question &lt;|end|&gt;<br/>target = -100"]
    U --> A1["&lt;|assistant|&gt; CALL calc(...) &lt;|end|&gt;<br/>loss ON"]
    A1 --> T["&lt;|tool|&gt; JSON output &lt;|end|&gt;<br/>target = -100"]
    T --> A2["&lt;|assistant|&gt; Answer: 714 &lt;|end|&gt;<br/>loss ON"]
```

Every assistant turn ends with an `<|end|>` token:
- **Loss must stay ON for the assistant's `<|end|>` token.** If you mask `<|end|>`, the model never learns when to stop and keeps generating until it hits `max_new_tokens`.
- **The role header `<|assistant|>` itself is masked (`-100`).** At inference time, your harness appends `<|assistant|>` to trigger a reply. The model only needs to predict what comes after it.

## 2. Why we mask non-assistant tokens with `-100`

The loss in `Transformer.forward()` (`lab/model.py`) is:

```python
loss = F.cross_entropy(
    logits.view(-1, logits.size(-1)),
    targets.view(-1),
    ignore_index=-100,
)
```

PyTorch's `ignore_index=-100` tells cross-entropy to skip every position where `target == -100`. Those positions contribute zero loss and zero gradient. Given an indicator mask $m_t \in \{0, 1\}$ that is $1$ only on assistant-generated tokens (plus their `<|end|>` stop token), the SFT objective is:

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{\sum_{t=1}^{T} m_t} \sum_{t=1}^{T} m_t \log p_\theta(y_t \mid x_{\le t})
$$

Masking matters most for agents that use tools, for three reasons:
1. **The model never controls user prompts or tool outputs.** Random request IDs, timestamps, compiler logs, and raw JSON search results make up most of a multi-turn trajectory. In this lesson's dataset the run log reports the exact share as `masked_tokens`.
2. **Unmasked loss wastes gradient capacity.** Without `-100` masking, most of every backward pass goes to memorizing unpredictable user wording and noisy tool JSON, and little goes to tool calls and answers.
3. **Unmasked tool outputs teach hallucination.** A model trained to predict `<|tool|>` tokens learns to make up tool outputs when it should stop after its tool call and wait for the environment.

In `lab/post_train.py`, `ByteChatTokenizer.encode_conversation()` builds the shifted `(input_ids, targets)` pair:

```python
input_ids = seq[:-1]
raw_targets = seq[1:]
target_mask = is_assistant[1:]

if mask_non_assistant:
    targets = [tok if keep else -100 for tok, keep in zip(raw_targets, target_mask)]
else:
    targets = list(raw_targets)
```

`is_assistant` is shifted by 1 along with `raw_targets` (`seq[1:]`). At position `t`, the model reads `input_ids[t]` and predicts `raw_targets[t]`, so the mask has to line up with the target token, not the input token.

```widget
sft-mask-lab
```

## 3. Run the masked vs unmasked SFT ablation

`scripts/train_sft.py` trains a `1.2M` `Transformer` (`lab/model.py`) from scratch on synthetic multi-turn tool-use conversations (calculator calls, city lookups, and price quotes with noisy JSON tool outputs). Training from scratch on a byte vocabulary means there is no pretrained checkpoint to download and the experiment runs in seconds on any GPU or laptop. The SFT formatting and `-100` masking mechanics are identical to production fine-tuning. Roughly 85% of tokens in each transcript are system, user, or tool-output tokens.

Both runs measure `val_loss` and `pass_at_1` (exact-match final answer accuracy) on held-out assistant tokens only, so the two curves are directly comparable. Click **Show code** in either card to inspect `scripts/train_sft.py` and `lab/post_train.py` before running:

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
- In **Metrics**, compare `val_loss` and `pass_at_1` (exact match). Expect masked SFT to drop assistant validation loss faster and reach higher exact-match accuracy, because 100% of gradient signal goes into predicting assistant turns.
- In **Rollouts**, inspect a logged trajectory. Masked turns are labeled **`masked -100`**, so you can see which turns carried loss.

Each run saves its model when it finishes. Open the run's **Rollouts** tab and use **Try your model** to send it a request. The panel offers example requests from the held-out set, runs the tool call the model writes, and shows the tool's output and the final answer. The model only knows the three request types above, so change the numbers or the city and keep the wording. Expect mistakes. After 280 steps it gets roughly half of held-out requests exactly right, and you will see it copy a digit wrong into the tool call or read the right field and still write the wrong number.

## 4. Fine-tune the model you pretrained

The runs above start from random weights, which keeps them fast. Real SFT starts from a pretrained model, and you have one: the TinyStories model from the README. `scripts/train_instruct.py` fine-tunes it to write a story about what you ask for.

The data is built from TinyStories itself. For each story that is clearly about one of 110 topics (the word appears in the opening and at least three times), the example is a request followed by the story:

```text
Write a story about a dog.

Once upon a time there was a little dog named Max...
```

The request tokens get `target = -100` and the story carries the loss, as in Section 2. Ten topics are held out and never appear in a training request: `dragon`, `cow`, `pig`, `monkey`, `robot`, `balloon`, `bunny`, `butterfly`, `lion`, `cookie`. The metric `follows_request` is the share of sampled stories that mention the topic they were asked for, measured on those ten. `follows_seen_topic` is the same thing on ten training topics.

Train the TinyStories model first if you have not (`--preset tiny --dataset tinystories --steps 700`, as in the README). The first card picks up the newest saved TinyStories run. The second card runs the same fine-tuning on a model with random weights.

```run
kind: train_instruct
name: m4-instruct-pretrained
init: latest
```

```run
kind: train_instruct
name: m4-instruct-scratch
init: scratch
```

Our results on an RTX 5090, 400 steps each:

| Starting point | Validation loss | On topic, trained topics | On topic, new topics |
| --- | --- | --- | --- |
| Pretrained, before fine-tuning | 2.18 | 60% | 82% |
| Pretrained, fine-tuned (two seeds) | 2.11 | 78% to 88% | 55% to 62% |
| Random weights, fine-tuned | 2.92 | 90% | 2% |

Three things to read off it:

- **Pretraining is what generalizes.** The model trained from scratch learned the 110 topics it saw and almost nothing else: 90% on trained topics, 2% on new ones. It memorized which stories follow which request. The pretrained model already knew what the words mean, so the same 400 steps taught it a format it could apply to topics it had never been asked for.
- **The "before" row is a trap.** Before fine-tuning, the model mentions the requested word 82% of the time. Read that run's first sample in **Rollouts**: the model treats the request as the start of a story and keeps talking about a dragon because the word is in its context. It is not writing a story on request. The metric counts a word, and a word can show up for the wrong reason. This is Lesson 15's point about what a score measures.
- **Fine-tuning made the model follow the format and lose some of the topic.** After fine-tuning every sample is a story that starts properly, and on new topics the word shows up less often than before. With 30 training topics instead of 110, the new-topic rate in our runs was 25 to 38%. How far an instruction generalizes depends on how varied the training requests were.

The fine-tuned run saves its model. In **Try your model**, type `Write a story about a robot.` and compare with the same prompt on the pretrained run.

## 5. Check yourself

1. Why do we shift `is_assistant[1:]` when building `targets` instead of using `is_assistant[:-1]`?
   <details>
   <summary>Show answer</summary>

   Next-token prediction asks position `t` (seeing `seq[t]`) to predict `seq[t + 1]`. The loss at position `t` evaluates the predicted token `raw_targets[t] = seq[t + 1]`, so whether that loss counts depends on whether `seq[t + 1]` is an assistant token (`is_assistant[1:]`). Using `is_assistant[:-1]` would be off by one: it would skip the first assistant token and compute loss on the first token of the next user or tool turn.
   </details>

2. Should the `<|end|>` token right after an assistant response be masked (`-100`) or unmasked?
   <details>
   <summary>Show answer</summary>

   Unmasked. The assistant must learn to emit `<|end|>` as soon as its tool call or final answer finishes. Masking `<|end|>` removes the only gradient that teaches the model to stop.
   </details>

3. In an agentic coding trajectory where the model runs `pytest` and receives 2,000 tokens of terminal output, what happens if you forget to mask `<|tool|>` tokens during SFT?
   <details>
   <summary>Show answer</summary>

   Most of the step's loss and gradients go toward predicting stdout the model does not control, not the assistant's code edits. Learning slows down, and the model is pushed to make up tool outputs when it should call the tool and wait.
   </details>

## Further reading

- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). The InstructGPT paper: SFT followed by RLHF.
- Hugging Face docs, [Chat templates](https://huggingface.co/docs/transformers/chat_templating). How real models format roles and stop tokens.
- Andrej Karpathy, [nanochat](https://github.com/karpathy/nanochat). Includes a chat fine-tuning stage on a model you pretrain yourself.
- Sebastian Raschka, [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch). Chapter 7 covers instruction fine-tuning.
