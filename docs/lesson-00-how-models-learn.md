# Lesson 00: How a model learns

**Files:** `scripts/train_m1.py`

No ML background is assumed. The plots on this page run in your browser. The experiment block at the bottom runs `scripts/train_m1.py` on this machine (you can also copy the command into your terminal or coding agent) and streams results live into **Metrics**, **Rollouts**, and **Logs**.

## 1. What a model is

A neural network is a function `predict(text, weights)` with millions of tunable numbers inside it, called **weights** (or **parameters**).

- Our Milestone 1 model has 114 million of these numbers.
- At the start, every weight is a small random number, so the model outputs gibberish.
- **Training** is the automated process of nudging those 114 million numbers until the model is good at predicting the next token.

## 2. The training loop

Every LLM, from a 114M model on one GPU to the largest models trained across thousands, trains by repeating the same five-step loop thousands of times:

```mermaid
flowchart LR
    A["1. Forward Pass<br/>Run text through weights<br/>to guess next token"] --> B["2. Loss<br/>Score how wrong<br/>the guesses were"]
    B --> C["3. Backward Pass<br/>Backprop computes gradient<br/>for every single weight"]
    C --> D["4. Optimizer Step<br/>Nudge every weight<br/>w = w - lr * grad"]
    D --> E["5. Zero Grads<br/>Clear old gradients<br/>for next batch"]
    E --> A
```

Here is each box with small numbers:

### Step 1: Forward pass (`logits = model(x)`)
You feed a chunk of text (e.g. `"The cat sat on the"`) into the model. At every token position, the model outputs a probability distribution over all `50,304` possible next tokens.

### Step 2: Loss (`loss = cross_entropy(logits, targets)`)
You take the probability $p$ the model gave to the real next token (`"mat"`) and compute a single error score called **cross-entropy loss**:

$$
\mathcal{L} = -\ln(p)
$$

- If the model gave `"mat"` `90%` probability ($p = 0.9$) → $\mathcal{L} = -\ln(0.9) = 0.11$, a small penalty.
- If it gave `"mat"` `1%` probability ($p = 0.01$) → $\mathcal{L} = -\ln(0.01) = 4.61$, a large one.
- If weights are random ($p = 1 / 50{,}304$) → $\mathcal{L} = \ln(50{,}304) \approx 10.83$.
- **Goal of training:** make $\mathcal{L}$ as small as possible across millions of examples.

### Step 3: Backward pass and gradients (`loss.backward()`)
There are 114 million weights. For each weight `w`, training needs to know whether turning it up or down makes `loss` smaller.

- **Backpropagation** (the chain rule from calculus) walks backward from `loss` through every math operation and attaches one number to every weight, called the **gradient (`w.grad`)**.
- `w.grad` is the slope of the loss hill at weight `w`:
  - **`w.grad > 0`** (slope goes up to the right) → decrease `w` to go downhill.
  - **`w.grad < 0`** (slope goes down to the right) → increase `w` to go downhill.
  - **Big `|w.grad|`** → steep hill (this weight strongly affects the error right now).

```mermaid
flowchart RL
    L["Loss = 6.04"] -->|"dLoss / dLogits"| H["lm_head weights<br/>gets .grad"]
    H -->|"chain rule"| B12["Layer 12 weights<br/>gets .grad"]
    B12 -->|"chain rule"| B1["... Layer 1 weights<br/>gets .grad"]
    B1 -->|"chain rule"| E["tok_emb weights<br/>gets .grad"]
```

### Step 4: One gradient step (`optimizer.step()`)
The **optimizer** then nudges every weight downhill:

```python
w = w - learning_rate * w.grad
```

- The minus sign matters: if `w.grad` is positive (uphill), subtracting moves `w` downhill.
- **`learning_rate` (`lr`)** is the step size (typically small, like `0.0006` = `6e-4`):
  - **Too small (`1e-6`):** moves downhill cleanly, but takes far too long.
  - **Just right (`6e-4`):** settles at the bottom of the valley.
  - **Too big (`1.0`):** overshoots the valley, bounces higher on the other side, and eventually becomes `NaN`.
- One pass through this cycle (one batch in, loss computed, gradients calculated, weights nudged once) is one **gradient step**. The "step" axis in the dashboard counts these.

### Step 5: Zero gradients (`optimizer.zero_grad()`)
By default, PyTorch adds new gradients onto old `.grad` buffers (which is what makes gradient accumulation work). So before the next step, we clear `.grad`.

## 3. The same loop in `scripts/train_m1.py`

The core of the real training script is those same five steps:

```python
opt.zero_grad(set_to_none=True)        # 5. Clear old gradients
_, loss = model(x, targets=y)          # 1. Forward pass + 2. Cross-entropy loss
loss.backward()                        # 3. Backprop -> fills p.grad on all 114M weights
clip_grad_norm_(model.parameters(), 1) #    Safety brake if slope is too steep
opt.step()                             # 4. Nudge all 114M weights downhill
```

## 4. Try it

### One weight in a loss bowl

```widget
loss-bowl
```

### Fitting a line with two weights

```widget
linear-fit
```

### Why confident wrong answers cost so much (`-ln(p)`)

```widget
cross-entropy
```

## 5. Run a short training loop

The plots above run in the browser on toy functions. Click **Run** below to run the same five-step loop in PyTorch on real text (the preset is chosen for your GPU), or copy the command into your terminal or coding agent:

```run
kind: train_m1
name: m1-first-run
optim: adamw
steps: 100
```

Once the script starts, it writes to `runs/` and streams loss, gradient norm, throughput, and generated samples live into **Metrics**, **Rollouts**, and **Logs**. You can launch your own runs at any time with **+ New** in the Runs sidebar.

When the run finishes it saves the trained weights to `runs/<id>/model.pt`. Open the run's **Rollouts** tab and use **Try your model** to type the start of a text and have your model continue it. After 100 steps expect mostly noise with a few real words. For readable output, start a run from **+ New** with about 700 steps and the dataset set to TinyStories (under **Ablation & advanced options**).

## 6. Check yourself

1. **One gradient step:** If a weight currently has `w = 2.0`, `w.grad = -4.0`, and `lr = 0.1`, what is the new value of `w` after one gradient step (`w = w - lr * w.grad`)? Did `w` go up or down?

   <details>
   <summary>Show answer</summary>

   `w = 2.0 - 0.1 * (-4.0) = 2.0 + 0.4 = 2.4`. It went up. A negative gradient means the loss slopes downward to the right, so increasing `w` moves downhill.

   </details>

2. **Cross-entropy penalty:** Why does a model that predicts `p = 0.001` for the right word get punished much harder than one that predicts `p = 0.20`?

   <details>
   <summary>Show answer</summary>

   Because cross-entropy is `-ln(p)`, which curves sharply upward as `p -> 0`: `-ln(0.20) = 1.61`, whereas `-ln(0.001) = 6.91` (more than 4× the loss and a much steeper gradient). Confidently wrong predictions get the largest corrections.

   </details>

3. **Diagnosing divergence:** If your loss curve in the dashboard suddenly shoots up from `4.0 -> 12.0 -> NaN`, which setting do you suspect first of being too high?

   <details>
   <summary>Show answer</summary>

   The **learning rate (`lr`)**. When `lr` is too large, each update overshoots the bottom of the loss valley and lands higher on the opposite wall until activations and weights overflow to `NaN`. You can reproduce this in the Loss Bowl widget above by setting `lr >= 1.0`.

   </details>

## Further reading

- Andrej Karpathy, [The spelled-out intro to neural networks and backpropagation](https://www.youtube.com/watch?v=VMj-3S1tku0). Builds backprop from scratch in about 100 lines.
- 3Blue1Brown, [Neural networks](https://www.3blue1brown.com/topics/neural-networks). The best visual explanation of gradient descent and backpropagation.
- Andrej Karpathy, [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/). How to debug training when the loss looks wrong.
- Sebastian Raschka, [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch). The code for the book this project builds on.
