# Lesson 11: LoRA from scratch and DPO

**Files:** `lab/post_train.py` (`LoRALinear`, `apply_lora`, `merge_lora`, `dpo_loss`), `scripts/train_dpo.py`

SFT teaches a model *how* to talk like an assistant, but it has two practical limits:
1. **Updating every weight is expensive.** Full fine-tuning stores optimizer states for 100% of parameters and risks overwriting pretraining knowledge (**catastrophic forgetting**).
2. **Cross-entropy only shows positive examples.** SFT tells the model *"say this"*, never *"prefer this direct answer over that sycophantic filler."*

In this lesson we solve both from scratch: **LoRA (Low-Rank Adaptation)** for parameter-efficient updates, and **DPO (Direct Preference Optimization)** to align a model from `(chosen, rejected)` preference pairs without training a separate reward model.

## 1. LoRA: low-rank weight updates (`W + B @ A`)

When you fine-tune a pretrained weight matrix $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, the learned update $\Delta W$ typically has much lower intrinsic rank than $W_0$ itself. **LoRA** freezes $W_0$ completely and factors $\Delta W$ into two narrow matrices $A \in \mathbb{R}^{r \times d_{\text{in}}}$ and $B \in \mathbb{R}^{d_{\text{out}} \times r}$ with $r \ll \min(d_{\text{in}}, d_{\text{out}})$:

$$
h = W_0 x + \frac{\alpha}{r}\, B (A x)
$$

Two details make LoRA work cleanly in `LoRALinear` (`lab/post_train.py`):
- **Zero-initialized $B$, Kaiming-initialized $A$:** at step 0, $B A = 0$, so the wrapped model produces the **same logits** as the frozen base model while still having nonzero gradients into $B$ on step 1. (If both $A$ and $B$ were zero, gradients would stay zero forever.)
- **Zero inference overhead (`merge_lora`):** because matrix addition is linear, once training finishes you fold $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$ back into a plain `nn.Linear` and discard the adapter branches.

```python
class LoRALinear(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return base_out + self.scale * lora_out
```

For a $768 \times 768$ projection (`589,824` weights), rank $r = 8$ trains only $8 \times (768 + 768) = 12,288$ parameters—**2.1%** of the layer—shrinking AdamW optimizer memory dramatically.

## 2. Direct Preference Optimization (DPO)

In classic **RLHF**, you train a separate reward model on human preference pairs $(x, y_w, y_l)$ (where $y_w$ is **chosen** and $y_l$ is **rejected**) and then run PPO against that reward model with a KL penalty to keep the policy $\pi_\theta$ close to the frozen SFT checkpoint $\pi_{\text{ref}}$.

**DPO** (Rafailov et al., 2023) notices that the optimal KL-regularized RL policy has a closed-form relationship to its reward:

$$
r^*(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
$$

When you plug $r^*$ into the Bradley–Terry preference model $P(y_w \succ y_l \mid x) = \sigma(r^*(x, y_w) - r^*(x, y_l))$, the intractable partition function $\log Z(x)$ **cancels out completely**:

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]
$$

```mermaid
flowchart LR
    P["Prompt x + (y_w chosen, y_l rejected)"] --> REF["Frozen Reference π_ref<br/>no grad"]
    P --> POL["Trainable Policy π_θ<br/>LoRA adapters"]
    REF --> M["Implicit Reward Margin<br/>β · (Δ_chosen − Δ_rejected)"]
    POL --> M
    M --> L["DPO Loss = −log σ(margin)<br/>raise y_w, lower y_l, stay near π_ref"]
```

Read the code in `dpo_loss()` (`lab/post_train.py`) side by side with the equation:

```python
chosen_logratios = policy_chosen_logps - ref_chosen_logps
rejected_logratios = policy_rejected_logps - ref_rejected_logps
logits = beta * (chosen_logratios - rejected_logratios)
loss = -F.logsigmoid(logits).mean()
```

Notice what every piece does:
- **At step 0**, $\pi_\theta = \pi_{\text{ref}}$, so both log-ratios are `0`, the margin is `0`, and $\mathcal{L}_{\text{DPO}} = -\log(0.5) = \ln 2 \approx 0.693$.
- **$\beta$ controls the KL tether.** A larger $\beta$ saturates the sigmoid earlier, keeping $\pi_\theta$ close to $\pi_{\text{ref}}$. A tiny $\beta$ lets log-probabilities swing much farther, driving up `log_ratio_drift` (our per-token mean $|\log \pi_\theta - \log \pi_{\text{ref}}|$ drift proxy across preference pairs—a practical diagnostic rather than an online sampled $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$).
- **Prompt tokens are still masked (`-100`).** `sequence_logprobs()` sums log-probabilities strictly over assistant completion tokens—just like Lesson 10.

```widget
lora-dpo-lab
```

## 3. Run the LoRA and β ablations

`scripts/train_dpo.py` runs a quick 50-step SFT warmup on a fresh `1.2M` `Transformer` to create a neutral frozen reference model $\pi_{\text{ref}}$, clones it into $\pi_\theta$, wraps attention and MLP layers in `LoRALinear` (unless `--lora-rank 0`), and trains DPO on `(chosen, rejected)` pairs where chosen answers are concise and factual while rejected answers are sycophantic filler. Training and validation use **strictly disjoint topics and prompt phrasings** so held-out `pass_at_1` measures generalization of the preference style rather than memorization. At the end of a LoRA run, it calls `merge_lora()` and prints `max_logit_diff` to verify the merged weights match within floating-point tolerance.

Click **Show code** on any card to inspect `scripts/train_dpo.py` and `lab/post_train.py`, then run all three to compare in **Metrics** and **Rollouts**:

1. **LoRA DPO (`lora_rank: 8, beta: 0.1`):** trains only `~7.8%` of parameters while separating `reward_margin` and raising held-out preference accuracy (`pass_at_1`).
2. **Full-weight DPO (`lora_rank: 0, beta: 0.1`):** trains 100% of weights—compare its margin, `val_loss`, and `log_ratio_drift` against LoRA.
3. **Weak KL tether (`lora_rank: 8, beta: 0.01`):** lowers $\beta$ by `10×`—watch `log_ratio_drift` climb much higher as the policy moves farther from $\pi_{\text{ref}}$.

```run
kind: train_dpo
name: m4-dpo-lora-r8
steps: 120
lora_rank: 8
beta: 0.1
```

```run
kind: train_dpo
name: m4-dpo-full-ft
steps: 120
lora_rank: 0
beta: 0.1
```

```run
kind: train_dpo
name: m4-dpo-low-beta
steps: 120
lora_rank: 8
beta: 0.01
```

## 4. Check yourself

1. In `LoRALinear`, what breaks if you initialize **both** `lora_A` and `lora_B` to zero instead of only `lora_B`?
   <details>
   <summary>Show answer</summary>

   By the chain rule, $\partial \mathcal{L} / \partial A = B^T (\dots)$ and $\partial \mathcal{L} / \partial B = (\dots) A^T$. If both $A = 0$ and $B = 0$, both gradients are identically zero on every step and the adapter never learns anything. Zero-initializing only $B$ gives $\Delta W = B A = 0$ at step 0 while keeping $\partial \mathcal{L} / \partial B \ne 0$.
   </details>

2. What is the exact DPO loss on step 0 before the first optimizer step (when $\pi_\theta = \pi_{\text{ref}}$), regardless of $\beta$?
   <details>
   <summary>Show answer</summary>

   $\ln 2 \approx 0.6931$. When $\pi_\theta = \pi_{\text{ref}}$, both log-ratios equal $0$, so $\beta(0 - 0) = 0$ and $-\log \sigma(0) = -\log(0.5) = \ln 2$. Seeing step-0 DPO loss start far from `0.693` is an immediate sign of a bug in your reference model copy or LoRA zero-init.
   </details>

3. Why does DPO include a frozen reference $\pi_{\text{ref}}$ instead of simply maximizing $\log \pi_\theta(y_w \mid x) - \log \pi_\theta(y_l \mid x)$?
   <details>
   <summary>Show answer</summary>

   $\pi_{\text{ref}}$ enters directly from solving the KL-regularized RL objective $\max_\pi \mathbb{E}[r(x, y)] - \beta D_{\text{KL}}(\pi \| \pi_{\text{ref}})$. Subtracting $\log \pi_{\text{ref}}$ measures the *change* from the SFT prior so the objective has a finite optimum anchored to $\pi_{\text{ref}}$ rather than pushing logits to $\pm\infty$ on a degenerate argmax. *(Note: even with $\pi_{\text{ref}}$, DPO can still lower the absolute likelihood of both $y_w$ and $y_l$—known as likelihood displacement—which is why practitioners monitor both margin and generation quality alongside $\beta$.)*
   </details>

## Further reading

- Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Sebastian Raschka, [LoRA and DoRA from Scratch](https://magazine.sebastianraschka.com/p/lora-and-dora-from-scratch).
- Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290). The DPO paper.
- Razin et al., [Unintentional Unalignment: Likelihood Displacement in DPO](https://arxiv.org/abs/2410.08847). How DPO can lower the probability of the chosen answer.
