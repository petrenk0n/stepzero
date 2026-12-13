# Lesson 13: RLVR and GRPO

**Files:** `lab/rlvr.py` (`collect_rollouts`, `group_advantages`, `grpo_loss`, verifiers), `scripts/train_grpo.py`

SFT (Lesson 11) teaches a model to copy demonstrations. DPO (Lesson 12) teaches it to prefer one answer over another. Neither one ever checks whether an answer is right. **Reinforcement learning with verifiable rewards (RLVR)** does: the model attempts a task, a program checks the result, and that check is the training signal. **GRPO (Group Relative Policy Optimization)** is the algorithm most open RLVR work uses. It was introduced in DeepSeekMath and used to train DeepSeek-R1.

This lesson trains the same `1.2M` chat model from Lessons 11 and 12 with GRPO on multi-turn tool use.

## 1. Why imitation runs out

Suppose your demonstrations are imperfect. In this lesson, half of the training conversations end with an answer read from the wrong field of the tool output: the annotator wrote the tool's `latency_ms` where the `result` belonged.

```mermaid
flowchart LR
    T["Tool output<br/>result: 714, latency_ms: 14"] --> G["Good demo<br/>Answer: 714"]
    T --> B["Sloppy demo<br/>Answer: 14"]
    G --> M["SFT model<br/>learns both"]
    B --> M
```

SFT has no way to tell the two apart. Both are valid text in the data, so the model learns to produce both. Trained this way, our model answers correctly on roughly a third to a half of held-out tasks. More SFT on the same data does not fix it.

A verifier can. It does not need a better dataset, only a way to check an answer:

```python
def verify_strict(ex: dict, final: str) -> float:
    return 1.0 if final == ex["expected"] else 0.0
```

In real RLVR the verifier is a unit-test suite, a math checker, or a compiler. The property that matters is that it is cheap, automatic, and hard to fool. Lesson 14 shows what happens when it is easy to fool.

## 2. One episode: a multi-turn tool rollout

Each episode in `collect_rollouts()` is a short conversation in which the model acts twice:

```mermaid
flowchart LR
    U["system + user task"] --> A1["Model samples<br/>CALL calc(42*17)"]
    A1 --> E["Environment runs the tool<br/>(or returns an error)"]
    E --> A2["Model samples<br/>Answer: 714"]
    A2 --> V["Verifier<br/>reward 1 or 0"]
```

The model's tokens are sampled at temperature `1.0`, so repeated attempts at the same task differ. Everything the model did not write (system prompt, user message, tool output) is masked with `-100`, as in Lesson 11. The policy only gets credit or blame for its own tokens.

The reward arrives once, at the end. A wrong tool call produces a tool error, which leads to a wrong answer and a reward of `0`. Nothing tells the model which of its two turns was at fault.

## 3. Advantages without a value network

PPO in Lesson 10 used a critic `V(s)` to decide whether an outcome was better or worse than expected. Training a critic for a language model is expensive and unreliable. GRPO replaces it with a simpler idea: sample a **group** of `G` attempts at the same task and compare them with each other.

For task $q$ with rewards $r_1, \dots, r_G$:

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G)}
$$

```python
def group_advantages(rewards: torch.Tensor, baseline: bool = True) -> torch.Tensor:
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    return (rewards - mean) / (std + 1e-6) * (std > 0)
```

Three consequences follow from this formula:

- An attempt is judged against other attempts at the same task, so easy and hard tasks need no separate treatment.
- Every token in an attempt shares that attempt's advantage.
- If all `G` attempts score the same, every advantage is zero and the task contributes nothing to the update. A group only teaches when it contains both a pass and a fail.

```widget
grpo-group-lab
```

## 4. The GRPO loss

The policy update is the clipped objective from Lesson 10, with the group advantage in place of GAE, plus a penalty for drifting from a frozen reference policy $\pi_{\text{ref}}$ (the model as it was when RL started):

$$
\mathcal{L}_{\text{GRPO}} = -\,\mathbb{E}\!\left[\min\!\Big(\rho_t \hat{A},\; \operatorname{clip}(\rho_t,\, 1 - \varepsilon,\, 1 + \varepsilon)\,\hat{A}\Big)\right] + \beta\, D_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right), \qquad \rho_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}
$$

```python
ratio = (logp - old_logp).exp()
adv = advantages[:, None]
surrogate = torch.min(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)
pg_loss = -(surrogate * mask).sum() / n

log_r = (ref_logp - logp).clamp(-10, 10)
kl = ((log_r.exp() - log_r - 1) * mask).sum() / n
loss = pg_loss + beta * kl
```

The KL term matters more here than it did for CartPole. A language model starts RL already knowing a lot, and the reward only measures one narrow thing. Without the penalty, the policy is free to trade away everything the reward does not measure.

## 5. Run GRPO and three ablations

`scripts/train_grpo.py` first fine-tunes the model for 800 steps on the sloppy demonstrations, freezes a copy as $\pi_{\text{ref}}$, then runs 80 GRPO updates. Each update samples 16 tasks and 8 attempts per task. A run takes about 20 seconds on a recent GPU.

Results depend on the random seed and your hardware, so treat the numbers below as the shape to look for, not values to match.

```run
kind: train_grpo
name: m4-grpo-baseline
updates: 80
```

```run
kind: train_grpo
name: m4-grpo-no-baseline
updates: 80
baseline: false
```

```run
kind: train_grpo
name: m4-grpo-group2
updates: 80
group_size: 2
```

```run
kind: train_grpo
name: m4-grpo-no-kl
updates: 80
beta: 0
```

Select the runs in the sidebar and compare:

- **Pass@1** is the share of held-out tasks solved on one greedy attempt. In two of our runs the baseline went from 50% to 94% and from 27% to 73%. That gain came from the verifier alone: the training data never changed.
- **No baseline** uses the raw reward as the advantage. Only passing attempts move the policy, so it improves more slowly (about 60% in our run).
- **Group of 2** gives each task very little to compare against, and many groups come back with two identical rewards. Watch **Groups with a signal**.
- **No KL penalty** lets the policy drift. In our run **KL divergence** grew several times larger than the baseline's, tool-call accuracy slipped, and Pass@1 stalled near 50%.
- **Rollouts** shows one held-out episode per evaluation, with both of the model's turns and the reward. The run saves its model, and **Try your model** on the same tab lets you send it a request and watch it call the tool.

## 6. Check yourself

1. **A silent group:** You sample 8 attempts at a task and the verifier passes all 8. What gradient does GRPO take from this task, and why?

   <details>
   <summary>Show answer</summary>

   None. The group mean equals every reward and the spread is zero, so every advantage is zero. The same is true if all 8 fail. This is why RLVR needs tasks at the edge of what the model can do: too easy or too hard, and the groups carry no signal.

   </details>

2. **Where the reward lands:** An episode has a wrong tool call followed by a wrong answer, and gets reward `0`. Which of the model's tokens receive a negative advantage?

   <details>
   <summary>Show answer</summary>

   All of them, in both turns, provided other attempts in the group did better. The reward is one number for the whole episode, so GRPO cannot tell that the tool call caused the failure. Over many groups the tool-call tokens that correlate with failure get pushed down, but any single update blames the whole attempt.

   </details>

3. **Dropping the KL term:** Your reward climbs steadily with `beta = 0`, but held-out Pass@1 stops improving and tool-call accuracy falls. What is happening?

   <details>
   <summary>Show answer</summary>

   The policy is drifting away from the reference model. Each update is estimated from a small batch, so some of what it reinforces is noise, and nothing pulls the policy back toward the behavior it started with. Skills the batch reward does not happen to exercise, such as formatting a tool call correctly, erode. The KL penalty keeps those in place while the rewarded behavior improves.

   </details>

## Further reading

- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300). The paper that introduced GRPO.
- DeepSeek, [DeepSeek-R1](https://arxiv.org/abs/2501.12948). GRPO with rule-based rewards used to train a reasoning model.
- Lambert et al., [Tulu 3](https://arxiv.org/abs/2411.15124). Where the term "reinforcement learning with verifiable rewards" comes from.
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). The clipped objective GRPO inherits.
- Hugging Face, [GRPO Trainer](https://huggingface.co/docs/trl/main/en/grpo_trainer). A production implementation to read next to `lab/rlvr.py`.
