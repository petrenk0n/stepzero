# Lesson 09: Policy gradients and PPO

**Files:** `lab/rl.py` (`VectorCartPole`, `ActorCritic`, `compute_gae`, `ppo_update`), `scripts/train_ppo.py`

Every lesson so far trained models with **supervised learning**: we had exact ground-truth target tokens `y` and told the model *"make `p(y)` higher."* In **Reinforcement Learning (RL)**, nobody hands you the right answer—you only get a scalar **reward** telling you whether an entire trajectory succeeded or failed.

Mastering **PPO (Proximal Policy Optimization)** on a 5-second physics environment (`VectorCartPole`) builds the mathematical foundation for modern LLM post-training (**RLHF** and **GRPO**, planned for Lesson 12).

## 1. How RL maps directly onto LLMs

RL looks unfamiliar only because of its vocabulary. Every piece has an exact 1-to-1 counterpart in LLM post-training:

| RL concept | CartPole (`lab/rl.py`) | LLM RL / GRPO (Milestone 4) |
| --- | --- | --- |
| **State (`s_t`)** | Cart position, velocity, pole angle, angular velocity | Prompt + tokens generated so far |
| **Policy (`π(a \| s)`)** | Small MLP outputting left/right logits | The Transformer outputting `50,304` token logits |
| **Action (`a_t`)** | Push left (`0`) or right (`1`) | Next sampled token ID |
| **Reward (`r_t`)** | `+1` for each step the pole stays upright (max `500`) | Verifier score (`1.0` if tests/math pass, `0.0` if fail) |
| **Value head (`V(s)`)** | Critic MLP predicting expected future return | Critic head (in PPO) or **group mean reward** (in GRPO) |

```mermaid
flowchart LR
    E["64× VectorCartPole envs<br/>collect 128 steps each"] --> G["Compute Advantages (GAE)<br/>A_t = how much better than V(s_t)?"]
    G --> P["PPO Clipped Update (4 epochs)<br/>nudge π toward A > 0, away from A < 0<br/>clamp ratio r inside [1−ε, 1+ε]"]
    P -->|"updated policy π_new"| E
```

## 2. Advantages and GAE (`compute_gae`)

Raw rewards are too noisy for clean updates. Suppose every episode gets `+50` reward—an action from a `+52` episode should be reinforced, while an action from a `+20` episode should be discouraged, even though `+20` is still positive.

That's why policy gradients weight updates by the **Advantage (`A_t`)**: *how much better was this action than what our critic `V(s_t)` expected?*
- **`A_t > 0`:** better than expected → increase `log π(a_t | s_t)`.
- **`A_t < 0`:** worse than expected → decrease `log π(a_t | s_t)`.

In `lab/rl.py`, `compute_gae()` (**Generalized Advantage Estimation**) blends 1-step bootstrapping ($\lambda = 0$, low variance, higher bias) with full Monte Carlo returns ($\lambda = 1$, zero bias, high variance):

$$
\hat{A}_t = \sum_{l=0}^{T - t - 1} (\gamma \lambda)^l \, \delta_{t+l}, \qquad \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

```python
for t in reversed(range(steps)):
    next_non_terminal = 1.0 - dones[t]
    next_val = next_value if t == steps - 1 else values[t + 1]
    delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
    last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
    advantages[t] = last_gae
```

Setting `gae_lambda = 0.95` propagates delayed consequences cleanly backward across dozens of steps while keeping gradient variance low.

## 3. Why PPO clips the probability ratio

Unlike supervised learning on a fixed dataset, RL **generates its own training data**. If one aggressive gradient step pushes your policy too far in a bad direction, the next rollout collects terrible data, which creates worse gradients—a death spiral called **policy collapse**.

**PPO** measures how much the new policy has moved from the rollout policy using the probability ratio:

$$
r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} = \exp\!\Big(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t)\Big)
$$

At the start of an update, $r_t = 1.0$. PPO maximizes the **clipped surrogate objective** (`ppo_update` in `lab/rl.py`):

$$
\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t\!\left[\min\!\Big(r_t(\theta)\,\hat{A}_t,\; \operatorname{clip}\!\big(r_t(\theta),\, 1 - \varepsilon,\, 1 + \varepsilon\big)\,\hat{A}_t\Big)\right]
$$

```python
log_ratio = new_logprob - old_logprobs[idx]
ratio = log_ratio.exp()

pg_loss1 = -mb_adv * ratio
pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
pg_loss = torch.max(pg_loss1, pg_loss2).mean()

loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent_loss
```

Look closely at what `torch.max` (minimizing the negated objective) does:
- If **`A > 0`** (good action) and `r` rises past `1 + ε` (`1.20`), the objective **flattens out**—gradient becomes `0`, refusing to over-commit on a single batch.
- If **`A < 0`** (bad action) and `r` drops below `1 - ε` (`0.80`), the objective also flattens out—refusing to zero out an action too violently.
- **`- ent_coef * ent_loss` (Entropy Bonus):** gently rewards keeping token/action probabilities spread out so the policy keeps exploring instead of locking onto a mediocre habit early.

You will see this same `ratio` + `clamp(1 - eps, 1 + eps)` formula again when we build **GRPO** for LLMs in the upcoming Lesson 12.

```widget
ppo-clip-lab
```

## 4. Run the PPO clipping & entropy ablations

`scripts/train_ppo.py` runs `64` vectorized CartPole environments in parallel—finishing `80` PPO updates (`655k` environment steps) in **under 10 seconds** even on a laptop CPU.

Run the healthy baseline, then break it two classic ways:
1. **Standard PPO** (`clip_eps = 0.2`, `ent_coef = 0.01`): smoothly solves CartPole (`500 / 500` steps).
2. **No PPO clipping** (`clip_eps = 10.0`, higher `lr = 0.002`): watch `kl` spike and reward destabilize without the trust region.
3. **Zero entropy bonus** (`ent_coef = 0.0`): watch `entropy` drop faster and compare exploration/stability.

```run
kind: train_ppo
name: m3-ppo-baseline
updates: 80
clip_eps: 0.2
ent_coef: 0.01
```

```run
kind: train_ppo
name: m3-ppo-noclip
updates: 80
clip_eps: 10.0
ent_coef: 0.01
lr: 0.002
```

```run
kind: train_ppo
name: m3-ppo-no-entropy
updates: 80
clip_eps: 0.2
ent_coef: 0.0
```

Select all three runs in the sidebar and inspect:
- **Metrics → RL diagnostics:** compare **Verifier reward** (`0 → 1.0`, normalized `return / 500`), **Response / episode length** (`0 → 500` steps), **KL divergence**, **Policy entropy**, and **PPO clip fraction**.
- **Rollouts:** see greedy evaluation checkpoints progress from falling immediately to holding the pole upright for all `500` steps.

## 5. Check yourself

1. **Why clipping flattens the gradient:** Suppose an action has positive advantage `A = +1.5`, `clip_eps = 0.2`, and after one minibatch step the probability ratio is `r = 1.35`. What is the PPO policy gradient with respect to `r` for this sample?

   <details>
   <summary>Show answer</summary>

   **`0.0`.** Because `A > 0` and `r = 1.35 > 1 + 0.2 = 1.20`, `min(r·A, 1.20·A)` selects the constant clipped branch `1.20·A`, whose derivative with respect to `r` is zero. PPO refuses to push this action's probability any higher on the same stale rollout batch.

   </details>

2. **Why RL needs advantages instead of raw returns:** In CartPole, every episode has a positive return (at least `+10`, up to `+500`). What goes wrong if you use raw episode return instead of advantage `R_t - V(s_t)`?

   <details>
   <summary>Show answer</summary>

   Every single action—even terrible moves that made the pole fall at step 12—has a positive weight, so the optimizer tries to push up the probability of *all* sampled actions, creating huge gradient variance and noisy learning. Subtracting a baseline (`V(s_t)` in PPO, or the group mean reward in GRPO) centers updates so better-than-average actions get `+` weight and worse-than-average actions get `-` weight.

   </details>

3. **Reading RL curves in the dashboard:** Halfway through an RL run (either CartPole or LLM RLVR), you see **Policy entropy** plunge near `0.0` while **KL divergence** spikes sharply upward and **reward** stops improving. What happened?

   <details>
   <summary>Show answer</summary>

   **Policy / entropy collapse:** the policy drifted too far from the previous distribution (`KL` spike) and became overly deterministic (`entropy → 0`), locking onto a narrow suboptimal behavior and stopping exploration. Lowering the learning rate, tightening `clip_eps` / adding a KL penalty, or increasing `ent_coef` prevents this.

   </details>

## Further reading

- OpenAI, [Spinning Up in Deep RL](https://spinningup.openai.com/en/latest/). The clearest introduction to policy gradients.
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) and [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438).
- Huang et al., [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/). The small details that decide whether PPO works.
- Lilian Weng, [Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/).
- Costa Huang, [CleanRL](https://github.com/vwxyzjn/cleanrl). Single-file reference implementations.
