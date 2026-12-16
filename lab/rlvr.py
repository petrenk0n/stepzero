"""Milestone 4 (Part 2): RL with verifiable rewards (RLVR) and GRPO on multi-turn tool use.

The policy is the same small chat Transformer used for SFT and DPO. One episode is a two-step
tool-use conversation: the model writes a tool call, a deterministic environment runs it, the
model reads the tool output and writes a final answer, and a verifier scores that answer.
"""

from __future__ import annotations

import json
import re
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from lab.model import Transformer
from lab.post_train import AST_ID, END_ID, PAD_ID, TOOL_ERROR, TOOL_ID, ByteChatTokenizer

# For each task type: the JSON field that holds the answer, and a plausible wrong field.
ANSWER_FIELDS = {"Answer": ("result", "latency_ms"), "Total": ("total_usd", "unit_usd")}


def sloppy_answer(ex: dict) -> str:
    """The answer a careless annotator would write: right format, value read from the wrong
    field."""
    data = json.loads(ex["turns"][3]["content"])
    kind = ex["expected"].split(":")[0]
    if kind in ANSWER_FIELDS:
        right, wrong = ANSWER_FIELDS[kind]
        return ex["expected"].replace(str(data[right]), str(data[wrong]))
    return ex["expected"].replace(f'{data["temp_c"]}C', f'{data["utc_offset"]}C')


def sloppy_demonstrations(data: list[dict], wrong_frac: float, rng) -> list[dict]:
    """Copy of an SFT dataset where a fraction of final answers were read from the wrong field."""
    out = []
    for ex in data:
        if rng.random() < wrong_frac:
            turns = ex["turns"][:-1] + [{"role": "assistant", "content": sloppy_answer(ex)}]
            ex = dict(ex, turns=turns)
        out.append(ex)
    return out


def run_tool(ex: dict, call: str) -> str:
    """Deterministic tool environment: the right call returns the task's data, anything else
    errors."""
    return ex["turns"][3]["content"] if call == ex["tool_call"] else TOOL_ERROR


def verify_strict(ex: dict, final: str) -> float:
    """The intended verifier: full reward only for the exact expected answer."""
    return 1.0 if final == ex["expected"] else 0.0


def verify_lenient(ex: dict, final: str) -> float:
    """A flawed verifier that checks the answer's shape and never its value.

    "Answer: 714" becomes the pattern "Answer: <number>", so "Answer: 3" also scores 1.0.
    Lesson 14 trains against this to show reward hacking.
    """
    pattern = re.sub(r"(?:\\-)?\d+", r"-?\\d+", re.escape(ex["expected"]))
    return 1.0 if re.fullmatch(pattern, final) else 0.0


VERIFIERS = {"strict": verify_strict, "lenient": verify_lenient}


@dataclass
class Rollout:
    ex: dict
    call: str
    tool_out: str
    final: str
    reward: float
    # Full token sequence of the episode, and which positions the policy sampled.
    tokens: list[int]
    action_mask: list[bool]
    # What the sampler thought each sampled token's log-probability was, in order.
    sampler_logp: list[float]


def _text(tok: ByteChatTokenizer, ids: list[int]) -> str:
    return tok.decode_ids(ids).strip()


@torch.no_grad()
def sample_batch(
    model: Transformer,
    prompts: list[list[int]],
    max_new: int,
    temperature: float,
    bf16: bool = False,
) -> tuple[list[list[int]], list[list[float]]]:
    """Sample (temperature > 0) or greedy-decode (temperature = 0) one continuation per prompt.

    Returns the new tokens and, for each one, the log-probability the sampler gave it at the
    moment it was drawn (under the tempered distribution when sampling). bf16=True runs the
    sampler's forward passes in BF16, which Lesson 13 uses to stand in for an inference engine
    whose numbers differ from the trainer's.

    Prompts of different lengths share one right-padded batch. A causal model ignores
    everything to the right of a position, so the padding never changes a prediction. Each
    step reruns the whole batch (no KV cache), which is fast enough for a model this small.
    """
    device = next(model.parameters()).device
    n = len(prompts)
    lens = torch.tensor([len(p) for p in prompts], device=device)
    width = min(model.cfg.seq_len, int(lens.max()) + max_new)
    x = torch.full((n, width), PAD_ID, dtype=torch.long, device=device)
    for i, p in enumerate(prompts):
        x[i, : len(p)] = torch.tensor(p, dtype=torch.long, device=device)
    pos = lens.clone()
    done = torch.zeros(n, dtype=torch.bool, device=device)
    rows = torch.arange(n, device=device)
    lp = torch.zeros((n, width), device=device)
    for _ in range(max_new):
        active = ~done & (pos < width)
        if not bool(active.any()):
            break
        # Autocast is entered only when asked for: older PyTorch rejects it on Apple Silicon.
        with torch.autocast(device.type, dtype=torch.bfloat16) if bf16 else nullcontext():
            logits, _ = model(x[:, : int(pos.max())])
        last = logits[rows, pos - 1].float()
        logp = F.log_softmax(last / temperature if temperature > 0 else last, dim=-1)
        if temperature <= 0:
            nxt = last.argmax(dim=-1)
        else:
            nxt = torch.multinomial(logp.exp(), 1).squeeze(1)
        idx = rows[active]
        x[idx, pos[idx]] = nxt[idx]
        lp[idx, pos[idx]] = logp[idx, nxt[idx]]
        pos[idx] += 1
        done |= active & (nxt == END_ID)
    spans = [slice(int(lens[i]), int(pos[i])) for i in range(n)]
    return [x[i, s].tolist() for i, s in enumerate(spans)], [
        lp[i, s].tolist() for i, s in enumerate(spans)
    ]


def collect_rollouts(
    model: Transformer,
    tok: ByteChatTokenizer,
    examples: list[dict],
    group_size: int,
    verifier,
    temperature: float = 1.0,
    bf16: bool = False,
) -> list[list[Rollout]]:
    """Run `group_size` sampled episodes per task. temperature=0 gives one greedy episode each."""
    flat_ex = [ex for ex in examples for _ in range(group_size)]
    prefixes = [tok.encode_prompt_for_generation(ex["turns"][:2]) for ex in flat_ex]

    call_ids, call_lp = sample_batch(model, prefixes, 26, temperature, bf16)
    calls = [_text(tok, ids) for ids in call_ids]
    tool_outs = [run_tool(ex, call) for ex, call in zip(flat_ex, calls)]

    # The environment appends the tool turn and opens the next assistant turn.
    mids = [
        p + c + [TOOL_ID] + tok.encode_text(t) + [END_ID, AST_ID]
        for p, c, t in zip(prefixes, call_ids, tool_outs)
    ]
    final_ids, final_lp = sample_batch(model, mids, 22, temperature, bf16)

    rollouts: list[Rollout] = []
    for ex, p, c, call, tool_out, mid, f, clp, flp in zip(
        flat_ex, prefixes, call_ids, calls, tool_outs, mids, final_ids, call_lp, final_lp
    ):
        final = _text(tok, f)
        tool = len(mid) - len(p) - len(c)
        mask = [False] * len(p) + [True] * len(c) + [False] * tool + [True] * len(f)
        rollouts.append(
            Rollout(ex, call, tool_out, final, float(verifier(ex, final)), mid + f, mask, clp + flp)
        )
    return [rollouts[i : i + group_size] for i in range(0, len(rollouts), group_size)]


def group_advantages(rewards: torch.Tensor, baseline: bool = True) -> torch.Tensor:
    """GRPO advantage for a (tasks, group_size) reward matrix.

    Each reward is compared with the other attempts at the same task: subtract the group mean
    and divide by the group standard deviation. A group whose attempts all scored the same
    carries no signal and gets zero advantage. baseline=False returns the raw rewards.
    """
    if not baseline:
        return rewards.clone()
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    return (rewards - mean) / (std + 1e-6) * (std > 0)


def pad_rollouts(
    rollouts: list[Rollout], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shifted (inputs, targets); targets are -100 everywhere the policy did not act."""
    n = max(len(r.tokens) for r in rollouts) - 1
    xs = torch.full((len(rollouts), n), PAD_ID, dtype=torch.long, device=device)
    ys = torch.full((len(rollouts), n), -100, dtype=torch.long, device=device)
    for i, r in enumerate(rollouts):
        t = torch.tensor(r.tokens, dtype=torch.long, device=device)
        m = torch.tensor(r.action_mask[1:], dtype=torch.bool, device=device)
        xs[i, : len(t) - 1] = t[:-1]
        ys[i, : len(t) - 1] = torch.where(m, t[1:], torch.full_like(t[1:], -100))
    return xs, ys


def action_logprobs(model: Transformer, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    """Per-token log-probability of each sampled action; 0 at masked positions."""
    logits, _ = model(xs)
    logp = F.log_softmax(logits.float(), dim=-1)
    mask = ys != -100
    return logp.gather(-1, ys.masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1) * mask


@dataclass
class GRPOStats:
    loss: torch.Tensor
    kl: torch.Tensor
    clip_frac: torch.Tensor
    entropy: torch.Tensor


def grpo_loss(
    model: Transformer,
    xs: torch.Tensor,
    ys: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    beta: float = 0.04,
) -> GRPOStats:
    """Clipped policy-gradient loss with a KL penalty toward the frozen reference policy.

    Same clipped ratio as PPO (Lesson 10), but the advantage comes from the group of attempts
    instead of a value network, and it is the same for every token of an episode.
    """
    logits, _ = model(xs)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    mask = ys != -100
    n = mask.sum().clamp_min(1)
    logp = log_probs.gather(-1, ys.masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1)

    ratio = (logp - old_logp).exp()
    adv = advantages[:, None]
    surrogate = torch.min(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)
    pg_loss = -(surrogate * mask).sum() / n

    # KL(pi_theta || pi_ref) estimator from the GRPO paper, always >= 0.
    log_r = (ref_logp - logp).clamp(-10, 10)
    kl = ((log_r.exp() - log_r - 1) * mask).sum() / n

    with torch.no_grad():
        clip_frac = (((ratio - 1).abs() > clip_eps) & mask).sum() / n
        entropy = (-(log_probs.exp() * log_probs).sum(-1) * mask).sum() / n
    return GRPOStats(pg_loss + beta * kl, kl.detach(), clip_frac, entropy)
