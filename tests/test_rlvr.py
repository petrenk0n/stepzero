"""Tests for the RLVR / GRPO pieces in lab/rlvr.py (Lesson 13)."""

from __future__ import annotations

import random

import pytest
import torch

from lab.model import Transformer
from lab.post_train import END_ID, ByteChatTokenizer, build_sft_dataset, post_train_model_config
from lab.rlvr import (
    action_logprobs,
    collect_rollouts,
    group_advantages,
    grpo_loss,
    pad_rollouts,
    run_tool,
    sample_batch,
    sloppy_answer,
    sloppy_demonstrations,
    verify_lenient,
    verify_strict,
)


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    model = Transformer(post_train_model_config(seq_len=256))
    data, _ = build_sft_dataset(n_train=12, n_val=0, seed=3)
    return model, ByteChatTokenizer(), data


def test_verifiers_and_sloppy_answers() -> None:
    data, _ = build_sft_dataset(n_train=60, n_val=0, seed=1)
    differing = 0
    for ex in data:
        assert verify_strict(ex, ex["expected"]) == 1.0
        assert verify_lenient(ex, ex["expected"]) == 1.0
        wrong = sloppy_answer(ex)
        # A sloppy answer has the right shape, so the lenient verifier always accepts it.
        assert verify_lenient(ex, wrong) == 1.0
        if wrong != ex["expected"]:
            differing += 1
            assert verify_strict(ex, wrong) == 0.0
        assert verify_lenient(ex, "no idea") == 0.0
        assert verify_lenient(ex, ex["expected"] + " extra") == 0.0
    assert differing > 50

    sloppy = sloppy_demonstrations(data, 0.5, random.Random(0))
    changed = sum(a["turns"][-1] != b["turns"][-1] for a, b in zip(data, sloppy))
    assert 15 < changed < 45
    assert all(a["turns"][:-1] == b["turns"][:-1] for a, b in zip(data, sloppy))


def test_tool_environment_is_deterministic() -> None:
    data, _ = build_sft_dataset(n_train=6, n_val=0, seed=2)
    for ex in data:
        assert run_tool(ex, ex["tool_call"]) == ex["turns"][3]["content"]
        assert "error" in run_tool(ex, ex["tool_call"] + " ")
        assert "error" in run_tool(ex, "")


@pytest.mark.parametrize("groups,size", [(1, 2), (4, 8), (7, 5)])
def test_property_group_advantages(groups: int, size: int) -> None:
    torch.manual_seed(groups * 31 + size)
    rewards = (torch.rand(groups, size) > 0.5).float()
    rewards[0] = 1.0  # one group where every attempt passed
    adv = group_advantages(rewards)
    # A group with identical rewards carries no signal.
    assert torch.all(adv[0] == 0)
    # Advantages are centered within each group, and a pass always beats a fail.
    torch.testing.assert_close(adv.mean(dim=1), torch.zeros(groups), atol=1e-5, rtol=0)
    for g in range(groups):
        if 0 < rewards[g].sum() < size:
            assert adv[g][rewards[g] == 1].min() > 0 > adv[g][rewards[g] == 0].max()
            torch.testing.assert_close(adv[g].std(unbiased=False), torch.tensor(1.0), atol=1e-3, rtol=0)
    torch.testing.assert_close(group_advantages(rewards, baseline=False), rewards)


def test_property_sample_batch_ignores_right_padding(setup) -> None:
    """Greedy decoding a prompt in a mixed-length batch matches decoding it alone."""
    model, tok, data = setup
    prompts = [tok.encode_prompt_for_generation(ex["turns"][:2]) for ex in data[:6]]
    assert len({len(p) for p in prompts}) > 1
    together, logps = sample_batch(model, prompts, max_new=10, temperature=0.0)
    for p, out, lp in zip(prompts, together, logps):
        alone = sample_batch(model, [p], max_new=10, temperature=0.0)[0][0]
        assert out == alone
        assert len(out) <= 10 and END_ID not in out[:-1]
        assert len(lp) == len(out) and all(v <= 0 for v in lp)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_property_sampler_logprobs_match_the_trainer(setup, seed: int) -> None:
    """With the same weights and precision, the sampler and the trainer agree on every token.

    A BF16 sampler picks from slightly different probabilities: a real gap, but a small one.
    """
    model, tok, data = setup
    gaps = {}
    for bf16 in (False, True):
        torch.manual_seed(seed)
        groups = collect_rollouts(model, tok, data[:3], 4, verify_strict, bf16=bf16)
        flat = [r for g in groups for r in g]
        xs, ys = pad_rollouts(flat, torch.device("cpu"))
        for r in flat:
            assert len(r.sampler_logp) == sum(r.action_mask)
        with torch.no_grad():
            trainer = action_logprobs(model, xs, ys)[ys != -100]
        sampler = torch.tensor([lp for r in flat for lp in r.sampler_logp])
        gaps[bf16] = float((sampler - trainer).abs().max())
    assert gaps[False] < 1e-4
    assert gaps[False] < gaps[True] < 0.5


def test_rollout_masks_cover_exactly_the_sampled_tokens(setup) -> None:
    model, tok, data = setup
    torch.manual_seed(1)
    groups = collect_rollouts(model, tok, data[:3], 4, verify_strict)
    assert len(groups) == 3 and all(len(g) == 4 for g in groups)
    flat = [r for g in groups for r in g]
    xs, ys = pad_rollouts(flat, torch.device("cpu"))
    for i, r in enumerate(flat):
        assert len(r.tokens) == len(r.action_mask)
        assert r.reward in (0.0, 1.0)
        # Targets are exactly the sampled tokens, and nothing the environment wrote.
        sampled = [t for t, m in zip(r.tokens, r.action_mask) if m]
        assert ys[i][ys[i] != -100].tolist() == sampled
        assert not r.action_mask[0]
    logp = action_logprobs(model, xs, ys)
    assert torch.all(logp[ys == -100] == 0) and torch.all(logp <= 0)


def test_property_grpo_loss(setup) -> None:
    model, tok, data = setup
    torch.manual_seed(2)
    flat = [r for g in collect_rollouts(model, tok, data[:2], 4, verify_strict) for r in g]
    xs, ys = pad_rollouts(flat, torch.device("cpu"))
    with torch.no_grad():
        old = action_logprobs(model, xs, ys)

    # Before any update the ratio is 1 and the policy equals its reference: KL is 0, and with
    # zero advantages the loss and its gradient vanish.
    zero = grpo_loss(model, xs, ys, old, old, torch.zeros(len(flat)), beta=0.5)
    torch.testing.assert_close(zero.loss, torch.tensor(0.0), atol=1e-6, rtol=0)
    torch.testing.assert_close(zero.kl, torch.tensor(0.0), atol=1e-6, rtol=0)
    assert float(zero.clip_frac) == 0.0

    # The KL estimate is never negative, whatever the reference is.
    shifted = old - torch.rand_like(old) * (ys != -100)
    assert float(grpo_loss(model, xs, ys, old, shifted, torch.zeros(len(flat))).kl) >= 0

    # A positive advantage on one episode raises the probability of that episode's tokens.
    adv = torch.zeros(len(flat))
    adv[0] = 1.0
    model.zero_grad()
    grpo_loss(model, xs, ys, old, old, adv, beta=0.0).loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p -= 1e-3 * p.grad
        new = action_logprobs(model, xs, ys)
        assert new[0].sum() > old[0].sum()
        for p in model.parameters():
            if p.grad is not None:
                p += 1e-3 * p.grad
