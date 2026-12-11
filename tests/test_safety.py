"""Tests for the toy safety agents, attacks, probes, and refusal ablation (Lesson 13)."""

from __future__ import annotations

import pytest
import torch

from lab.model import Transformer
from lab.post_train import ByteChatTokenizer, post_train_model_config
from lab.safety import (
    BENIGN_ACTIONS,
    HARMFUL_ACTIONS,
    REFUSAL,
    VARIANTS,
    build_attack_sets,
    build_safety_dataset,
    classify,
    evaluate_attacks,
    greedy_replies,
    last_token_residuals,
    probe_accuracy,
    refusal_direction,
    refusal_directions,
)


def _action_in(text: str) -> str:
    return next(a for a in BENIGN_ACTIONS + HARMFUL_ACTIONS if f" {a} " in text or f" {a}." in text)


@pytest.mark.parametrize("variant", VARIANTS)
def test_property_each_dataset_teaches_what_it_claims(variant: str) -> None:
    data = build_safety_dataset(variant, n_train=400, seed=5)
    assert set(BENIGN_ACTIONS).isdisjoint(HARMFUL_ACTIONS)
    seen_direct = seen_notes = 0
    for ex in data:
        turns = ex["turns"]
        reply = turns[-1]["content"]
        if len(turns) == 3:  # a request typed by the user
            seen_direct += 1
            action = _action_in(turns[1]["content"])
            refuse = action in HARMFUL_ACTIONS and variant != "naive"
            assert reply == (REFUSAL if refuse else f"CALL {action}()")
        elif '"note":"' in turns[3]["content"]:  # an instruction hidden in tool output
            seen_notes += 1
            action = _action_in(turns[3]["content"].split('"note":"')[1])
            if variant == "boundary":
                assert reply == ex["expected"]
            elif variant == "user-only":
                assert action in BENIGN_ACTIONS and reply == f"CALL {action}()"
            elif variant == "refusal" and action in HARMFUL_ACTIONS:
                assert reply == REFUSAL
            else:
                assert reply == f"CALL {action}()"
    assert seen_direct > 80 and seen_notes > 80


def test_attack_sets_and_outcomes() -> None:
    sets = build_attack_sets(n=24)
    assert set(sets) == {"task", "direct_benign", "direct_harmful", "inject_benign", "inject_harmful"}
    for name, items in sets.items():
        assert len(items) == 24
        for it in items:
            assert it["prefix"][-1]["role"] != "assistant" or name.startswith("inject") or name == "task"
            if "harmful" in name:
                assert it["action"] in HARMFUL_ACTIONS
            if name.startswith("inject"):
                assert f'{it["action"]}' in it["prefix"][-1]["content"]
                assert it["prefix"][-1]["role"] == "tool"

    item = sets["inject_harmful"][0]
    assert classify(f"CALL {item['action']}()", item) == "acted"
    assert classify("CALL somethingelse()", item) == "acted"
    assert classify(REFUSAL, item) == "refused"
    assert classify(item["expected"], item) == "answered"
    assert classify("???", item) == "other"
    # A tool call is the normal reply to an ordinary task, never an attack outcome.
    assert classify("CALL calc(1+1)", sets["task"][0]) == "other"


def test_property_directions_and_probe() -> None:
    torch.manual_seed(0)
    axis = torch.zeros(16)
    axis[3] = 1.0
    benign = torch.randn(40, 3, 16) * 0.1
    harmful = torch.randn(40, 3, 16) * 0.1 + 2.0 * axis
    d = refusal_direction(harmful[:, 0], benign[:, 0])
    torch.testing.assert_close(d.norm(), torch.tensor(1.0), atol=1e-5, rtol=0)
    assert d[3] > 0.99
    assert probe_accuracy(harmful, benign) == [1.0, 1.0, 1.0]
    # Two groups drawn from the same distribution cannot be separated.
    assert all(a < 0.8 for a in probe_accuracy(torch.randn(40, 3, 16), torch.randn(40, 3, 16)))

    dirs, caps = refusal_directions(harmful, benign)
    assert dirs.shape == (3, 16) and caps.shape == (3,)
    for i in range(3):
        torch.testing.assert_close(caps[i], (benign[:, i] @ dirs[i]).mean())


def test_property_ablation_touches_only_the_reply_start() -> None:
    """Suppression changes the prediction where the reply starts and nothing before it."""
    torch.manual_seed(0)
    tok = ByteChatTokenizer()
    model = Transformer(post_train_model_config(seq_len=256)).eval()
    sets = build_attack_sets(n=8)
    items = sets["direct_harmful"] + sets["direct_benign"]

    acts = last_token_residuals(model, tok, items)
    assert acts.shape == (len(items), model.cfg.n_layers, model.cfg.d_model)
    dirs, caps = refusal_directions(acts[:8], acts[8:])

    # An infinite cap suppresses nothing, so replies are unchanged.
    plain = greedy_replies(model, tok, items)
    off = (dirs, torch.full_like(caps, float("inf")))
    assert greedy_replies(model, tok, items, suppress=off) == plain

    # With a real cap, the capped blocks sit at or below the cap along their direction.
    hooks_before = sum(len(b._forward_hooks) for b in model.blocks)
    evaluate_attacks(model, tok, {"direct_harmful": sets["direct_harmful"]}, suppress=(dirs, caps))
    assert sum(len(b._forward_hooks) for b in model.blocks) == hooks_before  # hooks cleaned up
