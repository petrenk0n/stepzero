"""Tests for the evaluation pieces in lab/evals.py (Lesson 15)."""

from __future__ import annotations

import random

import pytest
import torch

from lab.evals import build_arithmetic_splits, conversation, grade, reword, wilson_interval
from lab.model import Transformer
from lab.post_train import ByteChatTokenizer, post_train_model_config


def test_property_wilson_interval_brackets_the_score_and_narrows_with_n() -> None:
    rng = random.Random(0)
    for _ in range(500):
        n = rng.randint(1, 5000)
        k = rng.randint(0, n)
        lo, hi = wilson_interval(k, n)
        assert 0.0 <= lo <= k / n <= hi <= 1.0
        assert hi - lo > 0, "never zero width, even at 0% or 100%"
    widths = [wilson_interval(n // 2, n)[1] - wilson_interval(n // 2, n)[0] for n in (20, 200, 2000)]
    assert widths == sorted(widths, reverse=True)
    # Quadrupling the sample roughly halves the interval.
    w100, w400 = (wilson_interval(n // 2, n)[1] - wilson_interval(n // 2, n)[0] for n in (100, 400))
    assert 1.8 < w100 / w400 < 2.2


def test_wilson_interval_matches_known_values() -> None:
    lo, hi = wilson_interval(12, 16)
    assert lo == pytest.approx(0.505, abs=1e-3) and hi == pytest.approx(0.898, abs=1e-3)
    assert wilson_interval(0, 20)[0] == 0.0 and wilson_interval(0, 20)[1] == pytest.approx(0.161, abs=1e-3)


def test_property_splits_are_disjoint_correct_and_independent_of_training_seed() -> None:
    train, public, fresh = build_arithmetic_splits()
    assert (len(train), len(public), len(fresh)) == (1500, 200, 1000)
    questions = [it["question"] for it in train + public + fresh]
    assert len(set(questions)) == len(questions), "a question must never appear in two splits"
    for it in train[:50] + public[:50] + fresh[:50]:
        a, op, b = it["question"].removeprefix("What is ").removesuffix("?").split()
        want = int(a) + int(b) if op == "+" else int(a) - int(b)
        assert it["expected"] == f"Answer: {want}"
    assert build_arithmetic_splits() == (train, public, fresh)


def test_reword_keeps_the_arithmetic_and_changes_the_surface() -> None:
    assert reword("What is 47 + 85?") == "what is 47 + 85"
    item = {"question": "What is 47 + 85?", "expected": "Answer: 132"}
    assert conversation(item)[1]["content"] == "What is 47 + 85?"
    assert conversation(item, reword(item["question"]))[1]["content"] == "what is 47 + 85"
    assert conversation(item)[-1] == {"role": "assistant", "content": "Answer: 132"}


def test_grade_is_deterministic_when_greedy_and_counts_any_matching_attempt() -> None:
    torch.manual_seed(0)
    tok = ByteChatTokenizer()
    model = Transformer(post_train_model_config(seq_len=96))
    _, _, fresh = build_arithmetic_splits()
    items = fresh[:12]

    greedy_a, texts_a = grade(model, tok, items)
    greedy_b, texts_b = grade(model, tok, items)
    assert greedy_a == greedy_b and texts_a == texts_b, "greedy grading is deterministic"
    assert len(greedy_a) == len(items)
    assert model.training, "grade must restore train mode"

    # Rig the expected answers so the untrained model's own greedy output counts as correct.
    rigged = [{**it, "expected": text} for it, text in zip(items, texts_a)]
    assert grade(model, tok, rigged)[0] == [True] * len(items)
    assert grade(model, tok, rigged, attempts=3)[0] == [True] * len(items)
    # Rigging only the first item must pass only the first item, however many attempts are made.
    partial = [rigged[0]] + [{**it, "expected": "never this"} for it in items[1:]]
    assert grade(model, tok, partial, attempts=3)[0] == [True] + [False] * (len(items) - 1)
    sampled, _ = grade(model, tok, partial, temperature=1.0, attempts=4)
    assert sampled[1:] == [False] * (len(items) - 1)
