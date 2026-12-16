"""Evaluation pieces for Lesson 15: a closed-book task, scoring, and error bars."""

from __future__ import annotations

import math
import random

import torch

from lab.model import Transformer
from lab.post_train import ByteChatTokenizer
from lab.rlvr import sample_batch

SYSTEM = "Answer with the number only."


def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for an accuracy measured as `correct` out of `n`.

    Unlike the textbook p +/- z*sqrt(p(1-p)/n), this stays inside [0, 1] and does not
    collapse to zero width when every answer is right or every answer is wrong.
    """
    assert 0 <= correct <= n and n > 0
    p = correct / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def build_arithmetic_splits(
    n_train: int = 1500, n_public: int = 200, n_fresh: int = 1000, seed: int = 0
) -> tuple[list[dict], list[dict], list[dict]]:
    """Two-digit addition and subtraction with no tool to call: the model has to compute.

    Returns (train, public test, fresh test). No question appears in more than one split.
    The split depends only on `seed`, so runs with different training seeds share test sets.
    """
    problems = [(a, op, b) for a in range(10, 100) for b in range(10, 100) for op in "+-"]
    random.Random(seed).shuffle(problems)
    assert n_train + n_public + n_fresh <= len(problems)
    items = [
        {
            "question": f"What is {a} {op} {b}?",
            "expected": f"Answer: {a + b if op == '+' else a - b}",
        }
        for a, op, b in problems[: n_train + n_public + n_fresh]
    ]
    return items[:n_train], items[n_train : n_train + n_public], items[n_train + n_public :]


def reword(question: str) -> str:
    """The same question typed casually: lowercase, no question mark."""
    return question.lower().rstrip("?")


def conversation(item: dict, question: str | None = None) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question or item["question"]},
        {"role": "assistant", "content": item["expected"]},
    ]


@torch.no_grad()
def grade(
    model: Transformer,
    tok: ByteChatTokenizer,
    items: list[dict],
    *,
    temperature: float = 0.0,
    attempts: int = 1,
    reworded: bool = False,
) -> tuple[list[bool], list[str]]:
    """Answer every item `attempts` times. An item passes if any attempt matches exactly.

    Returns (passed per item, first attempt's text per item). With temperature 0 the
    attempts are identical, so more than one only makes sense when sampling.
    """
    was_training = model.training
    model.eval()
    prompts = [
        tok.encode_prompt_for_generation(
            conversation(it, reword(it["question"]) if reworded else None)[:-1]
        )
        for it in items
    ]
    outs, _ = sample_batch(model, prompts * attempts, max_new=16, temperature=temperature)
    texts = [tok.decode_ids(o).strip() for o in outs]
    n = len(items)
    passed = [
        any(texts[k * n + i] == items[i]["expected"] for k in range(attempts)) for i in range(n)
    ]
    if was_training:
        model.train()
    return passed, texts[:n]
