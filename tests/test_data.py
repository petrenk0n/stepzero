"""Tests for corpus cleaning: exact and near dedup, quality filters, and the dirty corpus (Lesson 16)."""

from __future__ import annotations

import random

from lab.data import (
    clean_corpus,
    dedup_exact,
    dedup_near,
    drop_overlap,
    make_dirty_corpus,
    quality_problem,
)

WORDS = (
    "the a little big red blue happy sad dog cat bird tree ball house mom dad girl boy ran "
    "jumped played found saw gave took said smiled laughed cried went came looked wanted liked "
    "park garden river toy cake friend day night sun moon rain snow water flower grass sky"
).split()


def _story(seed: int, n_words: int = 90) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(n_words)).capitalize() + "."


def test_exact_dedup_ignores_case_and_spacing_and_keeps_first_copies() -> None:
    a, b = _story(1), _story(2)
    docs = [a, b, a.upper(), "  " + b.replace(" ", "   "), _story(3)]
    assert dedup_exact(docs) == [0, 1, 4]


def test_near_dedup_drops_edited_copies_and_keeps_different_stories() -> None:
    originals = [_story(i) for i in range(40)]
    assert dedup_near(originals) == list(range(40))

    edited = []
    for i, doc in enumerate(originals):
        words = doc.split()
        words[10 + i % 50] = "the"
        edited.append(" ".join(words) if i % 2 else doc + " Read more stories on our site.")
    kept = dedup_near(originals + edited)
    assert kept[:40] == list(range(40))
    # An edit that changes all three of a story's smallest k-grams hides it from the lookup
    assert len(kept) <= 44


def test_quality_filters_name_the_problem() -> None:
    assert quality_problem(_story(5)) is None
    assert quality_problem("Once upon a time.") == "too short"
    assert quality_problem(" ".join(["Click here to win a free prize!"] * 30)) == "repetitive"
    assert quality_problem(" ".join(f"{i:04x} {i * 37}" for i in range(60))) == "not prose"


def test_dirty_corpus_has_the_stated_mix_and_cleaning_recovers_the_distinct_stories() -> None:
    clean = [_story(i) for i in range(1000)]
    dirty, made = make_dirty_corpus(clean, seed=0, n_viral=20)
    assert len(dirty) == len(clean)
    assert made["distinct stories"] == 400 and made["exact copies"] + made["near copies"] == 400
    assert made["spam"] + made["number tables"] + made["fragments"] == 200

    kept, removed = clean_corpus(dirty)
    assert sum(removed.values()) + len(kept) == len(dirty)
    assert set(kept) <= set(dirty)
    # Every distinct story survives or loses to a near-identical one; no junk gets through
    assert 380 <= len(kept) <= 400
    assert all(quality_problem(doc) is None for doc in kept)
    assert removed["exact duplicate"] > 0 and removed["near duplicate"] > 0


def test_drop_overlap_removes_test_documents_from_training() -> None:
    train = [_story(i) for i in range(20)]
    test = [train[3].upper(), train[7], _story(99)]
    kept = drop_overlap(train, test)
    assert len(kept) == 18 and train[3] not in kept and train[7] not in kept
