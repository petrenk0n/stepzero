"""Lesson 16: cleaning a text corpus. Exact and near-duplicate removal, and cheap quality filters.

Everything works on plain strings and the standard library. Real pipelines use the same ideas
with faster hashing, more rules, and usually a trained classifier on top.
"""

from __future__ import annotations

import random
import re
import zlib
from collections import Counter

WORD_RE = re.compile(r"[A-Za-z']+")


def normalize(doc: str) -> str:
    """Lowercase and collapse whitespace, so trivial formatting differences do not hide a copy."""
    return " ".join(doc.lower().split())


def dedup_exact(docs: list[str]) -> list[int]:
    """Indices of the documents to keep: the first copy of each normalized text."""
    seen: set[int] = set()
    keep = []
    for i, doc in enumerate(docs):
        key = hash(normalize(doc))
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return keep


def sketch(doc: str, k: int = 5, size: int = 16) -> frozenset[int]:
    """The `size` smallest hashes of the document's word k-grams (a bottom-k MinHash sketch).

    Two documents that share most of their k-grams share most of their smallest hashes, so
    comparing two small sets estimates how much two long texts overlap.
    """
    words = normalize(doc).split()
    starts = range(max(1, len(words) - k + 1))
    grams = {zlib.crc32(" ".join(words[i : i + k]).encode()) for i in starts}
    return frozenset(sorted(grams)[:size])


def dedup_near(docs: list[str], threshold: float = 0.5) -> list[int]:
    """Indices to keep after dropping near-copies: same text with a few words or a footer changed.

    Documents are compared only when they share one of their three smallest k-gram hashes, which
    is how this avoids comparing every pair. `threshold` is the estimated share of k-grams in
    common. An edit that happens to change all three of those k-grams hides a copy, so a few
    near-copies always get through.
    """
    buckets: dict[int, list[frozenset[int]]] = {}
    keep = []
    for i, doc in enumerate(docs):
        s = sketch(doc)
        keys = sorted(s)[:3]
        candidates = [other for key in keys for other in buckets.get(key, [])]
        if any(len(s & other) / len(s | other) >= threshold for other in candidates):
            continue
        for key in keys:
            buckets.setdefault(key, []).append(s)
        keep.append(i)
    return keep


def quality_problem(doc: str) -> str | None:
    """The first reason to drop a document, or None to keep it. Three cheap rules."""
    if len(doc) < 120:
        return "too short"
    letters = sum(c.isalpha() or c.isspace() for c in doc)
    if letters / len(doc) < 0.8:
        return "not prose"
    words = WORD_RE.findall(doc.lower())
    if len(words) < 20 or len(set(words)) / len(words) < 0.2:
        return "repetitive"
    return None


def clean_corpus(docs: list[str]) -> tuple[list[str], Counter]:
    """Quality filters, then exact dedup, then near dedup. Returns the kept docs and why
    others went."""
    removed: Counter = Counter()
    kept = []
    for doc in docs:
        problem = quality_problem(doc)
        if problem:
            removed[problem] += 1
        else:
            kept.append(doc)
    exact = [kept[i] for i in dedup_exact(kept)]
    removed["exact duplicate"] = len(kept) - len(exact)
    near = [exact[i] for i in dedup_near(exact)]
    removed["near duplicate"] = len(exact) - len(near)
    return near, removed


def drop_overlap(train_docs: list[str], test_docs: list[str]) -> list[str]:
    """Training documents that do not also appear in the test set (Lesson 15's leak, prevented)."""
    test = {hash(normalize(d)) for d in test_docs}
    return [d for d in train_docs if hash(normalize(d)) not in test]


SPAM = [
    "Click here to win a free prize!",
    "Buy now and save big today!",
    "Subscribe for more stories!",
]
FOOTERS = ["Read more stories on our site.", "Posted by admin.", "Share this story with a friend."]


def make_dirty_corpus(
    clean: list[str],
    seed: int = 0,
    dup_frac: float = 0.4,
    junk_frac: float = 0.2,
    n_viral: int = 200,
) -> tuple[list[str], Counter]:
    """A corpus the same length as `clean`, built the way a careless scrape goes wrong.

    `dup_frac` of the documents are copies of the same `n_viral` stories, half of them exact and
    half with a footer added or a word changed. `junk_frac` are junk: repeated spam lines,
    tables of numbers, and stories cut off after a sentence. The rest are distinct clean stories.
    """
    rng = random.Random(seed)
    n = len(clean)
    n_dup, n_junk = int(n * dup_frac), int(n * junk_frac)
    n_unique = n - n_dup - n_junk
    made: Counter = Counter({"distinct stories": n_unique})
    docs = list(clean[:n_unique])
    viral = clean[:n_viral]
    for i in range(n_dup):
        doc = viral[i % len(viral)]
        if i % 2:
            words = doc.split()
            if rng.random() < 0.5 and len(words) > 8:
                words[rng.randrange(len(words))] = "the"
                doc = " ".join(words)
            else:
                doc = doc + " " + rng.choice(FOOTERS)
            made["near copies"] += 1
        else:
            made["exact copies"] += 1
        docs.append(doc)
    for i in range(n_junk):
        kind = i % 3
        if kind == 0:
            docs.append(" ".join([rng.choice(SPAM)] * rng.randint(20, 40)))
            made["spam"] += 1
        elif kind == 1:
            cells = (f"{rng.randrange(16**4):04x} {rng.randrange(10**5)}" for _ in range(60))
            docs.append(" ".join(cells))
            made["number tables"] += 1
        else:
            docs.append(clean[n_unique + i][: rng.randint(30, 100)])
            made["fragments"] += 1
    rng.shuffle(docs)
    return docs, made
