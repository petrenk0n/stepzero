"""Byte-pair encoding from scratch (Lesson 02): learn merges, encode, decode."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

# Split text into words that keep their leading space, the way GPT-2 does. Merges never
# cross a word boundary, and every character lands in exactly one piece.
WORD_RE = re.compile(r" ?\S+|\s")


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`."""
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(text: str, vocab_size: int) -> list[tuple[int, int]]:
    """Learn up to `vocab_size - 256` merges. Merge number i creates token id 256 + i.

    Works on a table of distinct words and their counts, and after each merge only
    revisits the words that contained the merged pair. The result is the same as
    recounting every pair in the whole text each round, and far faster.
    """
    assert vocab_size >= 256, "the 256 byte values are always in the vocabulary"
    counts = Counter(WORD_RE.findall(text))
    words = [list(w.encode("utf-8")) for w in counts]
    freqs = list(counts.values())

    pair_counts: Counter[tuple[int, int]] = Counter()
    where: dict[tuple[int, int], set[int]] = defaultdict(set)
    for i, word in enumerate(words):
        for pair in zip(word, word[1:]):
            pair_counts[pair] += freqs[i]
            where[pair].add(i)

    merges: list[tuple[int, int]] = []
    for new_id in range(256, vocab_size):
        best = max(pair_counts, key=pair_counts.__getitem__, default=None)
        if best is None or pair_counts[best] < 2:
            break  # nothing left that occurs twice
        merges.append(best)
        for i in where.pop(best):
            for pair in zip(words[i], words[i][1:]):
                pair_counts[pair] -= freqs[i]
            words[i] = merge_pair(words[i], best, new_id)
            for pair in zip(words[i], words[i][1:]):
                pair_counts[pair] += freqs[i]
                where[pair].add(i)
        del pair_counts[best]
    return merges


class BPETokenizer:
    """Byte-level BPE. With no merges it is a plain byte tokenizer with 256 tokens."""

    def __init__(self, merges: list[tuple[int, int]]) -> None:
        self.merges = merges
        self.rank = {pair: i for i, pair in enumerate(merges)}
        self.vocab = [bytes([b]) for b in range(256)]
        for a, b in merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _encode_word(self, word: str) -> list[int]:
        ids = list(word.encode("utf-8"))
        while len(ids) >= 2:
            # Apply merges in the order they were learned: lowest rank first.
            pair = min(zip(ids, ids[1:]), key=lambda p: self.rank.get(p, len(self.rank)))
            if pair not in self.rank:
                break
            ids = merge_pair(ids, pair, 256 + self.rank[pair])
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for word in WORD_RE.findall(text):
            ids = self._cache.get(word)
            if ids is None:
                ids = self._cache[word] = self._encode_word(word)
            out.extend(ids)
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def token_text(self, token_id: int) -> str:
        return self.vocab[token_id].decode("utf-8", errors="replace")
