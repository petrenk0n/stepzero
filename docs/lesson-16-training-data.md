# Lesson 16: Training data

**Files:** `lab/data.py` (`dedup_exact`, `dedup_near`, `quality_problem`, `clean_corpus`, `drop_overlap`, `make_dirty_corpus`), `scripts/data_study.py`

Every lesson so far took its training text as given. TinyStories and FineWeb-Edu arrive already cleaned, and that cleaning is a large part of why the models in this repo learn anything in a few hundred steps. This lesson takes a clean corpus, damages it the way a careless web scrape does, trains on it, and then repairs it.

Three things go wrong with scraped text:

1. **Duplicates.** The same page is mirrored, reposted, quoted, and templated. A model trained on a thousand copies of one page memorizes that page.
2. **Junk.** Spam, navigation menus, tables of numbers, and pages cut off mid-sentence. The model spends training steps learning to predict text nobody wants it to produce.
3. **Leaks.** Text from the test set is in the training set. Lesson 15 showed what that does to a score.

```mermaid
flowchart LR
    R["Raw scrape<br/>35,793 documents"] --> Q["Quality rules<br/>too short, not prose, repetitive"]
    Q --> X["Exact dedup<br/>hash of normalized text"]
    X --> N["Near dedup<br/>shared word 5-grams"]
    N --> T["Drop test-set overlap"]
    T --> C["Training corpus<br/>14,317 documents"]
```

## 1. Exact duplicates

Two documents are exact duplicates if they are the same after trivial formatting is removed. `normalize()` lowercases the text and collapses whitespace. `dedup_exact()` keeps the first document with each normalized hash:

```python
def dedup_exact(docs: list[str]) -> list[int]:
    seen: set[int] = set()
    keep = []
    for i, doc in enumerate(docs):
        key = hash(normalize(doc))
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return keep
```

This is one pass over the corpus with one hash per document, so it scales to any size. It misses everything that differs by even one word.

## 2. Near duplicates

Most real duplicates are not exact. The same story appears with a different footer, a fixed typo, or a date changed. To catch these you compare what the documents are made of.

Split a document into overlapping runs of `k` words, called **k-grams** or shingles. Two documents that are mostly the same text share most of their k-grams. The share of k-grams in common, out of all k-grams in either document, is their **Jaccard similarity**.

Comparing full k-gram sets for every pair of documents is far too slow: 35,793 documents make 640 million pairs. Two tricks fix that:

- **A small sketch per document.** Hash every k-gram and keep only the 16 smallest hash values. Two documents that share most of their k-grams also share most of their smallest hashes, so comparing two 16-number sketches estimates the similarity of two long texts. This is **MinHash**.
- **Only compare likely matches.** `dedup_near()` files each kept document under its three smallest hashes, and compares a new document only with documents filed under one of its own three.

```python
s = sketch(doc)
keys = sorted(s)[:3]
candidates = [other for key in keys for other in buckets.get(key, [])]
if any(len(s & other) / len(s | other) >= threshold for other in candidates):
    continue   # a near-copy of something already kept
```

The second trick can miss. If an edit happens to change all three of a document's smallest k-grams, the copy is never compared with its original. Production systems file each document under many more keys to make that rare. They never make it impossible.

## 3. Quality filters

`quality_problem()` applies three rules and returns the first one a document fails:

```python
if len(doc) < 120:
    return "too short"
letters = sum(c.isalpha() or c.isspace() for c in doc)
if letters / len(doc) < 0.8:
    return "not prose"
words = WORD_RE.findall(doc.lower())
if len(words) < 20 or len(set(words)) / len(words) < 0.2:
    return "repetitive"
```

Rules like these are the first stage of real pipelines. The Gopher paper filters on word counts, repeated lines, and the share of alphabetic words, and FineWeb reuses those filters and adds its own. Larger pipelines then add a trained classifier that scores how useful a page is, which is how FineWeb-Edu was selected from FineWeb.

Every threshold has two ways to be wrong. Set it loose and junk gets through. Set it tight and real text is thrown away, and the text thrown away is not random: a "distinct words" rule set too high removes simple writing first. Try it:

```widget
data-clean
```

## 4. Keeping the test set out

`drop_overlap(train_docs, test_docs)` removes any training document that also appears in the test set. It is `dedup_exact` across two collections, and it is the cheapest fix for the leak in Lesson 15. It has the same blind spot as exact dedup: a test question quoted inside a longer page, or reworded, passes straight through. Benchmark authors work around that by keeping test sets private or by writing new questions after a model's training cutoff.

## 5. Run the study

`scripts/data_study.py` trains the same 15.8M-parameter model three times for 600 steps. All three are scored on the same clean held-out stories.

- **`clean`:** 35,793 TinyStories stories as they come.
- **`dirty`:** `make_dirty_corpus()` builds a corpus of the same number of documents in which only 40% are distinct stories. Another 40% are copies of the same 200 stories, half exact and half with a footer added or a word changed. The last 20% is junk: spam lines, tables of numbers, and stories cut off after a sentence.
- **`cleaned`:** the dirty corpus after `clean_corpus()`.

```run
kind: data_study
name: m6-data-clean
corpus: clean
```

```run
kind: data_study
name: m6-data-dirty
corpus: dirty
```

```run
kind: data_study
name: m6-data-cleaned
corpus: cleaned
```

Select all three runs and check:
- **Metrics → Training loss:** the dirty run has the lowest training loss of the three.
- **Metrics → Validation loss:** the dirty run has the highest.
- **Logs:** the `cleaned` run prints how many documents each rule removed.
- **Rollouts:** read what the dirty model writes after "Once upon a time".

Our results on an RTX 5090:

| Corpus | Documents | Tokens | Training loss | Validation loss (clean stories) |
| --- | --- | --- | --- | --- |
| `clean` | 35,793 | 8.0M | 2.42 | 2.62 |
| `dirty` | 35,793 | 7.3M | 1.75 | 2.96 |
| `cleaned` | 14,317 | 3.2M | 2.37 | 2.64 |

What the table shows:

- **Training loss on dirty data is misleading.** The dirty run's training loss is the best in the table, because copies of 200 stories and a handful of spam lines are easy to memorize. Measured on clean text it is the worst model by a third of a nat. A training curve tells you how well the model fits the data it was given, whatever that data is.
- **Cleaning recovered almost everything.** The filters removed 21,476 of 35,793 documents and kept 14,317. The dirty corpus held 14,318 distinct stories, so the cleaned corpus is within one document of the right size, and its validation loss is within 0.02 of the clean run.
- **The cleaned corpus is 40% the size of the clean one and scores about the same.** In 600 steps the model reads 9.8M tokens, so it sees the cleaned corpus about three times over and the clean one a little more than once. At this training length, repeating good text cost almost nothing. Train longer and the smaller corpus would start to overfit while the larger one kept improving. Cleaning removes damage; it does not replace the data that was never collected.
- **Exact dedup did most of the work here** (11,013 removals against 3,304 for near dedup), because many of our near-copies carry the same footer and so are exact copies of each other. On a real scrape the split depends on where the duplicates came from.

## 6. Check yourself

1. **A curve that looks too good:** You add a newly scraped dataset to your training mix. Training loss drops faster than before and validation loss on your old held-out set gets worse. Name two things in the new data that would cause this and how to check for each.

   <details>
   <summary>Show answer</summary>

   Duplicates and junk. Heavy duplication lets the model lower training loss by memorizing repeated text, and junk shifts training toward text unlike the validation set. Check for duplicates by running exact and near dedup and looking at how much they remove. Check for junk by reading a random sample of documents and by running quality rules and reading what they flag. This is the `dirty` run in Section 5.

   </details>

2. **Why not compare every pair?** A corpus has 10 million documents. Why can't near-duplicate detection compute the Jaccard similarity of every pair, and what do the two tricks in `dedup_near()` each save?

   <details>
   <summary>Show answer</summary>

   Ten million documents make about `5 × 10^13` pairs. The sketch shrinks each comparison from two sets of hundreds of k-grams to two sets of 16 numbers. The buckets shrink the number of comparisons: a document is only compared with documents that share one of its three smallest hashes, which is a handful instead of 10 million. The price is that some near-copies are never compared at all.

   </details>

3. **A filter with a bias:** You raise the "distinct words" threshold to remove more spam. Validation loss on children's stories gets worse while loss on news text does not change. What happened?

   <details>
   <summary>Show answer</summary>

   The rule now removes real documents, and it removes simple, repetitive writing first. Children's stories reuse the same small words far more than news does, so they fall below the threshold while news stays above it. The filter changed which kinds of text the model sees, not only how clean the text is. Read what a filter removes before trusting it.

   </details>

## Further reading

- Penedo et al., [The FineWeb Datasets](https://arxiv.org/abs/2406.17557). How the corpus the pretraining lessons use was filtered and deduplicated, with ablations for each step.
- Lee et al., [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499). Near-duplicates in common datasets, including between train and test splits.
- Rae et al., [Scaling Language Models: Methods, Analysis & Insights from Training Gopher](https://arxiv.org/abs/2112.11446). The appendix lists the quality and repetition filters many later pipelines reuse.
- Leskovec, Rajaraman, and Ullman, [Mining of Massive Datasets](http://www.mmds.org/), Chapter 3. Shingling, MinHash, and locality-sensitive hashing explained from the start.
