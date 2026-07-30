"""
ngram_vectors.py
-------------------
Represents each word as a co-occurrence vector built from n-gram window
statistics (how often each other vocabulary word appears within a small
window around it), then computes cosine similarity between the same
synonym/polysemy word pairs used in Day 2 -- giving the n-gram column of
the Day 1-3 comparison table.

This is intentionally the "classic count-based distributional" method --
conceptually a bridge between raw TF-IDF (no context at all) and Word2Vec
(learned, dense, predictive) -- so the comparison table has 4 genuinely
different points on the counting-to-predicting-to-contextual spectrum.
"""

import json
import math
from collections import defaultdict, Counter

from bow_extractor import split_sentences, tokenize

WINDOW = 3


def build_cooccurrence(sentences_tokens: list[list[str]], window: int = WINDOW):
    vocab = sorted({w for sent in sentences_tokens for w in sent})
    vocab_index = {w: i for i, w in enumerate(vocab)}
    co = defaultdict(Counter)
    for sent in sentences_tokens:
        for i, word in enumerate(sent):
            lo, hi = max(0, i - window), min(len(sent), i + window + 1)
            for j in range(lo, hi):
                if j != i:
                    co[word][sent[j]] += 1
    return co, vocab, vocab_index


def to_vector(word: str, co, vocab):
    counts = co.get(word, Counter())
    return [counts.get(v, 0) for v in vocab]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


PAIRS = [
    ("car", "automobile"),
    ("buy", "purchase"),
    ("big", "large"),
    ("happy", "glad"),
    ("start", "begin"),
]


if __name__ == "__main__":
    with open("outputs/01_cleaned_corpus.txt", "r", encoding="utf-8") as f:
        text = f.read()
    sentences_tokens = [tokenize(s) for s in split_sentences(text) if tokenize(s)]

    co, vocab, vocab_index = build_cooccurrence(sentences_tokens)
    print(f"Vocabulary size: {len(vocab)}   Window: ±{WINDOW}")

    results = []
    print(f"\n{'Pair':<25}{'N-gram co-occurrence cosine sim':<20}")
    print("-" * 55)
    for a, b in PAIRS:
        if a in vocab_index and b in vocab_index:
            va, vb = to_vector(a, co, vocab), to_vector(b, co, vocab)
            sim = cosine(va, vb)
        else:
            sim = None
        results.append({"pair": [a, b], "ngram_cooccurrence_similarity": sim})
        print(f"{a} / {b:<20}{sim if sim is not None else 'N/A':<20}")

    valid = [r["ngram_cooccurrence_similarity"] for r in results if r["ngram_cooccurrence_similarity"] is not None]
    avg = sum(valid) / len(valid) if valid else None
    print(f"\nAverage: {avg:.4f}" if avg is not None else "\nNo valid pairs")

    import os
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/16_ngram_vectors_synonyms.json", "w") as f:
        json.dump({"results": results, "average": avg}, f, indent=2)
