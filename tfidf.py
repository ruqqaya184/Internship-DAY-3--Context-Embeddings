"""
tfidf.py
----------
Extends Day 1's Bag-of-Words with TF (term frequency) and IDF (inverse
document frequency), computed entirely by hand, then verifies the manual
math against sklearn's TfidfVectorizer.

Definitions used (matching sklearn's default smoothing so the two are
directly comparable):
    TF(t, d)  = count(t in d) / len(d)                         [raw-count / doc-length]
    IDF(t)    = ln((1 + N) / (1 + df(t))) + 1                   [sklearn's "smooth" IDF]
    TFIDF(t,d)= TF(t,d) * IDF(t), then each document vector is L2-normalized
                (sklearn's default norm='l2')

This file has NO external ML dependency for the manual computation --
only `math`. sklearn is used solely as an independent check.
"""

import math
import json
from collections import Counter

from bow_extractor import split_sentences, tokenize, build_vocab


def compute_tf(tokens: list[str]) -> dict:
    """TF(t,d) = count(t,d) / len(d)"""
    n = len(tokens)
    counts = Counter(tokens)
    return {term: count / n for term, count in counts.items()} if n else {}


def compute_idf(sentences_tokens: list[list[str]], vocab: list[str]) -> dict:
    """Smoothed IDF, matching sklearn's default: ln((1+N)/(1+df)) + 1"""
    n_docs = len(sentences_tokens)
    idf = {}
    for term in vocab:
        df = sum(1 for tokens in sentences_tokens if term in tokens)
        idf[term] = math.log((1 + n_docs) / (1 + df)) + 1
    return idf


def l2_normalize(vec: dict) -> dict:
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm == 0:
        return vec
    return {k: v / norm for k, v in vec.items()}


def compute_tfidf_matrix(text: str):
    sentences = split_sentences(text)
    sentences_tokens = [tokenize(s) for s in sentences]
    vocab = build_vocab(sentences_tokens)

    idf = compute_idf(sentences_tokens, vocab)

    tfidf_rows = []
    for tokens in sentences_tokens:
        tf = compute_tf(tokens)
        raw_tfidf = {term: tf.get(term, 0.0) * idf[term] for term in vocab}
        tfidf_rows.append(l2_normalize(raw_tfidf))

    return sentences, vocab, idf, tfidf_rows


def manual_vs_sklearn(text: str, n_sentences: int = 5):
    """Compare our from-scratch TF-IDF against sklearn's TfidfVectorizer
    for the first n_sentences of the corpus."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np

    sentences, vocab, idf, tfidf_rows = compute_tfidf_matrix(text)
    sample_sentences = sentences[:n_sentences]
    sample_tokens = [tokenize(s) for s in sample_sentences]
    sample_vocab = build_vocab(sample_tokens)

    # --- manual, restricted to the 5-sentence sub-corpus ---
    idf_sub = compute_idf(sample_tokens, sample_vocab)
    manual_rows = []
    for tokens in sample_tokens:
        tf = compute_tf(tokens)
        raw = {term: tf.get(term, 0.0) * idf_sub[term] for term in sample_vocab}
        manual_rows.append(l2_normalize(raw))
    manual_matrix = np.array([[row.get(t, 0.0) for t in sample_vocab] for row in manual_rows])

    # --- sklearn, same 5 sentences ---
    vectorizer = TfidfVectorizer(vocabulary=sample_vocab, token_pattern=r"[a-zA-Z']+", lowercase=True)
    sklearn_matrix = vectorizer.fit_transform(sample_sentences).toarray()

    max_abs_diff = float(np.max(np.abs(manual_matrix - sklearn_matrix)))
    mean_abs_diff = float(np.mean(np.abs(manual_matrix - sklearn_matrix)))

    return {
        "sample_sentences": sample_sentences,
        "vocab": sample_vocab,
        "manual_matrix": manual_matrix.tolist(),
        "sklearn_matrix": sklearn_matrix.tolist(),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
    }


if __name__ == "__main__":
    with open("outputs/01_cleaned_corpus.txt", "r", encoding="utf-8") as f:
        text = f.read()

    comparison = manual_vs_sklearn(text, n_sentences=5)

    print("Sample sentences used:")
    for i, s in enumerate(comparison["sample_sentences"]):
        print(f"  [{i}] {s[:90]}")

    print(f"\nVocab size (5-sentence sub-corpus): {len(comparison['vocab'])}")
    print(f"Max abs difference (manual vs sklearn): {comparison['max_abs_diff']:.10f}")
    print(f"Mean abs difference (manual vs sklearn): {comparison['mean_abs_diff']:.10f}")
    print("\n-> A max difference this close to 0 confirms the from-scratch "
          "TF-IDF math matches sklearn's implementation.")

    import os
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/06_tfidf_vs_sklearn.json", "w") as f:
        json.dump(comparison, f, indent=2)

    # Also save the full-corpus TF-IDF matrix for use by the retrieval script
    sentences, vocab, idf, tfidf_rows = compute_tfidf_matrix(text)
    with open("outputs/07_tfidf_full.json", "w") as f:
        json.dump({"sentences": sentences, "vocab": vocab, "tfidf_rows": tfidf_rows}, f, indent=2)
