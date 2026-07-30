"""
tfidf_retrieval.py
---------------------
A small retrieval system: given a natural-language query, rank every
sentence ("document") in the corpus by TF-IDF cosine similarity.

Approach: re-fit TF-IDF treating the query as an extra "document" so it
shares the same vocabulary/IDF weighting as the corpus, then rank by
cosine similarity between the query vector and every corpus vector.
"""

import json
import math

from bow_extractor import split_sentences, tokenize, build_vocab
from tfidf import compute_tf, compute_idf, l2_normalize


def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
    keys = set(vec_a) | set(vec_b)
    dot = sum(vec_a.get(k, 0.0) * vec_b.get(k, 0.0) for k in keys)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def rank_documents(corpus_text: str, query: str, top_k: int = 5):
    sentences = split_sentences(corpus_text)
    sentences_tokens = [tokenize(s) for s in sentences]
    query_tokens = tokenize(query)

    # Fit vocab/IDF over corpus + query together so the query's words are covered
    all_docs_tokens = sentences_tokens + [query_tokens]
    vocab = build_vocab(all_docs_tokens)
    idf = compute_idf(all_docs_tokens, vocab)

    def to_tfidf_vec(tokens):
        tf = compute_tf(tokens)
        raw = {term: tf.get(term, 0.0) * idf[term] for term in vocab if term in tf}
        return l2_normalize(raw)

    doc_vectors = [to_tfidf_vec(tokens) for tokens in sentences_tokens]
    query_vector = to_tfidf_vec(query_tokens)

    scored = [
        {"sentence": sent, "score": cosine_similarity(query_vector, doc_vec)}
        for sent, doc_vec in zip(sentences, doc_vectors)
    ]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


if __name__ == "__main__":
    with open("outputs/01_cleaned_corpus.txt", "r", encoding="utf-8") as f:
        text = f.read()

    queries = [
        "interest rate hike inflation",
        "neural network model accuracy",
        "buying a new car",
    ]

    results = {}
    for q in queries:
        print(f"\nQUERY: {q!r}")
        ranked = rank_documents(text, q, top_k=3)
        for i, r in enumerate(ranked, 1):
            print(f"  {i}. (score={r['score']:.4f}) {r['sentence'][:90]}")
        results[q] = ranked

    import os
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/08_retrieval_results.json", "w") as f:
        json.dump(results, f, indent=2)
