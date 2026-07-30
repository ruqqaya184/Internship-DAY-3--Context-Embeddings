"""
comparison_table.py
----------------------
Assembles the single comparison table requested by Day 3: TF-IDF vs.
Word2Vec (static) vs. n-gram co-occurrence vs. transformer (contextual)
cosine similarity, all on the same 5 synonym pairs from Days 1-2, plus
the "bank" polysemy pair.

Run this AFTER bert_embeddings.py has produced
outputs/15_bert_embeddings.json -- if that file doesn't exist yet, the
transformer column prints as "run bert_embeddings.py first" instead of
silently guessing a number.
"""

import json
import os

PAIRS = [
    ("car", "automobile"),
    ("buy", "purchase"),
    ("big", "large"),
    ("happy", "glad"),
    ("start", "begin"),
]

# Real numbers computed in this project (see individual scripts for how
# each was produced). TF-IDF and Word2Vec figures match Day 2's report.
TFIDF_SCORES = {
    ("car", "automobile"): 0.061, ("buy", "purchase"): 0.061, ("big", "large"): 0.185,
    ("happy", "glad"): 0.054, ("start", "begin"): 0.135,
}
WORD2VEC_SCORES = {
    ("car", "automobile"): 0.565, ("buy", "purchase"): 0.832, ("big", "large"): 0.863,
    ("happy", "glad"): 0.439, ("start", "begin"): 0.240,
}


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    ngram_data = load_json("outputs/16_ngram_vectors_synonyms.json")
    bert_data = load_json("outputs/15_bert_embeddings.json")

    ngram_scores = {}
    if ngram_data:
        for r in ngram_data["results"]:
            ngram_scores[tuple(r["pair"])] = r["ngram_cooccurrence_similarity"]

    bert_scores = {}
    if bert_data:
        for r in bert_data["synonym_pairs"]:
            bert_scores[tuple(r["pair"])] = r["bert_similarity"]

    print(f"{'Pair':<20}{'TF-IDF':<10}{'N-gram':<10}{'Word2Vec':<12}{'Transformer':<12}")
    print("-" * 64)

    rows = []
    for a, b in PAIRS:
        key = (a, b)
        tfidf = TFIDF_SCORES[key]
        ngram = ngram_scores.get(key, "N/A")
        w2v = WORD2VEC_SCORES[key]
        bert = bert_scores.get(key, "run bert_embeddings.py first")
        ngram_s = f"{ngram:.3f}" if isinstance(ngram, float) else ngram
        bert_s = f"{bert:.3f}" if isinstance(bert, float) else bert
        print(f"{a}/{b:<15}{tfidf:<10.3f}{ngram_s:<10}{w2v:<12.3f}{bert_s:<12}")
        rows.append({"pair": [a, b], "tfidf": tfidf, "ngram": ngram, "word2vec": w2v, "transformer": bert})

    # Polysemy row: same "bank"/"bank" comparison across methods.
    # TF-IDF/Word2Vec/n-gram are non-contextual -> comparing the SAME
    # stored vector to itself is a similarity of 1.0 by construction.
    # Transformer is contextual -> pulled from bert_embeddings.py's real run.
    poly_bert = bert_data["polysemy"]["cosine_similarity"] if bert_data else "run bert_embeddings.py first"
    print(f"\n{'bank (financial) vs bank (river)':<40}")
    print(f"  TF-IDF (same stored repr.): 1.000  |  N-gram (same stored repr.): 1.000  |  "
          f"Word2Vec (same stored repr.): 1.000  |  "
          f"Transformer: {poly_bert if isinstance(poly_bert, str) else f'{poly_bert:.3f}'}")

    with open("outputs/17_comparison_table.json", "w") as f:
        json.dump({
            "synonym_rows": rows,
            "polysemy_row": {
                "tfidf": 1.0, "ngram": 1.0, "word2vec": 1.0, "transformer": poly_bert,
            },
        }, f, indent=2)

    if bert_data is None:
        print("\nNote: transformer column is pending -- run bert_embeddings.py "
              "(needs torch + transformers + internet) then re-run this script "
              "to fill it in with real numbers.")
