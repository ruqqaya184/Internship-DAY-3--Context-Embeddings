"""
word2vec_scratch.py
----------------------
A minimal skip-gram Word2Vec with negative sampling, implemented from
scratch in numpy. This exists because gensim could not be installed in
the sandbox this project was authored in (no internet access) -- this
script was written specifically so the Word2Vec section of the report
could contain REAL trained numbers instead of illustrative placeholders.

It is NOT a replacement for word2vec_gensim.py -- it's a from-scratch
teaching implementation of the same core idea gensim's sg=1 mode uses:

    Skip-gram objective: given a center word, predict its surrounding
    context words. Concretely, for each (center, context) pair drawn
    from a sliding window over the corpus, push the center word's
    embedding and the true context word's embedding closer together
    (dot product -> high), while pushing the center word's embedding
    and a few randomly-sampled "negative" (non-context) words' embeddings
    apart (dot product -> low). This is exactly the same self-supervised
    "predict from context" training signal that scales up into GPT-style
    next-token prediction.

Run: python word2vec_scratch.py
"""

import json
import random
import numpy as np

from bow_extractor import split_sentences, tokenize

random.seed(42)
np.random.seed(42)


def build_corpus(path: str, min_count: int = 1):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    sentences = [tokenize(s) for s in split_sentences(text)]
    sentences = [s for s in sentences if s]

    from collections import Counter
    counts = Counter(w for s in sentences for w in s)
    vocab = [w for w, c in counts.items() if c >= min_count]
    word2idx = {w: i for i, w in enumerate(vocab)}
    idx2word = {i: w for w, i in word2idx.items()}
    return sentences, vocab, word2idx, idx2word, counts


def make_training_pairs(sentences, word2idx, window=3):
    pairs = []
    for sent in sentences:
        idxs = [word2idx[w] for w in sent if w in word2idx]
        for i, center in enumerate(idxs):
            lo = max(0, i - window)
            hi = min(len(idxs), i + window + 1)
            for j in range(lo, hi):
                if j != i:
                    pairs.append((center, idxs[j]))
    return pairs


def build_negative_sampling_table(counts, word2idx, power=0.75, table_size=1_000_000):
    freqs = np.array([counts[w] for w in word2idx], dtype=np.float64) ** power
    freqs /= freqs.sum()
    table = np.random.choice(len(word2idx), size=table_size, p=freqs)
    return table


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def train(sentences, word2idx, counts, dim=50, window=3, neg_samples=5, epochs=50, lr=0.02):
    V = len(word2idx)
    W_in = (np.random.rand(V, dim) - 0.5) / dim   # center-word embeddings (the ones we keep)
    W_out = (np.random.rand(V, dim) - 0.5) / dim  # context-word embeddings

    pairs = make_training_pairs(sentences, word2idx, window=window)
    neg_table = build_negative_sampling_table(counts, word2idx)

    for epoch in range(epochs):
        random.shuffle(pairs)
        total_loss = 0.0
        for center, context in pairs:
            v_c = W_in[center]

            # positive sample: true context word should look "predictable"
            u_o = W_out[context]
            score = sigmoid(np.dot(v_c, u_o))
            grad_common = (score - 1.0)
            grad_v_c = grad_common * u_o
            W_out[context] -= lr * grad_common * v_c

            # negative samples: randomly sampled words should look "unpredictable"
            neg_idxs = neg_table[np.random.randint(0, len(neg_table), size=neg_samples)]
            for neg in neg_idxs:
                if neg == context:
                    continue
                u_neg = W_out[neg]
                neg_score = sigmoid(np.dot(v_c, u_neg))
                grad_v_c += neg_score * u_neg
                W_out[neg] -= lr * neg_score * v_c

            W_in[center] -= lr * grad_v_c

            eps = 1e-7
            total_loss += -np.log(score + eps)

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"  epoch {epoch:3d}  avg loss/pair: {total_loss/len(pairs):.4f}")

    return W_in


def most_similar(word, W_in, word2idx, idx2word, topn=5):
    if word not in word2idx:
        return []
    v = W_in[word2idx[word]]
    v_norm = v / (np.linalg.norm(v) + 1e-9)
    sims = []
    for other, idx in word2idx.items():
        if other == word:
            continue
        u = W_in[idx]
        u_norm = u / (np.linalg.norm(u) + 1e-9)
        sims.append((other, float(np.dot(v_norm, u_norm))))
    sims.sort(key=lambda x: -x[1])
    return sims[:topn]


def cosine(a, b):
    return float(np.dot(a, b) / ((np.linalg.norm(a) + 1e-9) * (np.linalg.norm(b) + 1e-9)))


def analogy(a_pos, b_neg, c_pos, W_in, word2idx, idx2word, topn=5):
    """a_pos - b_neg + c_pos ≈ ?   e.g. king - man + woman ≈ queen"""
    for w in (a_pos, b_neg, c_pos):
        if w not in word2idx:
            return f"'{w}' not in vocabulary (corpus too small/domain-specific for this analogy)"
    vec = W_in[word2idx[a_pos]] - W_in[word2idx[b_neg]] + W_in[word2idx[c_pos]]
    vec_norm = vec / (np.linalg.norm(vec) + 1e-9)
    sims = []
    exclude = {a_pos, b_neg, c_pos}
    for w, idx in word2idx.items():
        if w in exclude:
            continue
        u = W_in[idx]
        u_norm = u / (np.linalg.norm(u) + 1e-9)
        sims.append((w, float(np.dot(vec_norm, u_norm))))
    sims.sort(key=lambda x: -x[1])
    return sims[:topn]


PAIRS = [
    ("car", "automobile"),
    ("buy", "purchase"),
    ("big", "large"),
    ("happy", "glad"),
    ("start", "begin"),
]


if __name__ == "__main__":
    sentences, vocab, word2idx, idx2word, counts = build_corpus("outputs/01_cleaned_corpus.txt")
    print(f"Corpus: {len(sentences)} sentences, vocabulary size {len(vocab)}")

    print("\nTraining skip-gram (from scratch, numpy)...")
    W_in = train(sentences, word2idx, counts, dim=50, window=3, neg_samples=5, epochs=60, lr=0.02)

    print("\n--- Nearest neighbors: 'bank' ---")
    print(most_similar("bank", W_in, word2idx, idx2word))

    print("\n--- Nearest neighbors: 'model' ---")
    print(most_similar("model", W_in, word2idx, idx2word))

    print("\n--- Synonym pair similarities (from-scratch skip-gram) ---")
    sim_results = []
    for a, b in PAIRS:
        if a in word2idx and b in word2idx:
            sim = cosine(W_in[word2idx[a]], W_in[word2idx[b]])
        else:
            sim = None
        print(f"  {a} / {b}: {sim}")
        sim_results.append({"pair": [a, b], "word2vec_scratch_similarity": sim})

    print("\n--- Analogy test (corpus-appropriate, not king/queen) ---")
    # "model" is to "accuracy" as "protein" is to ? (both science-domain associations)
    analogy_result = analogy("accuracy", "model", "protein", W_in, word2idx, idx2word, topn=5)
    print("accuracy - model + protein ≈", analogy_result)

    print("\n--- Polysemy check: 'bank' (financial sense vs river sense) ---")
    vec = W_in[word2idx["bank"]] if "bank" in word2idx else None
    print("Single stored vector (first 8 dims):", vec[:8].tolist() if vec is not None else "not in vocab")
    print("-> This is the SAME vector regardless of which sentence 'bank' came "
          "from (financial-institution sentences vs river-bank sentences) -- "
          "skip-gram Word2Vec learns exactly one embedding per word TYPE, not "
          "per occurrence, so it cannot distinguish senses by context at lookup time.")

    import os
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/11_word2vec_scratch_results.json", "w") as f:
        json.dump({
            "vocab_size": len(vocab),
            "nearest_neighbors_bank": most_similar("bank", W_in, word2idx, idx2word),
            "nearest_neighbors_model": most_similar("model", W_in, word2idx, idx2word),
            "synonym_similarities": sim_results,
            "analogy_accuracy_model_protein": analogy_result,
            "bank_vector_preview": vec[:8].tolist() if vec is not None else None,
        }, f, indent=2)
    np.save("outputs/word2vec_scratch_embeddings.npy", W_in)
    with open("outputs/word2vec_scratch_vocab.json", "w") as f:
        json.dump(word2idx, f, indent=2)
