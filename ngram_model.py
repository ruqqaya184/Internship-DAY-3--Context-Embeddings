"""
ngram_model.py
-----------------
A simple n-gram language model (bigram and trigram, with Laplace/add-1
smoothing) trained on the Day 1/2 corpus:

    - Computes next-word probability distributions given the last
      (n-1) words of context.
    - Generates sample text by repeatedly sampling from those
      distributions.
    - Demonstrates, concretely, why a fixed window can't capture
      long-range context: a bigram model only ever looks 1 word back,
      a trigram model only 2 words back -- anything further away in
      the sentence is structurally invisible to the model, no matter
      how relevant it might be.
"""

import json
import random
from collections import defaultdict, Counter

from bow_extractor import split_sentences, tokenize

random.seed(42)


def build_ngram_counts(sentences_tokens: list[list[str]], n: int):
    """Counts of (context -> next word) for context length n-1."""
    context_counts = defaultdict(Counter)
    vocab = set()
    for tokens in sentences_tokens:
        padded = ["<s>"] * (n - 1) + tokens + ["</s>"]
        vocab.update(padded)
        for i in range(len(padded) - (n - 1)):
            context = tuple(padded[i : i + n - 1])
            next_word = padded[i + n - 1]
            context_counts[context][next_word] += 1
    return context_counts, vocab


def next_word_distribution(context_counts, vocab, context: tuple, laplace_k: float = 1.0) -> dict:
    """P(next_word | context) with Laplace (add-k) smoothing over the full vocabulary."""
    V = len(vocab)
    counts = context_counts.get(context, Counter())
    total = sum(counts.values())
    return {
        w: (counts.get(w, 0) + laplace_k) / (total + laplace_k * V)
        for w in vocab
    }


def generate_text(context_counts, vocab, n: int, max_tokens: int = 25, laplace_k: float = 1.0, seed_context=None):
    context = seed_context or tuple(["<s>"] * (n - 1))
    output = []
    for _ in range(max_tokens):
        dist = next_word_distribution(context_counts, vocab, context, laplace_k)
        words, probs = zip(*dist.items())
        next_word = random.choices(words, weights=probs, k=1)[0]
        if next_word == "</s>":
            break
        output.append(next_word)
        context = tuple((list(context) + [next_word])[-(n - 1):]) if n > 1 else tuple()
    return " ".join(output)


def top_k_next_words(context_counts, vocab, context: tuple, k: int = 5, laplace_k: float = 1.0):
    dist = next_word_distribution(context_counts, vocab, context, laplace_k)
    return sorted(dist.items(), key=lambda x: -x[1])[:k]


if __name__ == "__main__":
    with open("outputs/01_cleaned_corpus.txt", "r", encoding="utf-8") as f:
        text = f.read()
    sentences = split_sentences(text)
    sentences_tokens = [tokenize(s) for s in sentences if tokenize(s)]

    results = {}

    for n, label in [(2, "bigram"), (3, "trigram")]:
        print(f"\n{'='*60}\n{label.upper()} MODEL (n={n})\n{'='*60}")
        context_counts, vocab = build_ngram_counts(sentences_tokens, n)
        print(f"Vocabulary size: {len(vocab)}   Unique contexts seen: {len(context_counts)}")

        # Example: next-word distribution after "central bank" (trigram) or "bank" (bigram)
        example_context = ("central", "bank") if n == 3 else ("bank",)
        top5 = top_k_next_words(context_counts, vocab, example_context, k=5)
        print(f"\nTop 5 next-word predictions after {example_context}:")
        for w, p in top5:
            print(f"  {w!r}: {p:.4f}")

        print(f"\nGenerated sample text ({label}):")
        generated = generate_text(context_counts, vocab, n, max_tokens=20)
        print(f"  \"{generated}\"")

        results[label] = {
            "vocab_size": len(vocab),
            "unique_contexts": len(context_counts),
            "example_context": example_context,
            "top5_next_words": top5,
            "generated_sample": generated,
        }

    print(f"\n{'='*60}\nWhy a fixed window can't capture long-range context\n{'='*60}")
    print(
        "A trigram model conditions only on the last 2 words. Consider a sentence like:\n"
        '  "The central bank, after months of internal debate about inflation targets\n'
        '   and mounting pressure from analysts, finally raised rates."\n'
        "By the time the model reaches \"raised\", its only visible context is\n"
        '("pressure", "from") or whatever 2 words immediately preceded it -- the word\n'
        '"bank" (the actual subject performing the action) is far outside the window\n'
        "and has zero influence on the next-word prediction, even though it's the\n"
        "single most relevant word for predicting what comes next. This is the fixed-\n"
        "window ceiling: relevance and distance are conflated -- anything outside n-1\n"
        "words back is structurally invisible, no matter how important it is."
    )

    import os
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/13_ngram_results.json", "w") as f:
        json.dump(results, f, indent=2)
