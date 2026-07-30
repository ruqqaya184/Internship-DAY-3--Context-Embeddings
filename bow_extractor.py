"""
bow_extractor.py
------------------
Bag-of-Words feature extractor built from scratch (no sklearn/gensim).

Given a text, it:
    1. Splits it into sentences (simple regex on . ! ?)
    2. Tokenizes each sentence into lowercase word tokens
    3. Builds a global vocabulary across all sentences
    4. Produces a sentence-level token frequency dict, and (optionally)
       a dense vector per sentence aligned to the global vocabulary
"""

import re
import json
from collections import Counter


def split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def tokenize(sentence: str) -> list[str]:
    return re.findall(r"[a-zA-Z']+", sentence.lower())


def build_vocab(sentences_tokens: list[list[str]]) -> list[str]:
    vocab = set()
    for tokens in sentences_tokens:
        vocab.update(tokens)
    return sorted(vocab)


def sentence_bow(text: str) -> dict:
    sentences = split_sentences(text)
    sentences_tokens = [tokenize(s) for s in sentences]
    vocab = build_vocab(sentences_tokens)
    vocab_index = {word: i for i, word in enumerate(vocab)}

    per_sentence = []
    for sent, tokens in zip(sentences, sentences_tokens):
        freq = dict(Counter(tokens))
        vector = [0] * len(vocab)
        for word, count in freq.items():
            vector[vocab_index[word]] = count
        per_sentence.append({
            "sentence": sent,
            "token_frequencies": freq,
            "vector": vector,
        })

    return {
        "vocab": vocab,
        "vocab_size": len(vocab),
        "num_sentences": len(sentences),
        "sentences": per_sentence,
    }


if __name__ == "__main__":
    with open("outputs/01_cleaned_corpus.txt", "r", encoding="utf-8") as f:
        text = f.read()

    result = sentence_bow(text)

    print(f"Vocabulary size: {result['vocab_size']}")
    print(f"Sentences: {result['num_sentences']}\n")

    for s in result["sentences"][:3]:
        print(f"SENTENCE: {s['sentence'][:80]}...")
        print(f"  freq: {s['token_frequencies']}\n")

    import os
    os.makedirs("outputs", exist_ok=True)
    # vectors can be large; only dump vocab + frequencies to keep file readable
    slim = {
        "vocab_size": result["vocab_size"],
        "num_sentences": result["num_sentences"],
        "sentences": [
            {"sentence": s["sentence"], "token_frequencies": s["token_frequencies"]}
            for s in result["sentences"]
        ],
    }
    with open("outputs/05_bow.json", "w") as f:
        json.dump(slim, f, indent=2)
