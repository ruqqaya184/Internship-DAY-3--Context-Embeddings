"""
bert_embeddings.py
---------------------
Pulls contextual word embeddings from a pretrained BERT model to:
    1. Show "bank" gets a DIFFERENT vector in its two Day 2 senses
       (financial vs. riverbank) -- resolving Day 2's open question.
    2. Re-measure the same 5 synonym pairs from Days 1-2 using BERT,
       for the Day 1-3 comparison table.
    3. Encode "bank" across 5 different sentences (mixed senses) so
       tsne_plot.py can visualize context-sensitive clustering.

*** Requires: pip install torch transformers
    Needs internet access once, to download bert-base-uncased (~440MB).
    Not available in the sandbox this project was authored in -- run
    this on your own machine (see README.md for setup). ***

How this resolves Day 2's open question:
    Word2Vec computes a word's vector ONCE, at training time, then looks
    it up from a fixed table -- the sentence being processed is never an
    input to that lookup. BERT is fundamentally different: it re-runs a
    full forward pass THROUGH THE WHOLE SENTENCE every time, using
    self-attention so every token's representation is computed as a
    function of every other token in that specific sentence. "Bank" is
    never assigned one fixed vector in isolation -- its embedding is
    recomputed fresh from its neighbors on every call. That's exactly
    the "compute at inference time, from context" mechanism Day 2
    identified as necessary.
"""

import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "bert-base-uncased"

SENSE_1_SENTENCE = "The central bank raised interest rates on Tuesday."
SENSE_2_SENTENCE = "They sat quietly on the bank of the river, watching the water drift past."

# Extra sentences for the t-SNE plot -- mixed senses, more contexts than
# just the two above, so the 2D projection has enough points to show
# clustering by sense.
TSNE_SENTENCES = [
    ("financial", "The central bank raised interest rates on Tuesday."),
    ("financial", "Analysts said the bank would announce new policy soon."),
    ("financial", "She works as a manager at the local bank downtown."),
    ("river", "They sat quietly on the bank of the river, watching the water drift past."),
    ("river", "Fishermen gathered along the muddy bank near the river bend."),
]

SYNONYM_PAIRS = [
    ("car", "She wanted to buy a new car before the winter.", "car"),
    ("automobile", "He decided to purchase a reliable automobile for long drives.", "automobile"),
    ("buy", "She wanted to buy a new car before the winter.", "buy"),
    ("purchase", "He decided to purchase a reliable automobile for long drives.", "purchase"),
    ("big", "It was a big decision for the family.", "big"),
    ("large", "Choosing to relocate was a large decision for the household.", "large"),
    ("happy", "She felt happy when she received the acceptance letter.", "happy"),
    ("glad", "He was glad to hear his research paper had been accepted.", "glad"),
    ("start", "The company plans to start a new project next month.", "start"),
    ("begin", "The team will begin development once requirements are finalized.", "begin"),
]
PAIR_ORDER = [("car", "automobile"), ("buy", "purchase"), ("big", "large"),
              ("happy", "glad"), ("start", "begin")]


def get_word_vector(sentence, target_word, tokenizer, model):
    inputs = tokenizer(sentence, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    last_hidden = outputs.last_hidden_state[0]
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    for i, tok in enumerate(tokens):
        if tok.replace("##", "") == target_word.lower():
            return last_hidden[i].numpy()
    raise ValueError(f"'{target_word}' not found as a token in: {tokens}")


def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


if __name__ == "__main__":
    print(f"Loading {MODEL_NAME} (first run downloads ~440MB)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()

    # --- 1. Polysemy test ---
    vec_1 = get_word_vector(SENSE_1_SENTENCE, "bank", tokenizer, model)
    vec_2 = get_word_vector(SENSE_2_SENTENCE, "bank", tokenizer, model)
    poly_sim = cosine(vec_1, vec_2)
    print(f"\n--- Polysemy test: 'bank' ---")
    print(f"Financial-sense vector (first 6 dims): {vec_1[:6].tolist()}")
    print(f"River-sense vector (first 6 dims):     {vec_2[:6].tolist()}")
    print(f"Cosine similarity between senses: {poly_sim:.4f}  (Word2Vec gave 1.0 -- identical)")

    # --- 2. Synonym pairs ---
    print(f"\n--- Synonym pairs: BERT contextual similarity ---")
    synonym_results = []
    vec_cache = {}
    for word, sentence, target in SYNONYM_PAIRS:
        vec_cache[word] = get_word_vector(sentence, target, tokenizer, model)
    for a, b in PAIR_ORDER:
        sim = cosine(vec_cache[a], vec_cache[b])
        print(f"  {a} / {b}: {sim:.4f}")
        synonym_results.append({"pair": [a, b], "bert_similarity": sim})
    avg = sum(r["bert_similarity"] for r in synonym_results) / len(synonym_results)
    print(f"  Average: {avg:.4f}")

    # --- 3. t-SNE source sentences ---
    print(f"\n--- Encoding 'bank' across {len(TSNE_SENTENCES)} sentences for t-SNE ---")
    tsne_vectors = []
    for sense, sentence in TSNE_SENTENCES:
        v = get_word_vector(sentence, "bank", tokenizer, model)
        tsne_vectors.append({"sense": sense, "sentence": sentence, "vector": v.tolist()})
        print(f"  [{sense}] {sentence[:60]}...")

    import os
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/15_bert_embeddings.json", "w") as f:
        json.dump({
            "polysemy": {
                "sense_1_sentence": SENSE_1_SENTENCE,
                "sense_2_sentence": SENSE_2_SENTENCE,
                "vector_1_preview": vec_1[:8].tolist(),
                "vector_2_preview": vec_2[:8].tolist(),
                "cosine_similarity": poly_sim,
            },
            "synonym_pairs": synonym_results,
            "synonym_average": avg,
            "tsne_source_vectors": tsne_vectors,
        }, f, indent=2)
    print("\nSaved outputs/15_bert_embeddings.json "
          "(used by comparison_table.py and tsne_plot.py)")
