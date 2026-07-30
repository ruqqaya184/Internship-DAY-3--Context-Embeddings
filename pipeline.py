"""
pipeline.py
-------------
Runs the full Day 3 pipeline. Stages needing only numpy/sklearn/matplotlib
run automatically; the BERT stage (torch + transformers + internet) runs
if available, otherwise is clearly skipped with instructions.
"""

import os
import subprocess
import sys

CORE_STAGES = [
    ("Cleaning text", "clean_text.py"),
    ("N-gram language model (bigram/trigram)", "ngram_model.py"),
    ("N-gram co-occurrence synonym vectors", "ngram_vectors.py"),
    ("LSTM from scratch: forward/backward, gradient decay", "lstm_scratch.py"),
    ("Word2Vec from scratch (Day 2 carryover, needed for t-SNE)", "word2vec_scratch.py"),
]

BERT_STAGE = ("BERT contextual embeddings", "bert_embeddings.py")
LSTM_TORCH_STAGE = ("LSTM (literal PyTorch version)", "lstm_torch.py")
FINAL_STAGES = [
    ("Comparison table: TF-IDF vs n-gram vs Word2Vec vs transformer", "comparison_table.py"),
    ("t-SNE plot: static vs contextual clustering", "tsne_plot.py"),
]


def run(label, script):
    print(f"\n{'='*60}\n{label}  ({script})\n{'='*60}")
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        print(f"!! {script} failed (exit code {result.returncode}).")
    return result.returncode == 0


def main():
    os.makedirs("outputs", exist_ok=True)
    if not os.path.exists("input_corpus.txt"):
        print("input_corpus.txt not found — copy it from Day 1/2 first.")
        sys.exit(1)

    for label, script in CORE_STAGES:
        run(label, script)

    print(f"\n{'='*60}\nLSTM (literal PyTorch version)\n{'='*60}")
    try:
        import torch  # noqa
        run(*LSTM_TORCH_STAGE)
    except ImportError:
        print("torch not installed — skipping lstm_torch.py (lstm_scratch.py "
              "already gave real gradient-decay numbers without needing torch).\n"
              "Run: pip install torch\nThen: python lstm_torch.py")

    print(f"\n{'='*60}\nBERT contextual embeddings\n{'='*60}")
    try:
        import torch, transformers  # noqa
        run(*BERT_STAGE)
    except ImportError:
        print("torch/transformers not installed — skipping bert_embeddings.py.\n"
              "Run: pip install torch transformers\n"
              "Then: python bert_embeddings.py\n"
              "(needs internet the first time, to download bert-base-uncased)")

    for label, script in FINAL_STAGES:
        run(label, script)

    print("\nAll stages attempted. See outputs/ for JSON artifacts, "
          "outputs/day3_tsne_comparison.png for the plot, and report.md "
          "for the write-up.")


if __name__ == "__main__":
    main()
