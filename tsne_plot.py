"""
tsne_plot.py
--------------
Encodes "bank" across multiple different-context sentences using both
Word2Vec (static) and a pretrained transformer (contextual), then
projects both sets of vectors into 2D with t-SNE and plots them side by
side -- static clustering (all points collapse to ~1 spot, since
Word2Vec has one vector per word regardless of sentence) vs.
context-sensitive clustering (transformer points should visibly separate
by sense: financial-sense sentences near each other, river-sense
sentences near each other, but the two groups apart).

Word2Vec side: runs standalone with only numpy + sklearn (already
verified in this project).
Transformer side: needs outputs/15_bert_embeddings.json, produced by
running bert_embeddings.py (torch + transformers + internet required).
If that file is missing, this script still plots the Word2Vec panel and
clearly labels the transformer panel as pending.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

TSNE_SENTENCES_LABELS = [
    ("financial", "bank (financial) #1"),
    ("financial", "bank (financial) #2"),
    ("financial", "bank (financial) #3"),
    ("river", "bank (river) #1"),
    ("river", "bank (river) #2"),
]

COLORS = {"financial": "#1F3864", "river": "#2E9E4F"}


def load_word2vec_bank_vector():
    """Word2Vec has exactly ONE vector for 'bank' -- to plot it 5 times
    (once per sentence, matching the transformer panel's 5 points) we
    just repeat the same stored vector, since that repetition IS the
    point being illustrated."""
    W_in = np.load("outputs/word2vec_scratch_embeddings.npy")
    with open("outputs/word2vec_scratch_vocab.json") as f:
        word2idx = json.load(f)
    vec = W_in[word2idx["bank"]]
    return [vec for _ in range(5)]


def load_bert_vectors():
    path = "outputs/15_bert_embeddings.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    return [np.array(item["vector"]) for item in data["tsne_source_vectors"]]


def plot_panel(ax, vectors_2d, title, note=None):
    for i, ((sense, label), (x, y)) in enumerate(zip(TSNE_SENTENCES_LABELS, vectors_2d)):
        ax.scatter(x, y, c=COLORS[sense], s=140, edgecolors="white", linewidths=1.5, zorder=3)
        ax.annotate(label, (x, y), fontsize=8, xytext=(6, 6), textcoords="offset points")
    ax.set_title(title, fontsize=13, fontweight="bold", color="#1F3864")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if note:
        ax.text(0.5, -0.08, note, transform=ax.transAxes, ha="center", fontsize=9,
                 style="italic", color="#595959")


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    # --- Panel 1: Word2Vec (static) ---
    w2v_vectors = load_word2vec_bank_vector()
    w2v_arr = np.array(w2v_vectors)
    # t-SNE needs distinct points to be meaningful; since these 5 vectors
    # are IDENTICAL, add a microscopic jitter purely so all 5 labels are
    # visible instead of perfectly overlapping -- the near-total overlap
    # IS the real result (Word2Vec truly returns one vector, no jitter).
    jittered = w2v_arr + np.random.RandomState(0).normal(0, 1e-6, w2v_arr.shape)
    tsne_w2v = TSNE(n_components=2, perplexity=3, random_state=42, init="pca")
    coords_w2v = tsne_w2v.fit_transform(jittered)
    plot_panel(axes[0], coords_w2v, "Word2Vec (static) — all 5 points collapse",
               "One stored vector per word, regardless of sentence")

    # --- Panel 2: Transformer (contextual) ---
    bert_vectors = load_bert_vectors()
    if bert_vectors is not None:
        coords_bert = TSNE(n_components=2, perplexity=3, random_state=42, init="pca").fit_transform(np.array(bert_vectors))
        plot_panel(axes[1], coords_bert, "BERT (contextual) — senses should separate",
                   "Vector recomputed per sentence from surrounding words")
    else:
        axes[1].text(0.5, 0.5, "Pending:\nrun bert_embeddings.py first\n(needs torch + transformers)",
                      ha="center", va="center", fontsize=11, color="#B00000")
        axes[1].set_xticks([])
        axes[1].set_yticks([])
        for spine in axes[1].spines.values():
            spine.set_visible(False)
        axes[1].set_title("BERT (contextual) — pending", fontsize=13, fontweight="bold", color="#1F3864")

    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=10, label=s.capitalize())
               for s, c in COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Static vs. Context-Sensitive Clustering of \"bank\"", fontsize=15, fontweight="bold")
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])

    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/day3_tsne_comparison.png", dpi=150, bbox_inches="tight")
    print("Saved outputs/day3_tsne_comparison.png")
    if bert_vectors is None:
        print("Re-run this script after bert_embeddings.py to get the real BERT panel.")
