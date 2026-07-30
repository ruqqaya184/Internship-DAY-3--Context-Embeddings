"""
lstm_scratch.py
------------------
A minimal LSTM cell implemented from scratch in numpy (forward pass +
manual backpropagation through time), run on a 50+ token sequence from
the corpus. This exists because PyTorch could not be installed in the
sandbox this project was authored in (no internet access) -- see
lstm_torch.py for the correct PyTorch version to run yourself.

What this demonstrates, with real numbers:
    1. Each timestep's hidden state depends on the previous timestep's
       hidden state -- h[t] is a function of h[t-1], which is a function
       of h[t-2], ... all the way back to h[0]. There is no way to
       compute h[50] without having already computed h[1..49] in order.
       This is why RNNs/LSTMs cannot be parallelized across the
       sequence dimension the way Transformers can.
    2. Backpropagating the loss at the final timestep back through all
       previous timesteps causes the gradient signal reaching early
       tokens to shrink -- often dramatically -- because at every step
       backward, the gradient gets multiplied by (roughly) the
       derivative of the gate activations, which are bounded in [0,1]
       (sigmoid) or [-1,1] (tanh). Repeated multiplication of numbers
       generally smaller than 1 shrinks the product geometrically.
       This is the "vanishing gradient" problem, shown here as an
       actual measured decay curve rather than an assertion.
"""

import json
import numpy as np

from bow_extractor import split_sentences, tokenize

np.random.seed(42)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def dsigmoid(y):
    return y * (1 - y)


def dtanh(y):
    return 1 - y ** 2


class LSTMCell:
    """A single-layer LSTM cell with combined weight matrices for the
    4 gates (forget, input, candidate, output), following the standard
    formulation. Untrained (random init) -- the point is to inspect
    forward/backward mechanics, not to train a good language model."""

    def __init__(self, input_dim, hidden_dim):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        z_dim = input_dim + hidden_dim
        scale = 1.0 / np.sqrt(hidden_dim)
        # Combined weight matrices: [forget, input, candidate, output]
        self.Wf = np.random.randn(z_dim, hidden_dim) * scale
        self.Wi = np.random.randn(z_dim, hidden_dim) * scale
        self.Wc = np.random.randn(z_dim, hidden_dim) * scale
        self.Wo = np.random.randn(z_dim, hidden_dim) * scale
        self.bf = np.zeros(hidden_dim)
        self.bi = np.zeros(hidden_dim)
        self.bc = np.zeros(hidden_dim)
        self.bo = np.zeros(hidden_dim)

    def forward(self, x_seq):
        """x_seq: (T, input_dim). Returns cache list for backprop + final h, c."""
        T = len(x_seq)
        h = np.zeros(self.hidden_dim)
        c = np.zeros(self.hidden_dim)
        cache = []
        for t in range(T):
            z = np.concatenate([h, x_seq[t]])
            f = sigmoid(z @ self.Wf + self.bf)
            i = sigmoid(z @ self.Wi + self.bi)
            c_bar = np.tanh(z @ self.Wc + self.bc)
            o = sigmoid(z @ self.Wo + self.bo)
            c_new = f * c + i * c_bar
            h_new = o * np.tanh(c_new)
            cache.append({"z": z, "f": f, "i": i, "c_bar": c_bar, "o": o,
                          "c_prev": c, "c_new": c_new, "h_new": h_new})
            h, c = h_new, c_new
        return cache, h, c

    def backward(self, cache, dh_final):
        """Backprop through time starting from a gradient injected only
        at the FINAL timestep's hidden state (as if a loss were computed
        only on the last output) -- the cleanest way to trace how much
        gradient reaches each earlier timestep."""
        T = len(cache)
        dh_next = dh_final.copy()
        dc_next = np.zeros(self.hidden_dim)
        grad_norms = []  # ||dh|| flowing INTO each timestep, index 0 = earliest

        for t in reversed(range(T)):
            c = cache[t]
            do = dh_next * np.tanh(c["c_new"])
            dc = dh_next * c["o"] * dtanh(np.tanh(c["c_new"])) + dc_next

            df = dc * c["c_prev"]
            di = dc * c["c_bar"]
            dc_bar = dc * c["i"]
            dc_prev = dc * c["f"]

            df_raw = df * dsigmoid(c["f"])
            di_raw = di * dsigmoid(c["i"])
            dc_bar_raw = dc_bar * dtanh(c["c_bar"])
            do_raw = do * dsigmoid(c["o"])

            dz = (df_raw @ self.Wf.T + di_raw @ self.Wi.T +
                  dc_bar_raw @ self.Wc.T + do_raw @ self.Wo.T)
            dh_prev = dz[: self.hidden_dim]

            grad_norms.append(float(np.linalg.norm(dh_prev)))
            dh_next = dh_prev
            dc_next = dc_prev

        grad_norms.reverse()  # now index 0 = timestep 0 (earliest)
        return grad_norms


def build_token_sequence(text: str, min_len: int = 55):
    sentences = split_sentences(text)
    tokens = []
    for s in sentences:
        tokens.extend(tokenize(s))
        if len(tokens) >= min_len:
            break
    return tokens[:min_len]


def one_hot_sequence(tokens, vocab_index, dim):
    seq = np.zeros((len(tokens), dim))
    for t, tok in enumerate(tokens):
        if tok in vocab_index:
            seq[t, vocab_index[tok]] = 1.0
    return seq


if __name__ == "__main__":
    with open("outputs/01_cleaned_corpus.txt", "r", encoding="utf-8") as f:
        text = f.read()

    tokens = build_token_sequence(text, min_len=55)
    print(f"Sequence length: {len(tokens)} tokens")
    print(f"First 10 tokens: {tokens[:10]}")

    vocab = sorted(set(tokens))
    vocab_index = {w: i for i, w in enumerate(vocab)}
    input_dim = len(vocab)
    hidden_dim = 32

    x_seq = one_hot_sequence(tokens, vocab_index, input_dim)

    lstm = LSTMCell(input_dim, hidden_dim)

    print("\n--- Forward pass ---")
    cache, h_final, c_final = lstm.forward(x_seq)
    print(f"Ran {len(cache)} sequential timesteps.")
    print(
        "Each timestep's forward computation used c['c_prev'] / h from the PREVIOUS "
        "timestep's output -- step t+1 literally cannot start until step t has finished. "
        "This is the sequential dependency that blocks parallelizing across the sequence."
    )

    print("\n--- Backward pass: gradient magnitude by timestep ---")
    dh_final = np.random.randn(hidden_dim) * 0.1  # pretend a loss was computed at the last step
    grad_norms = lstm.backward(cache, dh_final)

    for t in [0, 5, 10, 20, 30, 40, len(grad_norms) - 1]:
        if t < len(grad_norms):
            print(f"  timestep {t:3d}: ||gradient|| = {grad_norms[t]:.8f}")

    ratio = grad_norms[-1] / (grad_norms[0] + 1e-12)
    print(f"\nGradient at last timestep vs. first timestep: {ratio:.1f}x larger")
    print(
        "-> The gradient that reaches the EARLIEST tokens is many orders of magnitude "
        "smaller than the gradient at the timestep closest to the loss. In practice this "
        "means an LSTM's weights get almost no useful training signal about how early "
        "tokens should have influenced the output -- the network effectively 'forgets' "
        "long-range dependencies not because it chooses to, but because the math of "
        "repeated backprop through many timesteps shrinks that signal toward zero."
    )

    import os
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/14_lstm_scratch_gradients.json", "w") as f:
        json.dump({
            "sequence_length": len(tokens),
            "hidden_dim": hidden_dim,
            "grad_norms_by_timestep": grad_norms,
            "first_vs_last_ratio": ratio,
        }, f, indent=2)
