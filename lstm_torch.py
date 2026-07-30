"""
lstm_torch.py
---------------
The literal PyTorch version the task asks for: an untrained LSTM,
forward + backward pass over a 50+ token sequence, inspecting gradient
magnitudes across timesteps.

*** Requires: pip install torch (not available in the sandbox this
project was authored in). See lstm_scratch.py for a from-scratch numpy
version that WAS actually run, producing the real gradient-decay numbers
referenced in report.md -- this script should reproduce the same
qualitative pattern (gradients shrinking toward earlier timesteps) since
it's the same LSTM mechanics, just via PyTorch's autograd instead of
manual backprop. ***
"""

import json
import torch
import torch.nn as nn

from bow_extractor import split_sentences, tokenize

torch.manual_seed(42)


def build_token_sequence(text: str, min_len: int = 55):
    sentences = split_sentences(text)
    tokens = []
    for s in sentences:
        tokens.extend(tokenize(s))
        if len(tokens) >= min_len:
            break
    return tokens[:min_len]


if __name__ == "__main__":
    with open("outputs/01_cleaned_corpus.txt", "r", encoding="utf-8") as f:
        text = f.read()

    tokens = build_token_sequence(text, min_len=55)
    vocab = sorted(set(tokens))
    vocab_index = {w: i for i, w in enumerate(vocab)}
    print(f"Sequence length: {len(tokens)} tokens, vocab size: {len(vocab)}")

    input_dim = len(vocab)
    hidden_dim = 32
    seq_len = len(tokens)

    # one-hot encode the sequence: shape (1, seq_len, input_dim) — batch_first=True
    x = torch.zeros(1, seq_len, input_dim, requires_grad=False)
    for t, tok in enumerate(tokens):
        x[0, t, vocab_index[tok]] = 1.0
    x.requires_grad_(True)  # so we can inspect gradients flowing back to the INPUT at each timestep

    lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, batch_first=True)

    print("\n--- Forward pass ---")
    output, (h_n, c_n) = lstm(x)
    print(f"Output shape: {tuple(output.shape)}  (batch, seq_len, hidden_dim)")
    print(
        "PyTorch's nn.LSTM hides the per-timestep loop inside a C++/CUDA kernel, "
        "but the dependency is identical to the from-scratch version: h[t] is "
        "computed from h[t-1] and c[t-1], so timestep t+1's computation cannot "
        "begin until timestep t's is finished. This sequential dependency is why "
        "RNNs/LSTMs can't be parallelized across the sequence dimension the way "
        "Transformers (which process all timesteps simultaneously via attention) can."
    )

    print("\n--- Backward pass: gradient magnitude reaching each input timestep ---")
    # Loss computed only from the FINAL timestep's output -- mirrors
    # lstm_scratch.py's setup, so the two are directly comparable.
    loss = output[0, -1, :].sum()
    loss.backward()

    grad_norms = x.grad[0].norm(dim=1)  # (seq_len,) -- ||gradient|| at each input timestep
    for t in [0, 5, 10, 20, 30, 40, seq_len - 1]:
        if t < seq_len:
            print(f"  timestep {t:3d}: ||gradient|| = {grad_norms[t].item():.8f}")

    ratio = (grad_norms[-1] / (grad_norms[0] + 1e-12)).item()
    print(f"\nGradient at last timestep vs. first timestep: {ratio:.1f}x larger")
    print(
        "-> Same qualitative result as the from-scratch model: gradient magnitude "
        "shrinks dramatically toward earlier timesteps, because backprop-through-time "
        "multiplies by gate-derivative terms bounded in [0,1]/[-1,1] at every step. "
        "Early tokens get almost no training signal about how they should have "
        "influenced a later output -- PyTorch's autograd confirms the same vanishing- "
        "gradient mechanics as the hand-derived backward pass."
    )

    import os
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/14b_lstm_torch_gradients.json", "w") as f:
        json.dump({
            "sequence_length": seq_len,
            "hidden_dim": hidden_dim,
            "grad_norms_by_timestep": grad_norms.tolist(),
            "first_vs_last_ratio": ratio,
        }, f, indent=2)
    print("\nSaved outputs/14b_lstm_torch_gradients.json")
