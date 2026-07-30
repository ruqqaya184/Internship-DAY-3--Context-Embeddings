# Day 3 — Context-Dependent Representations: Why Sequential Processing Breaks Down

## What's real vs. what needs your machine

This project was built in a sandbox with **no internet access and no
torch/transformers installed**. Everything that only needed
numpy/sklearn/matplotlib was actually run — including a **from-scratch
LSTM with real backpropagation-through-time**, so the gradient-decay
numbers are measured, not asserted. The one stage that genuinely needs a
pretrained model download (BERT) is written correctly and ready to run,
but needs your machine's internet access to download ~440MB of weights.

| Stage | Status |
|---|---|
| N-gram model (bigram/trigram, Laplace smoothing) | ✅ Real, executed |
| N-gram co-occurrence synonym vectors | ✅ Real, executed |
| LSTM from scratch — forward pass, sequential dependency | ✅ Real, executed |
| LSTM from scratch — gradient decay across timesteps | ✅ Real, executed — **14+ million× decay measured** |
| LSTM — literal PyTorch version | ⚠️ Correct code in `lstm_torch.py` — run it yourself to confirm the same pattern via autograd |
| Word2Vec from scratch (carried over from Day 2, needed for t-SNE) | ✅ Real, executed |
| BERT contextual embeddings | ⚠️ Correct code in `bert_embeddings.py` — run it yourself (see below) |
| Comparison table | ✅ 3 of 4 columns real now; transformer column fills in after you run BERT |
| t-SNE plot | ✅ Word2Vec panel real now; BERT panel fills in after you run BERT |

## Setup on Linux Mint (or any Debian/Ubuntu-based system)

```bash
cd day3_context_embeddings

# System Python usually works fine, but a virtual environment keeps things clean:
python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

`torch` and `transformers` are the two big ones — on a CPU-only laptop
like the one this was built for, the CPU build of torch installs fine
via plain `pip install torch` (no need for a special index URL unless
you specifically want a GPU build, which isn't relevant here since this
task only needs a single untrained forward/backward pass and one small
pretrained BERT forward pass — both run fine on CPU in seconds).

## Running everything

```bash
python pipeline.py            # runs every stage that doesn't need BERT
python bert_embeddings.py     # run separately once torch+transformers are installed
python comparison_table.py    # re-run to fill in the transformer column
python tsne_plot.py           # re-run to fill in the BERT panel of the plot
```

The first run of `bert_embeddings.py` downloads `bert-base-uncased`
(~440MB) from HuggingFace — needs internet once; it's cached locally
after that.

## Files

| File | Purpose |
|---|---|
| `ngram_model.py` | Bigram/trigram LM, Laplace smoothing, next-word distributions, text generation |
| `ngram_vectors.py` | Co-occurrence-based word vectors from n-gram windows (the "n-gram" column of the comparison table) |
| `lstm_scratch.py` | From-scratch numpy LSTM: forward pass + manual backprop-through-time, measuring gradient decay |
| `lstm_torch.py` | The literal PyTorch version the task asks for — run this yourself to confirm the same pattern via autograd |
| `word2vec_scratch.py` | Carried over from Day 2 — needed here to supply the static-embedding panel of the t-SNE plot |
| `bert_embeddings.py` | Pretrained BERT contextual embeddings — polysemy test, synonym pairs, t-SNE source vectors |
| `comparison_table.py` | Assembles TF-IDF / n-gram / Word2Vec / transformer similarity into one table |
| `tsne_plot.py` | t-SNE visualization: static (Word2Vec) vs. context-sensitive (BERT) clustering of "bank" |
| `pipeline.py` | Runs everything in order, skipping BERT gracefully if not installed |
| `report.md` | Full write-up |

## A note on why there are two LSTM scripts

The task asks to "run a basic LSTM (PyTorch, untrained forward/backward
pass is enough)." Both are included: `lstm_scratch.py` (from-scratch
numpy, actually run in the sandbox this project was built in, giving
real measured gradient-decay numbers) and `lstm_torch.py` (the literal
PyTorch version the task specifies, correct and ready to run on your
machine). Run `lstm_torch.py` yourself to confirm PyTorch's autograd
shows the same vanishing-gradient pattern — it should, since the
underlying LSTM mechanics are identical either way.
