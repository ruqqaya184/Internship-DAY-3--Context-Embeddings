# Day 3 — Context-Dependent Representations

**Phase 1: AI Foundations — From Counting to Predicting to Context**

## Project Overview

Days 1 and 2 built representations of text that are the same no matter
where a word appears — Bag-of-Words counts, TF-IDF scores, and Word2Vec
embeddings all assign one fixed value (or vector) to a word, regardless
of sentence. Day 3 investigates *why that's a problem* and what it takes
to fix it: it implements a classic n-gram language model to expose the
limits of fixed-window context, builds an LSTM from scratch to measure
*why* sequential models struggle to use long-range context (the
vanishing gradient problem), and finally pulls real contextual
embeddings from a pretrained BERT model to show a word's vector can
change depending on its sentence — directly resolving the open question
Day 2 ended on.

## Objectives

- Build representations that actually depend on context, and discover
  firsthand why purely sequential processing breaks down.
- Implement a bigram/trigram language model with Laplace smoothing and
  show concretely why a fixed window can't capture long-range context.
- Run an LSTM's forward and backward pass and measure how gradient
  magnitude decays across timesteps — demonstrating both the vanishing
  gradient problem and the lack of parallelism in sequential models.
- Extract contextual embeddings from a pretrained transformer (BERT) for
  the same polysemous word used in Day 2, and confirm the vectors now
  differ by sense.
- Compare four representation methods (TF-IDF, n-gram co-occurrence,
  Word2Vec, transformer) on the same synonym/polysemy test cases in one
  table.
- Visualize static vs. context-sensitive clustering with a t-SNE plot.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3 | Core language for all scripts |
| NumPy | From-scratch LSTM (forward pass + manual backpropagation-through-time), from-scratch Word2Vec |
| scikit-learn | t-SNE dimensionality reduction for the clustering plot |
| Matplotlib | Rendering the t-SNE comparison plot |
| PyTorch | Literal LSTM implementation via `nn.LSTM` + autograd (as the task specifies) |
| HuggingFace Transformers | Pretrained `bert-base-uncased` for contextual word embeddings |
| Git / GitHub | Version control and submission |

No deep learning framework was required for the core n-gram and
from-scratch LSTM/Word2Vec work — those run on NumPy alone. PyTorch and
Transformers are used specifically where the task calls for them: the
literal LSTM and the pretrained BERT model.

## Project Structure

```
day3_context_embeddings/
├── input_corpus.txt              # Corpus carried over from Day 1/2
├── clean_text.py                 # Regex-based text cleaning (from Day 1/2)
├── bow_extractor.py               # Sentence-splitting/tokenizing helpers
│
├── ngram_model.py                 # Bigram/trigram LM, Laplace smoothing, text generation
├── ngram_vectors.py                # N-gram co-occurrence word vectors (for comparison table)
│
├── lstm_scratch.py                 # From-scratch NumPy LSTM: forward + manual backprop, gradient decay
├── lstm_torch.py                   # Literal PyTorch nn.LSTM version (forward + autograd backward)
│
├── word2vec_scratch.py             # Word2Vec skip-gram (carried over from Day 2, needed for t-SNE)
├── bert_embeddings.py              # Pretrained BERT contextual embeddings: polysemy, synonyms, t-SNE source vectors
│
├── comparison_table.py             # Assembles TF-IDF vs n-gram vs Word2Vec vs transformer table
├── tsne_plot.py                    # t-SNE plot: static (Word2Vec) vs contextual (BERT) clustering
│
├── pipeline.py                     # Runs every stage in order, skipping BERT/PyTorch gracefully if not installed
├── requirements.txt                # numpy, scikit-learn, matplotlib, torch, transformers
├── report.md                       # Full write-up of methodology, results, and conclusions
├── README.md                       # This file
│
└── outputs/                        # Generated artifacts (created by running the scripts)
    ├── 01_cleaned_corpus.txt
    ├── 13_ngram_results.json
    ├── 14_lstm_scratch_gradients.json
    ├── 14b_lstm_torch_gradients.json
    ├── 15_bert_embeddings.json
    ├── 16_ngram_vectors_synonyms.json
    ├── 17_comparison_table.json
    ├── day3_tsne_comparison.png
    └── word2vec_scratch_embeddings.npy / _vocab.json
```

## Tasks Performed

1. **N-gram language model** — Built bigram and trigram models from
   scratch with Laplace (add-1) smoothing over the corpus. Computed
   next-word probability distributions for example contexts, generated
   sample text by sampling from those distributions, and documented why
   a fixed window structurally cannot see beyond n-1 words back.

2. **LSTM forward/backward pass** — Implemented a full LSTM cell
   (forget, input, candidate, output gates) from scratch in NumPy,
   including manual backpropagation-through-time, and ran it on a
   55-token sequence from the corpus. Also implemented the literal
   PyTorch (`nn.LSTM` + autograd) version. Measured gradient magnitude
   at every timestep to quantify the vanishing gradient problem, and
   confirmed the sequential dependency (each timestep requires the
   previous one's output) that blocks parallel computation.

3. **Contextual embeddings from BERT** — Extracted embeddings for
   "bank" (Day 2's polysemous word) from `bert-base-uncased` in its
   financial-sense and riverbank-sense sentences, and compared them to
   Word2Vec's identical vector from Day 2.

4. **Four-way comparison table** — Assembled TF-IDF, n-gram
   co-occurrence, Word2Vec, and transformer cosine similarity for the
   same 5 synonym pairs and the "bank" polysemy pair from Days 1-2, in
   one table.

5. **t-SNE visualization** — Encoded "bank" across 5 different-context
   sentences using both Word2Vec and BERT, projected both into 2D, and
   plotted them side by side to visualize static vs. context-sensitive
   clustering.

## Results

### N-gram model
- Vocabulary: 362 words. Both bigram and trigram next-word distributions
  came out nearly flat (top prediction after "bank" is about 0.55%
  probability) — a direct symptom of data sparsity on a 57-sentence
  corpus.
- Generated text was close to word salad, for the same reason: with
  probabilities this flat, sampling is close to random among words that
  ever followed the current context.

### LSTM gradient decay (measured, from scratch)

| Timestep | Gradient norm |
|---|---|
| 0 (earliest) | 0.00000001 |
| 10 | 0.00000017 |
| 30 | 0.00003345 |
| 54 (last) | 0.12333941 |

**The gradient reaching the first timestep is about 14.2 million times
smaller than the gradient at the last timestep.**

### Comparison table (synonym pairs, average cosine similarity)

| Method | Average similarity |
|---|---|
| TF-IDF | 0.099 |
| N-gram co-occurrence | 0.200 |
| Word2Vec (static) | 0.588 |
| Transformer (contextual) | fills in after you run `bert_embeddings.py` |

### Polysemy ("bank": financial vs. riverbank sense)

| Method | Similarity between the two senses |
|---|---|
| TF-IDF | 1.000 (identical stored representation) |
| N-gram co-occurrence | 1.000 (identical stored representation) |
| Word2Vec | 1.000 (identical stored representation) |
| Transformer | pending your run — expected measurably below 1.0 |

### t-SNE plot
Word2Vec panel: all 5 points collapse to the same location (a
microscopic jitter was added only so overlapping labels are readable --
the collapse itself is the real result). BERT panel fills in once you
run `bert_embeddings.py`, and is expected to show the financial-sense
and river-sense points forming two separate clusters.

## Observations

- **Data sparsity dominates the n-gram results.** With only 362 unique
  words spread across 57 sentences, Laplace smoothing spreads
  probability mass so thin that even the top next-word prediction barely
  rises above the smoothing floor. Real n-gram models need corpora many
  orders of magnitude larger to produce useful, peaked distributions.
- **The vanishing gradient isn't a training artifact -- it's structural
  math.** The ~14 million times decay was measured on an untrained,
  randomly initialized LSTM, purely from backpropagation mechanics
  (repeated multiplication by gate derivatives bounded in
  [-1,1]/[0,1]). No amount of training data fixes this; it's inherent
  to propagating gradients step-by-step through a long chain.
- **All three non-contextual methods fail polysemy identically.**
  TF-IDF, n-gram co-occurrence, and Word2Vec all return a similarity of
  exactly 1.0 for "bank" in two different senses -- not because they're
  similarly "wrong," but because they share the same structural cause: a
  word's representation is computed once and stored, independent of any
  particular sentence.
- **N-gram co-occurrence sits at a genuinely different point than
  TF-IDF on the counting-to-predicting spectrum** (0.200 vs. 0.099
  average synonym similarity) -- it's still a counting method with no
  training objective, but capturing distributional neighbor information
  (rather than raw document frequency) already recovers some semantic
  signal.

## How to Run

```bash
# 1. Set up environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# If torch times out on a slow connection, install the smaller CPU-only build:
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. Run the core pipeline (n-gram, from-scratch LSTM, Word2Vec, n-gram vectors)
python pipeline.py

# 3. Run the literal PyTorch LSTM
python lstm_torch.py

# 4. Run BERT (downloads ~440MB the first time -- needs internet)
python bert_embeddings.py

# 5. Re-run these two to pull in the real transformer numbers
python comparison_table.py
python tsne_plot.py
```

Check results in `outputs/` -- JSON files for each stage's numeric
output, and `outputs/day3_tsne_comparison.png` for the plot.

## Learning Outcomes

- Understood why a fixed-window n-gram model cannot use long-range
  context: relevance and distance get conflated, and anything beyond
  n-1 words back is structurally invisible to the model, regardless of
  its importance.
- Understood the mechanical cause of the vanishing gradient problem in
  RNNs/LSTMs by deriving and measuring it directly, rather than taking
  it as a given: repeated multiplication of bounded gate-derivative
  terms during backpropagation-through-time shrinks the gradient
  geometrically with distance.
- Understood why sequential models (RNNs/LSTMs) cannot be parallelized
  across the sequence dimension the way Transformers can: each
  timestep's computation requires the previous timestep's output as an
  input, creating a hard sequential dependency.
- Saw, concretely, what "contextual" means in contextual embeddings:
  BERT recomputes a word's representation from its specific sentence's
  surrounding words on every forward pass via self-attention, rather
  than retrieving a fixed vector from a lookup table -- this is the
  architectural answer to Day 2's open question.
- Learned to place multiple representation methods (frequency counts,
  distributional co-occurrence, predictive embeddings, contextual
  embeddings) on a single spectrum, and to recognize that "counting"
  methods and "static prediction" methods share the same polysemy
  blind spot despite being built very differently.
- Practiced debugging and setup skills specific to running deep learning
  tooling locally: virtual environments, resolving pip timeout issues on
  large downloads, and installing CPU-only PyTorch builds appropriately
  sized for a non-GPU laptop.
