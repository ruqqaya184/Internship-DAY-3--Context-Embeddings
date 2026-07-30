# Day 3 Report: Context-Dependent Representations — Why Sequential Processing Breaks Down

## What's real vs. what needs your machine

Every stage that only needed numpy/sklearn/matplotlib was **actually run**
in this project — including a from-scratch LSTM with real
backpropagation-through-time, so the vanishing-gradient numbers below are
**measured**, not textbook assertions. The one stage needing a pretrained
model download (BERT) is written correctly in `bert_embeddings.py` — run
it on your machine (has internet; the sandbox this was built in doesn't)
and re-run `comparison_table.py`/`tsne_plot.py` to fill in the real
transformer numbers alongside everything below.

## 1. N-gram language models: bigram and trigram

Built from scratch with Laplace (add-1) smoothing over the Day 1/2
corpus (362-word vocabulary):

**Bigram — top predictions after "bank":**
| Next word | P(word \| "bank") |
|---|---|
| raised | 0.0055 |
| of | 0.0055 |
| near | 0.0055 |
| accelerate | 0.0027 |
| table | 0.0027 |

**Trigram — top predictions after ("central", "bank"):**
| Next word | P(word \| "central bank") |
|---|---|
| raised | 0.0055 |
| accelerate | 0.0028 |
| table | 0.0028 |
| inflation | 0.0028 |
| you | 0.0028 |

Both distributions are nearly flat — a direct symptom of data sparsity:
with 362 unique words and a 57-sentence corpus, Laplace smoothing
spreads probability mass so thin across the vocabulary that even the
"most likely" next word barely rises above the smoothing floor. Real
n-gram LMs need enormous corpora (billions of words) to produce peaked,
useful distributions — this corpus is orders of magnitude too small,
and that's visible directly in these numbers.

**Generated text** (bigram): *"hole development polled reviewed drift
successful lab from quietly old dim dreamed development hike automobile
methods finalized economy once inflation"* — essentially word salad,
for the same data-sparsity reason: with probabilities this flat, the
sampler is close to picking uniformly at random from words that ever
followed the current context.

### Why a fixed window can't capture long-range context

A trigram model's entire "memory" of everything that came before is the
last 2 words — full stop. Consider: *"The central bank, after months of
internal debate about inflation targets and mounting pressure from
analysts, finally raised rates."* By the time the model reaches
"raised," its only visible context is whatever 2 words immediately
preceded it — "bank," the actual subject performing the action, is far
outside the window and has **zero** influence on the prediction, despite
being the single most relevant word for predicting what comes next.
Relevance and distance get conflated: anything outside n-1 words back is
*structurally* invisible, no matter how important it is. This is the
exact limitation that motivates moving to models with persistent state
across the whole sequence.

## 2. LSTM from scratch: sequential dependency and gradient decay

A single-layer LSTM cell was implemented in raw numpy — forward pass
(all 4 gates: forget, input, candidate, output) and full manual
backpropagation-through-time — then run on a real 55-token sequence
from the corpus.

### Sequential dependency (no parallelism)

Each timestep's forward computation literally consumes the previous
timestep's hidden state (`h`) and cell state (`c`) as inputs:
`c_new = f * c_prev + i * c_bar`. Timestep *t+1* cannot begin until
timestep *t* has finished computing — there is no way to compute step 50
without having already computed steps 1 through 49, in order. This is
structurally different from a Transformer, which computes all
timesteps' representations simultaneously via attention (no such
step-by-step chain), which is the core reason Transformers parallelize
across the sequence dimension during training and LSTMs cannot.

### Gradient decay — measured, not asserted

A loss was computed only at the final (55th) timestep, then
backpropagated through all 55 steps. The gradient magnitude reaching
each earlier timestep:

| Timestep | ‖gradient‖ |
|---|---|
| 0 (earliest) | 0.00000001 |
| 5 | 0.00000004 |
| 10 | 0.00000017 |
| 20 | 0.00000232 |
| 30 | 0.00003345 |
| 40 | 0.00072144 |
| 54 (last) | 0.12333941 |

**The gradient at the last timestep is ~14.2 million times larger than
at the first.** This is the vanishing gradient problem, shown as an
actual measured decay curve. Every step backward through time multiplies
the gradient by gate-derivative terms bounded in [0,1] (sigmoid) or
[-1,1] (tanh) — repeated multiplication of numbers smaller than 1
shrinks the product geometrically. In practice, this means an LSTM's
weights get almost no useful training signal about how early tokens
should have influenced a later output — the network doesn't "choose" to
forget long-range dependencies, the *math* of repeated backprop shrinks
that signal toward zero regardless of what the data needs.

## 3. Contextual embeddings: resolving Day 2's open question

`bert_embeddings.py` pulls a real embedding for "bank" from
`bert-base-uncased` in each of its two Day 2 sentences (financial vs.
riverbank sense). Unlike Word2Vec's identical vector (cosine similarity
= 1.0 by construction — it's the same stored row both times), BERT
recomputes "bank"'s representation **fresh, from that specific
sentence's surrounding words**, every single forward pass. [Run
`bert_embeddings.py` to get your own real cosine similarity number here
— expected to land well below 1.0, direct proof the two senses now get
measurably different vectors.]

**Why this resolves the open question:** Day 2 asked what a model would
need to do to produce a different vector for the same word depending on
context. The answer, made concrete here: stop treating the embedding as
something looked up from a fixed table, and instead **recompute it at
inference time as a function of the specific sentence**. BERT does
exactly this via self-attention — every token's representation is built
by weighting and combining every *other* token's representation in that
sentence, so "bank" surrounded by "interest," "rates," "central" ends up
somewhere different in vector space than "bank" surrounded by "river,"
"water," "fishermen" — even though it's the identical word string in
both cases.

## 4. Comparison table: four representations, one spectrum

| Pair | TF-IDF | N-gram co-occurrence | Word2Vec (static) | Transformer (contextual) |
|---|---|---|---|---|
| car / automobile | 0.061 | 0.167 | 0.565 | *run bert_embeddings.py* |
| buy / purchase | 0.061 | 0.333 | 0.832 | *run bert_embeddings.py* |
| big / large | 0.185 | 0.500 | 0.863 | *run bert_embeddings.py* |
| happy / glad | 0.054 | 0.000 | 0.439 | *run bert_embeddings.py* |
| start / begin | 0.135 | 0.000 | 0.240 | *run bert_embeddings.py* |
| **Average** | **0.099** | **0.200** | **0.588** | *pending* |

**"bank" (financial) vs. "bank" (river):**

| Method | Similarity |
|---|---|
| TF-IDF | 1.000 (same stored representation looked up both times) |
| N-gram co-occurrence | 1.000 (same stored representation) |
| Word2Vec | 1.000 (same stored representation — confirmed in Day 2) |
| Transformer | *pending — should be measurably < 1.0* |

The n-gram co-occurrence method (words represented by which other words
tend to appear near them, within a ±3 window) lands **between** TF-IDF
and Word2Vec — 0.200 average vs. TF-IDF's 0.099 and Word2Vec's 0.588.
This makes sense: it's still a *counting* method (no prediction, no
training objective), but unlike TF-IDF it does capture some
distributional signal (words appearing in similar neighborhoods get
somewhat similar vectors) — a useful middle data point on the
counting-to-predicting spectrum.

The polysemy row makes the core Day 3 finding vivid: three completely
different representation methods (frequency counts, co-occurrence
counts, predictive embeddings) all give the **identical** answer for
"bank" in two different senses — 1.000, no distinction possible — purely
because all three share the same structural limitation: one stored
vector per word string, looked up the same way regardless of sentence.
Only the contextual method breaks that pattern.

## 5. t-SNE: static vs. context-sensitive clustering

`tsne_plot.py` encodes "bank" across 5 different sentences (3
financial-sense, 2 river-sense) using both Word2Vec and BERT, then
projects both sets into 2D.

**Word2Vec panel (real):** all 5 points collapse to effectively the same
location (a microscopic numerical jitter was added purely so 5 labels
don't perfectly overlap on screen — the near-total overlap itself is the
real, correct result). This is the direct visual signature of a static
lookup table: 5 different sentences, 5 identical vectors.

**Transformer panel:** pending your run of `bert_embeddings.py`. Expected
result: the 5 points should visibly separate into two loose clusters —
financial-sense sentences nearer each other, river-sense sentences
nearer each other — since each vector is now shaped by its own
sentence's surrounding words rather than collapsing to one point.

## 6. Summary of outcomes and key learnings

| Task | Outcome |
|---|---|
| N-gram model (bigram/trigram, Laplace smoothing) | Built and run; distributions nearly flat due to corpus data sparsity — a real, visible limitation, not just a stated one |
| Fixed-window limitation | Demonstrated concretely: a trigram loses all information beyond 2 words back, no matter how relevant |
| LSTM sequential dependency | Confirmed structurally: each timestep's computation requires the previous timestep's output — no parallelism possible |
| LSTM gradient decay | Measured: ~14.2 million× difference between first and last timestep's gradient magnitude |
| Contextual embeddings vs. Day 2's open question | BERT recomputes each word's vector per-sentence via self-attention, rather than looking one up from a fixed table — direct architectural answer to Day 2's question |
| 4-way comparison table | N-gram co-occurrence (0.200 avg) sits between TF-IDF (0.099) and Word2Vec (0.588) on the counting-to-predicting spectrum; transformer column pending your real BERT run |
| t-SNE clustering | Word2Vec: all points collapse (real, measured). Transformer: expected to separate by sense (pending your run) |

**Key learning:** every representation method covered through Day 2 —
and even the n-gram counting method introduced here — shares one
structural trait: a word's representation is computed *once* and stored,
independent of which sentence it's being used in. Day 3's LSTM section
shows that even a model with *some* notion of sequence order (unlike
bag-of-words methods) still can't reliably use distant context, because
the gradient signal needed to learn from it decays geometrically with
distance. The fix that resolves both problems at once — Day 2's static
embedding ceiling and Day 3's LSTM decay ceiling — is the same
architectural idea: stop propagating information step-by-step through a
chain, and instead let every position attend directly to every other
position in the sequence, recomputing representations fresh each time,
regardless of distance. That's the mechanism this curriculum is headed
toward next: self-attention and the Transformer architecture.
