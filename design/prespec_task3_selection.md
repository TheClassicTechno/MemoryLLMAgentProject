# Pre-specification: stronger selection rules (Task 3)

Status: written before any grid was run with the new rules. No recall number for `bm25`
or `dense_rerank` has been computed on any pre-specified cell, on any dataset. The two
sections marked TODO are for Nick to fill in before the grids are run.

Code frozen at: branch `task3-bm25-crossencoder`, commits `74c8e53` (bm25), `95c1c1d`
(dense_rerank) and `e223161` (cache loading). Written 2026-12-03.

## 1. Question

The paper's claim is that under a bounded memory, required-fact recall cannot exceed the
retention rate, whatever the query-time selector. Two selectors a reviewer will ask about
were not tested: BM25 (the paper cites it but its lexical rule is Jaccard overlap) and a
cross-encoder reranker (listed under Limitations).

1. Does the retention ceiling hold for these two selectors in every cell? This holds by
   construction (a selector can only return retained items), so it is a check on the
   pipeline, not a finding.
2. How close does each selector get to the oracle selector, which returns the required
   fact whenever it was retained?

Where there is room to move, from the committed results for the existing dense rule:

| Existing cell (committed) | dense recall | oracle recall (= retention rate) |
|---|---|---|
| Synthetic, recency retention, K = 5 | 46.8% | 46.8% |
| Synthetic, keep_all | 100% | 100% |
| SQuAD, recency retention, K = 5 | 53.3% | 53.3% |
| SQuAD, keep_all | 97.7% | 100% |
| LoCoMo, recency retention, K = 50 | 7.1% | 9.0% |
| LoCoMo, keep_all | 51.2% | 100% |

On the synthetic data and SQuAD the dense rule already sits at or next to the ceiling, so
a new selector can only match it or fall short there. The cells that can show a real
difference between selectors are on LoCoMo, above all under keep_all.

Out of scope: any change to retention rules, the LLM-reader experiments, the
compressed-memory (observation) section of the LoCoMo script, and the LoCoMo judge audit.

## 2. What is being added

Two selection rules in `study.select()`. Nothing else in the method changes: the
retention rules, the episode construction, the metric and the bootstrap are untouched.

| Rule | What the code does |
|---|---|
| `bm25` | Okapi BM25, `rank_bm25` 0.2.2 `BM25Okapi`, k1 = 1.5, b = 0.75, epsilon = 0.25. Document frequencies and average length are computed over the retained candidates only. Tokens are the same lowercase alphanumeric runs the Jaccard rule uses, kept as a list (with repeats) because BM25 scores term frequency. Ties go to the most recent item. |
| `dense_rerank` | The existing dense rule (all-mpnet-base-v2 cosine) picks its top 20 retained items; `cross-encoder/ms-marco-MiniLM-L-6-v2`, pinned to Hub commit `233902d25c440f23af6f7d6e94d2946bac0bee0a`, scores each (query, item) pair; the 20 are reordered by that score alone and the top k are returned. Ties go to the most recent item. |

Fixed choices, made before running and not to be tuned afterwards:

- Rerank pool size 20 (`study.RERANK_CANDIDATES`), the same for every dataset and budget.
  The retrieval budget is 3 (synthetic, SQuAD) or 5 (LoCoMo), so the pool is 4 to 7 times
  the number of items returned.
- Cross-encoder score: the raw relevance logit, float32, computed on CPU, batch size 64,
  maximum length 512 tokens.
- BM25 parameters: the library defaults, passed explicitly.

Things to keep in mind when reading the results:

- On the synthetic data and SQuAD no buffer holds more than 20 items, so the dense stage
  removes nothing and `dense_rerank` is a pure cross-encoder ranking of the buffer. Only
  on LoCoMo (buffers of 25 to 689 turns) does the first stage matter.
- `dense_rerank` has a second cap besides retention: it cannot return an item the dense
  rule ranked below 20th. See the pool-recall diagnostic in section 5.
- The cross-encoder was trained on MS MARCO (web search queries and passages). LoCoMo
  items are dialogue turns rendered `Speaker: text`. A gap on LoCoMo is evidence about
  this model on this text, not about cross-encoders in general.
- `rank_bm25` replaces the negative IDF of a term found in more than half the candidates
  by a small floor. With IDF computed over a buffer of 5 to 20 items, an ordinary word
  can be rare and carry weight. This is what BM25 over a small candidate set does; it is
  one reason BM25 here is not interchangeable with BM25 over a large corpus.

## 3. Datasets and seeds

Unchanged from the committed runs.

| | Synthetic (`study.py`) | SQuAD (`squad_stream_study.py`) | LoCoMo (`locomo_stream_study.py`) |
|---|---|---|---|
| Data | generator, 10 facts per episode, 2 questions | SQuAD v1.1 dev, 10 sentences per episode, 1 question | `locomo10.json`, 10 conversations, categories 1-4 with exactly one resolvable evidence turn |
| Size | 300 episodes, 600 questions | 300 questions | 1,122 questions, 5,882 turns |
| Seed | 20260829 | 20260829 | 20261012 |
| Memory budget K | 5; sweep 2, 3, 5, 10, 20 | 5 | 25, 50, 100, 200; headline 50 |
| Retrieval budget k | 3 | 3 | 5 |
| Retention rules | keep_all, recency, random, frequency, type_oracle | same five | keep_all, recency, random, frequency |

Every cell draws its random numbers from its own generator seeded with the script's
seed, so adding columns does not shift the random stream of any existing cell.

LoCoMo is not a fresh test set: its existing cells were inspected while the paper was
written. The new columns are new measurements on data we have already looked at.

## 4. New columns

`bm25` and `dense_rerank` are added wherever a script loops over its list of selection
rules. The existing columns (random, recency, jaccard, dense, oracle) stay.

| Script | Where the two columns appear | New cells |
|---|---|---|
| Synthetic | retention x selection matrix under both query conditions (5 x 2 x 2); budget sweep (5 budgets x 5 x 2); distractor-density sweep (4 x 5 x 2); delay analysis (derived from the matrix, no extra runs) | 110 |
| SQuAD | retention x selection matrix (5 x 2) | 10 |
| LoCoMo | budget x retention x selection grid (4 x 4 x 2) | 32 |

Not extended: the synthetic distractor-marking experiment (its selection list is fixed to
recency, jaccard, oracle and it answers a different question) and the LoCoMo
compressed-memory section.

New paired contrasts, on each dataset (on LoCoMo at every K):

- `bm25` minus `jaccard` (the two lexical rules), given keep_all and given the recency
  buffer;
- `dense_rerank` minus `dense` (what the reranker adds to its own first stage), given
  keep_all and given the recency buffer;
- oracle minus each selector (the gap to oracle, section 5), for every retention rule.

Also recorded in each output file: the rule settings in section 2, the cross-encoder
revision, the all-mpnet-base-v2 revision actually loaded (the existing scripts do not pin
it; the Hub's current commit is `e8c3b32edf5434bc2275fc9bab85f82640a19130`), and library
versions.

## 5. Statistics

**Primary metric: required-fact recall.** The fraction of questions whose required item
is among the k selected items. The required item is the required fact (synthetic), the
answer-bearing sentence (SQuAD) or the evidence turn (LoCoMo). This is recall of one
item per question; it is not answer accuracy, and no model reads the selected items.

**Retention ceiling check.** For every cell, old and new, recall must be at most the
retention rate (the fraction of questions whose required item survived retention). Each
script already asserts this. A violation means a bug; the run stops and nothing is
interpreted.

**Gap to oracle, per selector (LoCoMo).** For selector s, budget K and retention rule r:

    gap(s, K, r) = recall(oracle, K, r) - recall(s, K, r)

in percentage points. The oracle selector's recall equals the retention rate, so the gap
is the retained evidence that s fails to surface. It is reported for all six non-oracle
selectors (random, recency, jaccard, bm25, dense, dense_rerank), at every K, for every
retention rule, with a paired bootstrap interval. Two cells are named in advance as the
ones to quote:

- recency retention at K = 50, the paper's pre-specified headline budget;
- keep_all, where retention is 100% and the gap is the whole shortfall of the selector.

The same gap is computed on the synthetic data and SQuAD for completeness.

**Pool-recall diagnostic (LoCoMo, `dense_rerank` only).** The fraction of questions whose
evidence turn is inside the dense top 20. It splits the reranker's gap into a part lost
before the cross-encoder sees anything (retention minus pool recall) and a part lost in
reranking (pool recall minus recall). It is a description, not a test.

**Pipeline sanity checks** (expected by construction; a failure means a bug):

- every existing cell reproduces the committed number exactly (section 7);
- under uninformative synthetic queries, every fact gets the same BM25 score, so the
  `bm25` cells must equal the `recency` selection cells exactly, as the committed
  `jaccard` cells already do (checked on a throwaway seed by comparing selected ids
  only);
- `oracle` recall equals the retention rate in every cell.

**No best-of claims.** Many contrasts are computed: 4 selector-versus-selector contrasts
and up to 30 gaps on each of the synthetic data and SQuAD, and 4 plus 24 at each of four
budgets on LoCoMo. The two named LoCoMo cells are the headline; everything else is
reported in full as a table, and no selector is described as "the best" on the strength
of one cell.

## 6. Bootstrap unit

| Dataset | Independent unit | Why | Procedure |
|---|---|---|---|
| Synthetic | episode (300) | the two questions of an episode share one stream and one buffer | `study.bootstrap_ci` and `study.paired_bootstrap_diff`: percentile, 2,000 resamples of episodes, seed 12345 |
| SQuAD | question (300) | one question per episode, each with its own stream | the same two functions; the episode is the question |
| LoCoMo | conversation (10) | all questions of a conversation share one stream and one buffer | `boot_ci` and `paired_diff` in `locomo_stream_study.py`: percentile, 2,000 resamples of conversations, seeds 1 and 2 |

All contrasts are paired: the two selectors are scored on the same questions and the
same resampled units. With 10 conversations the LoCoMo intervals are coarse, and SQuAD
questions that come from the same article are treated as independent, as in the
committed analysis.

## 7. Reproduction rule for existing cells

Each script is rerun with the two columns added. Before any new number is read, every
value in the committed result file (recall, interval, retention rate, contrast) is
compared with the rerun by exact equality:

- `results/neurips/study_results.json` and `results/neurips/per_question_records.jsonl`
- `results/neurips/squad_stream_results.json`
- `results/naacl/locomo_stream_results.json` (the script refuses to overwrite it; the
  rerun is written to a new file and the committed file stays as it is)

If any old number moves, the run stops and Nick is told; nothing new is interpreted.

Known risk: the SQuAD and LoCoMo scripts recompute the dense vectors on the machine that
runs them, and the committed numbers came from a different machine. On this laptop the
353 synthetic strings encode to vectors identical to the committed
`results/neurips/embeddings.npz` (maximum absolute difference 0.0), which is encouraging
but is not a guarantee for the other two datasets.

## 8. Prediction

Committed separately, before any grid was run: see
`neurips_experiments/PREDICTIONS_2026-12.md`, section "Task 3: BM25 and dense +
cross-encoder selection".

## 9. What would change our conclusion (written 2026-12-11, after seeing the results)

Our reading is that better selection narrows the recall gap but does not close it, and that on LoCoMo most of the remaining gap comes from the first dense step never putting the evidence in its top 20.
- If reranking a much larger candidate pool (e.g. top 100) closed most of the remaining gap, the bottleneck would be candidate-pool size rather than selection itself.
- If a different cross-encoder gave a much smaller gain on LoCoMo with all turns kept, the +12.9 pp result would be specific to this model.
- If BM25 beat dense consistently on another long-conversation dataset (e.g. LongMemEval), the BM25-vs-dense ordering we report for limited memory would not generalize.

## 10. Time on this laptop

Apple M3, 8 cores, 8 GB, Python 3.9.6. These are estimates built from measured
component costs, not from a full run: no grid has been run, and the timing script
computed no retention or recall figure. Measured on 2026-12-03:

| Component | Measured |
|---|---|
| all-mpnet-base-v2 encoding (existing dense rule; runs on the GPU via MPS) | about 135 to 160 texts per second |
| cross-encoder scoring (CPU) | about 200 pairs per second; 3,000 SQuAD pairs in 13.6 s |
| `bm25`, one call | 0.05 ms on 10 synthetic facts; 0.5 to 1.8 ms on 50 to 200 LoCoMo turns; 6 ms on a full 689-turn conversation |
| `dense_rerank`, one call with cached scores | 0.03 ms on 10 synthetic facts |
| one bootstrap interval, 300 episodes | 0.08 s |

| Grid | Existing columns only | With the two new columns | What dominates |
|---|---|---|---|
| Synthetic | about 30 to 40 s | about 1 minute | bootstrap resampling. The cross-encoder scores are already cached in `results/neurips/rerank_scores.npz` (12 s to rebuild). |
| SQuAD | about 1 minute | about 1.5 minutes | encoding 2,891 sentences and questions (about 22 s), then scoring 3,000 pairs with the cross-encoder (about 14 s) |
| LoCoMo | about 3 to 4 minutes | about 10 to 30 minutes | cross-encoder scoring |

The LoCoMo range is wide because the number of pairs to score is not known until the
dense rule has been run: each of 1,122 questions needs the top 20 of up to 13 different
buffers (keep_all, plus recency, random and frequency at four budgets). If no two
buffers shared a candidate that would be 291,720 pairs, about 25 minutes; the buffers
overlap heavily, so the real figure should be well under that. The floor, if every
buffer gave the same 20, is 22,440 pairs, about 2 minutes. Encoding the 9,542 LoCoMo
texts takes about 1 minute and BM25 adds under 1 minute.

Nothing here needs a GPU job or an API key. The first run also downloads nothing new:
both models are now in the local Hugging Face cache.
