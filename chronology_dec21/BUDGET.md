# How many turns should an agent keep and show?

This exploratory replay underlies Figure 4. Each entry counts questions for which
**all** annotated evidence survived storage or reached the display. Divide by 470
for complete recall. K caps the number of latest turns stored, and k caps the number
displayed. Histories shorter than K keep every available turn.

| K | Mean stored | Retained | Dense k=5 | Dense k=10 | BM25 k=5 | BM25 k=10 |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 5.0 | 1 | 1 | 1 | 1 | 1 |
| 10 | 10.0 | 4 | 3 | 4 | 3 | 4 |
| 25 | 24.9 | 17 | 11 | 15 | 12 | 14 |
| 50 | 49.7 | 30 | 20 | 26 | 23 | 25 |
| 100 | 98.8 | 67 | 39 | 52 | 48 | 51 |
| 200 | 195.7 | 135 | 75 | 93 | 90 | 102 |
| 300 | 290.0 | 209 | 100 | 126 | 133 | 154 |
| 400 | 381.3 | 310 | 121 | 163 | 188 | 225 |
| 500 | 456.4 | 426 | 150 | 209 | 242 | 294 |
| Full | 464.2 | 430 | 151 | 211 | 242 | 296 |

At 50 turns the store alone rules out 440 complete hits. At 400, 310 complete sets
survive, but only 307 can fit five slots. A larger display now helps even with
unchanged storage. At 500 and full access BM25 returns the same total at five slots,
yet two questions gain complete evidence and two lose it.

The 400-turn contrast was selected after viewing the curves. With ten slots at 400
instead of five at full access, dense retrieval gains 45 hits and loses 33. BM25 gains
40 and loses 57. We repeated the comparison on 100 greedy session-disjoint subsets
of the 430 eligible histories, following [the earlier audit](README.md). The sign
changes for both selectors. These overlapping samples measure sensitivity to order
and composition. They cannot establish an optimal budget. The comparison changes
two resources with different costs. No token, latency or answer-quality claim follows.

## Replay

Use the original cleaned dataset and frozen MPNet cache as described in [the
chronology instructions](README.md). The replay verifies the dataset and float
array digests. It ranks after excluding sessions later than the question and keeps
all original labels in the denominator. An incomplete store necessarily misses, so
the implementation skips ranking in that case. The source order and newest-first
ties follow the original replay. BM25 recomputes corpus statistics at each cap.
The MPNet scores are fixed across nested stores. No model calls or raw text exports
are needed. Use the repository environment with matplotlib for plotting.

```sh
python chronology_dec21/budget.py data/longmemeval > /tmp/budget-replay.json
cmp /tmp/budget-replay.json chronology_dec21/budget.json
python -m unittest discover -s chronology_dec21
python chronology_dec21/plot_budget.py
python review_dec25/build_papers.py
```

In [budget.json](budget.json), turns sums actual occupancy across questions, fits5
counts retained sets small enough for five slots, and transitions compare per-question
hits. The subset arrays follow K in the table order. Full-history and 50-turn results
are checked against the pre-existing timestamp-filtered study.

## Design context

[LongMemEval](https://arxiv.org/abs/2410.10813) separates indexing, retrieval and
reading. [CoRA-Bench](https://arxiv.org/abs/2611.10238) compares selectors under
token limits. [EMBER](https://arxiv.org/abs/2606.05894) distinguishes retained
from delivered evidence. Here we vary the two turn limits separately and count
both gains and losses on the same questions, including questions that lose
evidence when the searchable history grows.
