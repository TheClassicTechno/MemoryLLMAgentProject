# Pre-registered predictions: LongMemEval replication and future-oracle retention

Written 2026-12-08, **before any retention or selection rule was run on LongMemEval and before
the future-oracle rule was implemented**. Committed to git before the result files exist, so the
commit history fixes the order.

What had been looked at when this was written:
- LongMemEval-S (cleaned) structure only: 500 questions; 470 non-abstention questions, each with
  at least one `has_answer` turn; 174 with exactly one evidence turn, 296 with more than one;
  streams of 396–616 turns (median 491); sessions in date order in only 289 of 500 streams.
- Existing LoCoMo results (`results/naacl/locomo_stream_results.json`): recency retention rate
  4.0 / 9.0 / 18.4 / 35.7 % at K = 25 / 50 / 100 / 200.

## Study A: LongMemEval (onboarding Task 8), `neurips_experiments/longmemeval_stream_study.py`

Design, fixed in advance:
- Data: `longmemeval_s_cleaned.json` (xiaowu0162/longmemeval-cleaned, MIT license),
  SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`.
- Population: the 470 non-abstention questions. Abstention (`_abs`) questions are excluded
  because their answer is "not in the history".
- Stream: one stream per question. Its haystack sessions are sorted by date (stable sort), then
  flattened into turns rendered `"role: content"`. The question is asked after the stream.
- Evidence: the turns flagged `has_answer`.
- **Primary metric (strict):** a question counts as retained if *all* its evidence turns are in
  the buffer, and as recalled if all are in the exposed top-k set. Secondary metrics: (i) the
  same metric on the 174 single-evidence questions, for comparability with LoCoMo; (ii) *any*
  evidence turn retained/recalled.
- Retention: keep_all, recency, random, frequency. These are study.py's rules; frequency uses
  an exact re-implementation (tested equal to `study.retain`) only because the original is too
  slow on 500-turn streams. Selection: random, recency, jaccard, dense (all-mpnet-base-v2),
  oracle. Oracle exposes retained evidence turns first, then fills by recency. k = 5.
- Budgets K in {25, 50, 100, 200} turns; headline K = 50, the same as LoCoMo.
- Independent unit: the question (each has its own stream). Percentile bootstrap over
  questions, 2,000 resamples, paired for contrasts. Seed 20261208.

Predictions:
- **A1** Recall <= retention rate in every cell. This holds by construction and is checked as a
  pipeline assertion, not reported as a finding.
- **A2 (main)** At K = 50, in the paper's attribution order, the access term
  (keep_all+dense − recency+dense) is larger than the matched-access query-awareness term
  (recency+dense − recency+recency).
- **A3** Recency retention at K = 50 is below 20% on the strict metric.
- **A4** In the reverse order, the access term is exactly 0 at every K >= k. This is structural:
  a recency selector reads the last k turns whatever the buffer holds.
- **A5** Retrieval is not saturated: keep_all+dense strict recall is below 80%, and below the
  keep_all+oracle value (100%).
- **A6** The matched-access query-awareness term grows with K (as on LoCoMo).

Kill / weakening: if A2 fails, the "access dominates the mixed comparison" finding does not
transfer to LongMemEval, and the paper says so.

## Study B: future-oracle (Belady-style) retention (onboarding Task 5), `neurips_experiments/retention_ext.py`

Rule (privileged, like type-oracle): it sees every query that will be asked of the stream, and
keeps up to K items so as to maximize the number of queries whose required items are all
retained (greedy max coverage, ties broken by recency). Remaining capacity is filled by recency.

- **B1 (bound, not finding)** In streams with one or two queries (synthetic, SQuAD,
  LongMemEval), the needed items are no more than K at every budget we use, so future-oracle
  retention is 100% by construction. Headroom there is simply 100% minus the best online rule.
  It will be reported as an upper bound, not as an achievable rate.
- **B2** On LoCoMo, where about 112 questions share one buffer, future-oracle retention is
  well below 100% at small K. At K = 50 we predict 40–80%, i.e. at least 30 pp above the best
  online rule (9.2%).
- **B3** On LoCoMo, future-oracle retention is below 100% at K = 25 and reaches at least 90%
  by K = 200.
