# claim_evidence_map.md

Per `checklist.md` §7: **no number appears in the paper without a row here.**

As of the full-length expansion, all seven manuscript tables are generated directly from the JSON by
`neurips_experiments/make_tables.py`, so no table value is hand-typed and none can drift from source.

Source for every "new study" row:
`results/neurips/study_results.json`, produced by `neurips_experiments/study.py`,
seed `20260829`, N = 300 episodes × 2 questions = 600 questions per cell, K = 5,
retrieval budget k = 3, distractor density 0.3 unless stated. Per-question raw records:
`results/neurips/per_question_records.jsonl` (30,000 rows). CIs are percentile bootstrap
(2,000 resamples) **over episodes**, since the two questions in an episode share a fact stream and
are not independent.

## Rejected claims — inherited from README, NOT usable

| Candidate claim | Verdict | Why |
|---|---|---|
| Similarity = 82.5% | **REJECT** | Saved file says 76.5%; unseeded, irreproducible; and the quantity is recall, not accuracy. |
| Heuristic = 66.5% | **REJECT** | Saved file says 62.5%. |
| Frequency = 53.0% | **REJECT** | Saved file says 44.0%. |
| Recency = 48.5% | **REJECT** | Saved file says 44.0%. |
| Random = 43.0% | **REJECT** | Saved file says 45.5%; and Random ≥ Recency there, reversing the README's story. |
| "Robust across memory budgets, 76–82%" | **REJECT** | N=30/cell, each method on a different unseeded draw. |
| SQuAD 10/10 confirms generalization | **REJECT** | Not SQuAD (10 hand-written passages, `squad_validation.py:14-112`); zero-weight policy stores everything (:147); retrieval bypassed (:180); substring match (:115-132). 10/10 is guaranteed by construction. Dropped entirely, not downgraded. |
| Learned/RL policy is a contribution | **REJECT** | See `learned_policy_audit.md`. Never trained, oracle-shaped reward, feature leakage, scored 0.235 vs random 0.455. |
| Delay ablation results | **REJECT** | `delay_length` is never consumed by any code path; the ablation measures noise. Replaced by an observational delay measure (facts observed after the target). |

## Accepted claims — new study

| # | Claim in paper | Value | 95% CI | Source key | Verified |
|---|---|---:|---|---|---|
| 1 | Bounded recency retention + recency selection | 31.3% | [28.0, 34.8] | `retention_selection_matrix.informative.recency.recency` | yes |
| 2 | Bounded recency retention + query-aware selection | 46.8% | [43.2, 50.3] | `...informative.recency.jaccard` | yes |
| 3 | Unbounded retention + query-aware selection | 100.0% | [100.0, 100.0] | `...informative.keep_all.jaccard` | yes (ceiling by construction — stated as such) |
| 4 | Type-oracle retention + query-aware selection | 70.3% | [67.0, 73.3] | `...informative.type_oracle.jaccard` | yes |
| 5 | Original-style contrast (mixed cells) | +68.7 pp | [+65.2, +72.0] | `contrasts.original_style_embedding_vs_recency` | yes |
| 6 | Query-awareness effect at **matched** access | +15.5 pp | [+12.8, +18.2] | `contrasts.jaccard_vs_recency_given_recency_buffer` | yes |
| 7 | Access effect, selection held fixed | +53.2 pp | [+49.7, +56.8] | `contrasts.access_effect_on_jaccard` | yes |
| 8 | Recall = retention rate in every bounded row under informative queries | 46.8 / 46.8 / 45.8 / 70.3 | — | `...informative.*.jaccard.recall` vs `.retention_rate` | yes (exact equality) |
| 9 | Under uninformative queries the query-aware column equals the recency column | 31.3 / 31.3 / 30.8 / 30.2 / 41.2 | — | `retention_selection_matrix.uninformative.*` | yes (exact equality) |
| 10 | Lexically marking distractors alone creates a query-similarity advantage under uninformative queries | +9.8 pp (unbounded), +9.0 pp (bounded) | [+7.7,+12.2], [+7.0,+11.3] | `marking_artifact_contrast` | yes |
| 11 | Delay cliff under recency retention | 100 → 58.5 → 0.0% | — | `delay_analysis.recency.jaccard` (n = 188 / 159 / 253) | yes |
| 12 | Delay under type-oracle retention | 100 → 97.5 → 31.2% | — | `delay_analysis.type_oracle.jaccard` | yes |
| 13 | Budget sweep, recency retention + query selection | 22.7 / 31.3 / 46.8 / 100 / 100 at K=2,3,5,10,20 | — | `budget_sweep.*.recency.jaccard` | yes |
| 14 | Selection is inert when K ≤ k | equal columns at K=2,3 | — | `budget_sweep.2/3.*` | yes |
| 15 | Distractor density raises type-oracle recall | 54.0 / 70.3 / 100 / 100 at density 0.1/0.3/0.5/0.7 | — | `distractor_sweep.*.type_oracle.jaccard` | yes |
| 16 | Dense retriever = lexical retriever, informative queries | +0.00 pp | [+0.00, +0.00] | `contrasts.dense_vs_jaccard_given_keep_all`, `..._given_recency_buffer` | yes |
| 17 | Dense retriever = oracle selector, bounded retention | +0.00 pp | [+0.00, +0.00] | `contrasts.dense_vs_oracle_given_recency_buffer`, `..._given_type_oracle_buffer` | yes |
| 18 | No selection rule exceeds its retention ceiling, all 50 cells | 0 violations | — | `ceiling_check.violations` (empty) + runtime assertion in `study.py` | yes |
| 19 | Dense beats chance on uninformative queries | 42.0% vs 31.5% | — | `retention_selection_matrix.uninformative.keep_all.dense/.random` | yes |
| 20 | …because it exposes 0.0% distractors vs a 30% base rate | 0.0% / 30.0% | — | recomputed from `per_question_records.jsonl` + episode regeneration at the same seed | yes |
| 21 | 3/7 = 42.9% predicted vs 42.0% observed | arithmetic | — | derived in-paper from the 0.0% distractor share; labelled as such | yes |
| 22 | No-memory answer accuracy is 0.0% | 0.0% | — | `llm_answer_study.json` `conditions.no_memory.answer_accuracy` | yes |
| 23 | Bounded agent (K=5, query sel.): recall 47.3%, answer acc 36.3% | 47.3 / 36.3 | — | `conditions.bounded_query.recall` / `.answer_accuracy` | yes |
| 24 | Full context 73.7% vs required fact alone 74.7% (9 distractors cost 1.0 pp) | 73.7 / 74.7 | — | `conditions.full_context` / `.oracle_fact.answer_accuracy` | yes |
| 25 | Accuracy given the fact reached the model spans 70.7–74.7% | 70.7–74.7 | — | `conditions.*.acc_given_fact_present` | yes |
| 26 | Bounded agent's 63.7% failure = 52.7 pp memory + 12.7 pp answering | arithmetic | — | derived from rows 23/25; stated as a decomposition, not a measurement | yes |

| 27 | All 319 bounded-agent failures are evictions; 0 displacement, 0 similarity confusion | 319 / 0 / 0 | — | `results/error_cases.json` `counts.recency_retention_query_selection` | yes |
| 28 | Query-independent selection adds 93 displacement failures on the same streams | 93 | — | `counts.recency_retention_recency_selection.F2_displacement` | yes |
| 29 | LLM condition: 158 fact-absent, 38 present-but-wrong of 300 | 158 / 38 | — | `counts.llm_bounded_query` (cross-checks the 12.7 pp answering term) | yes |
| 30 | SQuAD grid, all 25 cells respect the retention ceiling | 0 violations | — | `squad_stream_results.json` `ceiling_check` | yes |
| 31 | SQuAD: dense beats Jaccard | +6.0 / +1.7 pp | [+3.0,+9.3] / [+0.3,+3.3] | `squad_stream_results.json` `contrasts.dense_vs_jaccard_*` | yes |
| 32 | SQuAD: dense still equals oracle under a bounded buffer | +0.0 pp | [+0.0,+0.0] | `contrasts.dense_vs_oracle_given_recency_buffer` | yes |

## Wording constraints carried into the manuscript

- The metric is **required-fact recall**, never "accuracy".
- The method is **Jaccard / query-similarity**, never "embedding" or "semantic".
- The distractor filter is **type-oracle** (privileged), never "heuristic" as if implementable.
- Claim 3's 100% is a **construction ceiling**, stated explicitly, not a performance result.
- No claim of long-term memory; the setting is single-episode bounded streaming.
- No significance language beyond the reported bootstrap intervals.
- "Dense"/"embedding"/"semantic" apply **only** to the MPNet selection rule, which genuinely uses
  learned vectors. They are never applied to the Jaccard rule or to anything in the original repo.
- The dense-vs-lexical result is a **null**: it is reported as evidence for selection-independence,
  never as "dense retrieval does not work".

## Language-model check provenance

Model: `google/flan-t5-large`, loaded offline from the local HF cache, greedy decoding
(`do_sample=False, num_beams=1`, `max_new_tokens=8`) so the run is deterministic. 150 episodes from
the **same seeded set** as the main grid (300 queries per condition), scored by normalized exact match
(lowercase, strip punctuation and articles). Script: `neurips_experiments/llm_answer_study.py`;
outputs `results/neurips/llm_answer_study.json` and `llm_answer_records.jsonl` (1,500 rows, one per
query per condition, each with prompt condition, gold, prediction, correctness and whether the
required fact was present). The model is an **object of study**, not an analysis tool.

## Dense retriever provenance

Model: `sentence-transformers/all-mpnet-base-v2`, 768-d, L2-normalized, loaded offline from the local
HF cache. Because the environment's slot/value vocabularies are closed, all 353 realizable strings are
enumerated and encoded once by `neurips_experiments/embed_cache.py` into
`results/neurips/embeddings.npz` (+ `embeddings_meta.json`). Selection is then a cached lookup and a
dot product, so the rule is exactly deterministic and `study.py` needs only numpy. If the cache is
absent, `study.py` drops the dense rule rather than silently substituting another.
