# Claim–evidence addendum for the NAACL version

Rows 1–32 of `NEURIPS/claim_evidence_map.md` carry over unchanged (every table value was copied
mechanically and re-verified: 207/207 identical). This file covers only what is new or corrected.

## New claims
| # | Claim in paper | Value | Source | Verified |
|---|---|---|---|---|
| N1 | Qwen3.5-9B answer accuracy by condition | 0.0 / 33.3 / 49.7 / 100.0 / 84.0 | `results/naacl/llm_answer_study_qwen3.5_9b.json` `conditions.*.answer_accuracy` | yes |
| N2 | Qwen acc given fact present | 98.9 / 98.6 / 100.0 / 84.0 | same, `acc_given_fact_present` | yes |
| N3 | FLAN acc\|present over bounded+full conditions | 70.7–73.7 | `results/neurips/llm_answer_study.json` | yes |
| N4 | Readers saw identical contexts (same recall per condition) | assert | `make_naacl_llm_table.py` assertion | yes |
| N5 | Absent-but-correct: 9 (Qwen) / 5 (FLAN), all because the gold value appears in another retained fact | 9/9, 5/5 | recomputed from `llm_answer_records_*.jsonl` + episode regeneration at seed 20260829 | yes |
| N6 | All 48 Qwen single-fact errors are event facts and formatting failures: 34 restate the fact, 14 return only the subject, 0 name a wrong value | 48/48 event; 34/14/0 | `llm_answer_records_qwen3.5_9b.jsonl`, `oracle_fact`, gold ∈ `VALUE_POOLS['event']` | yes |
| N7 | Post-hoc contains-gold scoring: Qwen single-fact 95.3; bounded Qwen cells move ≤0.7 pp (33.3→34.0, 49.7→50.0) | 95.3 / 0.7 | same records; **labelled post hoc in the paper** | yes |
| N8 | Bounded agent (query sel.) failures: FLAN 153 absent-wrong + 38 present-wrong = 191; Qwen 149 + 2 = 151 | counts | `make_naacl_llm_table.py` `failure_split` output | yes |
| N9 | SQuAD access effect on dense +44.3 [+38.3,+50.3]; query awareness at matched access +20.3 [+15.7,+25.0] | | `squad_stream_results.json` `contrasts.access_effect_on_dense`, `.jaccard_vs_recency_given_recency_buffer` | yes |
| N10 | Ceiling check covers 50 cells (both query types), 0 violations | | `study_results.json` `ceiling_check` | yes |
| N11 | Paired contrasts resample shared episodes jointly | | `study.py:426 paired_bootstrap_diff` | yes |

Qwen run provenance: `neurips_experiments/llm_answer_study_ollama.py qwen3.5:9b`, Ollama `/api/chat`,
9.7B params, Q4_K_M, temperature 0, seed 20260829, think=false, num_predict=32, first non-empty line
scored. System prompt and line rule fixed before any result was inspected (smoke test of 3 prompts only).

## Correction to the NeurIPS/arXiv text
The arXiv/PALM paper wrote: "The bounded agent's 63.7% failure rate splits into 52.7 pp where the fact
never arrived and 12.7 pp where it arrived and the model erred anyway: five in six failures are memory
failures." 52.7 + 12.7 = 65.4 ≠ 63.7, because 52.7 pp (158/300) includes 5 absent-but-correct queries.
Correct: 153/300 = 51.0 pp + 38/300 = 12.7 pp = 63.7 pp; 153/191 = 80% ("four in five"). The NAACL
text reports the counts (153 of 191) directly. **The arXiv version still contains the wrong
sentence; consider an arXiv v2.**


## LoCoMo (NAACL revision 2026-10-12, Section 5.1, Table 4)
Source: `results/naacl/locomo_stream_results.json`, produced by `neurips_experiments/locomo_stream_study.py` (seed 20261012; data `data/locomo/locomo10.json`, sha256 79fa87e9…98ff4). Predictions and the K=50 headline budget were written before the run in `idss-backend/NAACL/cross_paper_plan.md` (E2/E3).

| # | Claim | Value | JSON field |
|---|---|---|---|
| L1 | 10 conversations, 369–689 turns, 1,122 questions, 5 dropped | as stated | `config.turns_per_conversation`, `n_questions`, `n_dropped_malformed_evidence` |
| L2 | Ceiling holds in all 80 cells | 0 violations | `ceiling_check` |
| L3 | K=50 mixed +51.0 [+46.3,+56.3]; access +44.0 [+39.4,+49.3]; query +7.0 [+5.5,+8.4] | | `contrasts.50.*` |
| L4 | K=200 access +27.8, query +23.2 | | `contrasts.200.*` |
| L5 | Table 4 raw retention / dense recall per K | 4.0/2.9, 9.0/7.1, 18.4/12.8, 35.7/23.4 | `grid.K.recency.{oracle.retention, dense.recall}` |
| L6 | Unbounded dense 51.2 [46.4,56.4]; dense − lexical +26.6 [+20.9,+32.5] | | `grid.*.keep_all.dense`, `contrasts.*.dense_vs_jaccard_keep_all` |
| L7 | K=50 dense 1.9 pp below oracle [1.2,2.6] | −1.9 [−2.6,−1.2] | `contrasts.50.dense_vs_oracle_recency` |
| L8 | Observations cite 81.7% [79.3,84.4] of evidence turns ("loses 18%") | 0.817 | `compressed.keep_all_evidence_coverage` |
| L9 | Matched-token observation retention 26.1 vs raw 9.0 at K=50; dense +15.3 [+12.3,+18.4] | | `compressed.50.oracle.retention`, `compressed.50.obs_minus_raw_dense` |
| L10 | Table 4 observation rows; unbounded obs dense 61.1 | | `compressed.K.{oracle.retention,dense.recall}`, `compressed.keep_all_dense` |


## LoCoMo provenance validation (round 2, Section 5.1)
Sources:
- `results/naacl/locomo_provenance_validation.json` (`neurips_experiments/locomo_provenance_validation.py`)
- `results/naacl/locomo_provenance_budget.json` (`neurips_experiments/locomo_provenance_budget.py`)

Judge: gemini-2.5-flash-lite, temperature 0, blinded to citation; 1,121 of 1,122 judged (1 failed call).

| # | Claim | Value | JSON field |
|---|---|---|---|
| P1 | Judge-based coverage 74.3% [69.9, 77.7] | 0.743 | `coverage.judge_answer_conveyed_by_session_obs` |
| P2 | Judge credits a citing observation for 75.4% [70.8, 79.4] of cited questions | 0.754 | `cited_group.judge_selects_a_citing_obs` |
| P3 | Answer found in a non-citing observation for 50.7% [44.9, 56.3] of uncited questions (predicted < 30%; weakening criterion met) | 0.507 | `uncited_group.judge_selects_any_obs` |
| P4 | Judge-rule matched-budget retention at K=50: 23.9 [20.1, 27.9]; 78 observations vs. 50 turns | | `by_k.50.obs_retention_judge`, `mean_items_obs` |
| P5 | Abstract "74–82% of needed information" | judge 74.3 / citation 81.7 | P1 and L8 |
| P6 | Misses are mostly date questions lacking an absolute date | inspection of `examples_cited_but_not_judged` | qualitative |

## Round 3 (2026-10-12, third review)
P5 is **superseded**. The abstract no longer says "74–82% of needed information".

| ID | Claim in paper | Value | Source (results/naacl/…) |
|---|---|---|---|
| R1 | 1,121 judged: one malformed judge response (conversation 4, qi 54); counting it either way gives 74.2 / 74.3% | 0.7424 / 0.7433 | `locomo_judge_audit.json` → `excluded_question` |
| R2 | Audit agreement with the judge 76.9% [63.3, 89.9]; with citation 58.1% [44.3, 71.1] | | `locomo_judge_audit.json` → `weighted` |
| R3 | Judge precision 0.70, recall 0.98; citation precision 0.57 | | `weighted.judge_precision`, `judge_recall`, `citation_precision` |
| R4 | Audited coverage 52.9% [39.4, 65.6]; 64.0% if partial answers count (abstract: 53%, CI 39–66%) | | `weighted.coverage_annotator`, `sensitivity` |
| R5 | Non-temporal questions: 61% audited vs. 85% judge (**post hoc**) | 0.613 / 0.847 | `locomo_judge_audit.json` → `post_hoc_by_temporal` (category 2 = temporal; added after scoring) |
| R6 | The obs > raw ordering would reverse only below 35% credited-observation precision | 9.0 / 26.1 = 0.345 | arithmetic on Table 4 |
| R7 | Access > query in 10/10 conversations and 10/10 LOCO folds; access 42.3–45.2, query 6.5–7.4 pp | | `locomo_per_conversation.json` → `summary` |
| R8 | Obs > raw at matched budget in 10/10 conversations | | `summary.n_conversations_obs_gt_raw` |
| R9 | Per-conversation table (appendix) | | `locomo_per_conversation.json` → `per_conversation` (regression check passed) |

Annotator: Claude Opus 5.5. These are model labels, not human labels. The annotator was blinded per item, but it knew the hypotheses.
Predictions, before scoring:

| Prediction | Result |
|---|---|
| Agreement strata ≥ 80% | Failed for cited & judge-yes (70%); held for uncited & judge-no (100%) |
| Disagreement strata ≥ 50% agree with the judge | Held: 95% and 70% |
| Coverage within ±8 pp of 74.3% | **Failed** |
| Kill (weighted agreement < 70%) | Not met (76.9%), but the CI includes values below 70% |
