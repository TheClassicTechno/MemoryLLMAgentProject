# December 27 experiments and review

The 12-page December 26 Stanford Agentic Reviewer report leans weak accept. It is automated feedback on the ACL draft at f1a550c. No conference has decided on this submission.

## Date study preparation and related work

1. Keep the checked answer key. We independently reproduced 118 cases and 42 incomplete programmatic drafts. Amendment 3 also records alternative wording on 24 text entries. These are not necessarily 24 additional questions. One author reported checking all 118. The completed key was unavailable for independent verification. Check that each variant preserves the exact event, direction, entity, unit and specificity. Reject broad aliases that could match both choices. Do not use model outputs to refine the key.
2. Claude may draft the event sheet if the project's dataset permissions and approved processing environment allow it. Otherwise work locally by hand. Add the assistance to the method record before running. The first reviewer should verify each event against the full original chat and retain the source session, turn and derivation in a separate private log. Keep the existing CSV schema. Use one row per necessary event, repeat IDs when needed, and use “none” only when a date is unnecessary. Resolve relative expressions from the speaker's session, distinguish event time from mention time, and flag contradictions or later support rather than silently repairing them. A draft from the same model is not an independent check.
3. Amendment 4 at 8f7b219 improves mixed-half parsing and uncertain order answers. All 89 date tests passed. Additional probes found false positives. For a five-week key, “5 1/4 weeks” and “-5 weeks” earned credit. “Hard to tell. Zither” earned credit when zither was the correct choice. The proposed_scoring.patch adds conservative routing to human review and regression cases, including a Unicode fraction lost during variant normalization. The patched suite passed 90 tests in a separate checkout. This patch is a proposal. It does not catch every paraphrase. Review the extension with the authors, record a dated amendment if adopted, rerun tests and freeze the code before generating answers.
4. [EMBER](https://arxiv.org/abs/2606.05894) is close prior work and now cited. Its retained source-token budget and evidence capsules differ from the fixed-turn selector comparison. [LRE](https://arxiv.org/abs/2606.20954) is a relevant learned eviction baseline. Existing scores do not compare methods on the same task and budget.
5. [ARR](https://aclrollingreview.org/cfp) asks for third-person references to prior work. The paper now attributes the prior benchmark to Huang and explicitly describes what is new. Retain the citation, declare the preprint accurately, avoid “our earlier version,” and keep public repository links, author metadata and identifiable archives out of the blind submission. An existing public preprint can still make authors discoverable.

## Before and after the date experiment

- The first reviewer should privately supply the final key, event sheet, source log, flagged cases and AI assistance record. They should review the proposed tests and check for alias collisions. Keep all answers hidden from key preparation.
- The second reviewer should independently derive the 118 decisions and event dates from the original material before comparing with the authors. Record disagreements and resolutions. Freeze both files with hashes and the accepted scoring revision. The command below checks structure and inputs only. Run the full study only after both checks. Neither the completed files nor the model runs are part of this review.
- Both should independently classify errors before reconciling them. Preserve the original primary cohort of 118, the 78-question timing sensitivity, the separate 117-question count sensitivity and the nine excluded pilot cases. Retain the prespecified grouping for uncertainty. Keep the date experiment separate from the 470-question retrieval analysis.

~~~sh
python -m unittest discover -s tests -p 'test_longmemeval_dates*.py'
python neurips_experiments/longmemeval_dates_run.py check --set full
~~~

## Reviewer response by topic

| Review pages | Action and remaining work |
|---|---|
| 4, 6–7 | The abstract and results lead with timestamp filtering and retain the original comparison. This is explicitly post hoc. The new appendix gives the complete-set and mean-turn results on the same 470 histories, the feasible denominators, the five evidence stages and the changing composition across 100 subsets. A missing turn does not prove lost meaning. |
| 4–5 | The scope paragraph limits claims about short streams, distractors, queries after ingestion and ten LoCoMo conversations. Semantically difficult distractors, interleaved questions and noisy writes require a new study. |
| 5 | Table 4 now says selectors tie within a store. The per-conversation column is dense recall. The caption and prose distinguish it from pre-retrieval coverage and the separate MPNet token cap. The pooled dense difference is 172/1,122 or 15.3 points, computed before rounding. |
| 6–7 | All four dense/recency cells and the 27.9-point interaction appear in the results. Shapley averaging is conventional. The greedy oracle has an explicit scope. The new appendix explains prefix scoring and why an exact session-disjoint split cannot retain all supplied histories. |
| 7–8 | The reader result compares pipelines. The two conditional rates describe different questions. The bounded compression audit remains separate from automatic coverage and the earlier unbounded audit. |
| 8–9 | The paper distinguishes EMBER, LRE and the prior preprint. Stage-oriented papers use different observables. Avoid unsupported novelty claims. TraceRetain, SmartSearch, MemTrace and the unnamed fusion study are leads for future experiments. No results imported or citations inferred from ambiguous titles. |
| 9 | The records include per-question support size, availability, oldest support age, held count and top-five hits by selector. Report memory and display tokens, metadata, index space and timing separately before making deployment claims. Future stale-fact evaluation should test deletion, historical and current-state requests separately. |

## Answers to the three reviewer questions

1. In the order recency, BM25, dense and reciprocal rank fusion, complete hits were 1/23/20/24 with the latest 50 turns and 1/242/151/208 with full time-valid history. Mean turn recall was 0.21/10.93/9.15/11.18% and 0.21/62.50/46.07/59.12%, respectively. The 100 subsets retained 54–68 histories, including 17–33 single-turn sets. The median age of the oldest marked session ranged from 4.64 to 10.41 days. See matched.json for every order.
2. The chronological replay is complete. Dense retrieval gained 5.67 token F1 points and 3.48 normalized exact-match points over recency. See [the protocol](paired_protocol.md), [all five results](reader_results.json) and [the submission checks](submission_check.md). These automatic measures leave the earlier 4.9-point judged accuracy question open. The blinded sample consists of 80 disagreements out of 780 different replies. It is separate from the 80 matched context pairs and the two missing API labels.
3. Unknown. All 94 test histories share at least one exact session with training. This does not establish answer leakage. All 470 histories are connected, and the 430 eligible histories remain connected after truncation. A session-grouped split of the original corpus cannot answer the question. Build a new split by assigning source sessions before constructing histories, document exclusions and retune only on validation. Nick can implement a streaming LRE-style baseline with declared features and labels. Juli should compare against the frozen logistic scorer and simple baselines using identical streams and budgets. Label an adaptation as such.

## Reproduction

Run from the project root. The first command requires the pinned source and MPNet cache. The second uses committed records and tables. The public manuscript checker requires compiled ACL auxiliary files.

~~~sh
python chronology_dec21/matched.py | cmp - chronology_dec21/matched.json
python review_dec27/check.py
python review_dec25/build_papers.py
python review_dec25/verify_paper.py --public
~~~

## Chronological replay audit

The five conditions yielded 5,610 records. We verified the order, question, prompt hash, selector exposure, support indicator and common input ceiling per record. The 5,570 unique prompts comprised 4,436 new local generations and 1,134 previously evaluated prompts with the same ordered inputs and model configuration. Seven new outputs reached the 32-token limit. The largest measured prompt was 465 tokens, so the 1,952-token ceiling never bound. Common chronology does not equalize length. The results are descriptive and depend on ten conversations.

| Input | Marked hits | Median input tokens | Token F1 | Normalized exact match |
|---|---:|---:|---:|---:|
| Recency | 2 | 281 | 2.25 | 0.62 |
| BM25 | 67 | 309 | 6.66 | 2.94 |
| Dense | 80 | 301 | 7.92 | 4.10 |
| Fusion | 75 | 305 | 7.72 | 3.83 |
| Annotated turn alone | 1,122 | 122 | 59.59 | 36.36 |

The two scores use a 0–100 scale. Dense minus recency was 5.67 F1 points [4.68, 6.56] and 3.48 normalized exact-match points [2.36, 4.50]. The privileged control receives an annotated answer turn even when it was absent from memory. No human decisions enter these results.

Use python review_dec27/verify_reader.py to check the printed follow-up numbers. The selected-results archive contains code and aggregates. Rebuild it with python review_dec27/pack.py. Keep all data/paired27 files private. Reviewer A and B must receive only their own folders. The verification sources and independent worksheet are for Juli. The original two missing API ratings remain missing.
