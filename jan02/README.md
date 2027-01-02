# Where does the chronological reader gain occur?

This exploratory reanalysis uses the December 27 reader outputs at fed0563. It adds no human judgments or new generations. See [plan.txt](plan.txt) for the rationale, sources and planned checks. The unit is a question, with 1,122 questions nested within ten conversations. Each arm shows five of the latest 50 turns in chronological order.

## Comparisons

Dense minus comparator, in points. Intervals use the 2.5th and 97.5th percentiles of 2,000 paired conversation bootstrap draws with seed 2. They are pointwise and descriptive. The final column drops each conversation once.

| Comparator | Token F1 difference [95% interval] | Exact match difference [95% interval] | F1 range omitting one conversation |
|---|---|---|---|
| Recency | 5.67 [4.68, 6.56] | 3.48 [2.36, 4.50] | 5.46 to 6.08 |
| BM25 | 1.26 [0.60, 1.98] | 1.16 [0.35, 1.97] | 1.03 to 1.39 |
| Rank fusion | 0.20 [−0.65, 1.06] | 0.27 [−0.55, 1.11] | −0.08 to 0.41 |

## Accounting for the 5.67 points

Each contribution sums the paired token F1 differences within a group and divides by all 1,122 questions before multiplying by 100. A within-group mean uses only that group's questions.

| Annotated turn | Questions | Contribution in points |
|---|---:|---:|
| Outside the shared store | 1,021 | 1.31 |
| Retained but neither displays it | 20 | 0.10 |
| Dense alone displays it | 79 | 4.35 |
| Recency alone displays it | 1 | −0.09 |
| Both display it | 1 | 0.00 |

On questions without the marked turn in storage, the within-group difference is 1.44 F1 points. The group's contribution to the overall difference is 1.31 [0.53, 2.15]. Other turns may repeat information. An answer may overlap with the reference without conveying the correct meaning. These groupings depend on what the selectors display. They cannot establish which evidence caused a given answer. The two singleton groups support no general conclusion.

## Reproduction

Run `python jan02/check.py` from the repository root with NumPy to check the reported contrasts, intervals, counts and contributions against the conversation totals. These aggregates cannot independently reconstruct which questions belong to each group.

To reassign questions and rescore the frozen replies, use the research environment and run `python jan02/evidence.py /path/to/data > /tmp/reader-recheck.json` then `cmp /tmp/reader-recheck.json jan02/results.json` with the same Python and NumPy versions. The data directory must contain locomo/locomo10.json and paired27/{settings.json,design.json,responses.jsonl}. Keep those inputs private. The script verifies the dataset and protocol hashes, rebuilds each prompt and checks all saved per-conversation score totals.

## Date study preparation

The [preflight counts](preflight_counts.json) concern the answer key and 231 source links. The key covers 52 count, 30 single-option, 9 ordered-list and 27 text entries. The scorer accepted all 82 individual quantities and all 111 listed variants. Variants are accepted by design. This tests routing, not whether a variant preserves the meaning of the reference. The 27 full reference strings sent to manual review were all count questions. No model-generated answer entered these checks.

With authorized access to the upstream dataset and the private answer key, reference sheet and source log in the study directories, run `python jan02/preflight_audit.py`. The script checks IDs, option handling and the message links. It cannot establish the correctness of event dates or replace independent review. The anonymized aggregate package excludes these private inputs.
