# Manuscript checks, December 28, 2026

The local ACL and KDD drafts already included the December 27 results. The revision clarifies the comparisons throughout the paper and appendices. Both layouts use the same study text. No new reader generations or human labels entered the results during editing.

## Interpreting the results

- On 470 timestamp-filtered LongMemEval-S questions, dense retrieval displayed complete evidence for 151 with full access and 20 with 50 turns. Recency succeeded once in either store. Subtracting that one success before dividing by 470 gives 31.9 and 4.0 percentage points. Overlapping histories limit inference.
- On LoCoMo, the earlier 4.9 percentage point increase concerns automatic judgments on 1,121 available pairs. In chronological order, the difference on 1,122 questions was 5.67 token F1 points (paired 95% interval 4.68–6.56). The latter measures word overlap. Neither result establishes a human-rated improvement. The common input ceiling never bound, so prompt lengths could differ.
- The revised SQuAD caption limits the dense retrieval tie with the retention ceiling to the recency store. See squad_ceiling.csv for the cell comparison.

## Verification

The table checks matched 253 generated values, 246 additional values and 20 chronological reader values. Six paired estimates and interval endpoints passed separately. The earlier replay check covered 6,732 exposure records. The offline check reproduced the aggregate reader, retention, chronology, date eligibility and pilot snapshots and passed 133 tests across five suites. These checks reuse local inputs and saved outputs.

Both source archives compiled independently and matched the corresponding PDF text. The ACL paper has 23 pages and the named KDD paper has 18. Both have embedded fonts and no unresolved references or overfull boxes. The ACL author field is blank. The published predecessor identifies Huang in the bibliography. The anonymous reproduction archive passed its extracted checks on 48 entries. Full regeneration still needs separate data, model files and permissions.

All 66 citation occurrences across 46 keys were retained. The [citation map](../../review_dec25/CITATIONS.md) has updated line numbers. Passage checks from the previous audit remain subject to its limits, including incomplete access to the Bélády scan. This revision did not independently verify every sentence against original sources.

## Pending

Complete the blinded compression and reader reviews, including separate assessment of two missing Gemini verdicts. Independently verify the answer key and event dates, resolve discrepancies and freeze scoring before running the 118-question study and its sensitivity analyses. The manuscript describes only the date pilot as complete. Confirm author details and preprint disclosure before submission.
