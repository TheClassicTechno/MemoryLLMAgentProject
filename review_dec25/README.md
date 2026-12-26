# Research handoff

See the [December 26 audit](AUDIT.md) for the current drafts and the clean-checkout workflow. The original December 25 handoff follows for provenance.

Working draft on review/dec25, based on main 962a232. See KDD2027/main.pdf pp. 6–7. Review draft only. The pilot and missing-verdict table are in Appendix J, pages 14–15. Recheck the provisional claims after independent review.

## 1. LoCoMo reader

The six conditions pair exactly on 1,122 questions. Of 5,121 unique triples, 5,119 have successful verdicts and 138 used a fallback. Two labels remain missing, one each in recency and Jaccard. The official report and independent hand check remain pending. The local audit uses complete pairs for each contrast, 2,000 paired conversation bootstrap replicates and extreme assignments for the two missing verdicts. All differences below are in percentage points.

| Comparison | Paired N | Difference | 95% interval | Possible final difference |
|---|---:|---:|---:|---:|
| Full dense vs bounded recency | 1121 | 32.29 | 28.12 to 36.65 | 32.17 to 32.26 |
| Full dense vs bounded dense | 1122 | 27.36 | 23.06 to 31.93 | 27.36 |
| Bounded dense vs bounded recency | 1121 | 4.91 | 3.38 to 6.48 | 4.81 to 4.90 |
| Bounded dense vs bounded Jaccard | 1121 | 2.14 | 1.10 to 3.07 | 2.05 to 2.14 |

The complete-pair estimate can lie outside the final bounds because adding a pair changes the denominator. The evidence-only arm scored 625/1122 and the empty-memory arm 4/1122. The selector controls presentation order, so isolating order would require a separate replay.

Both authorized requests timed out at 120 seconds. The cache stayed unchanged. No credentials are included here. A separate pending-label sheet covers the union of stratified samples over the four possible label combinations, plus all 138 fallback items and the two outstanding replies. It has 224 unique triples. The temporary scenarios are used solely to select rows. No scenario label entered any output or score.

Nick is the named Task 4 reviewer in design/prespec_task4_reader.md on task4-run. He should complete the blinded sheet privately. The frozen snapshot is a private byte copy of the judge cache at data/task4_pending/judge_dec25.jsonl in the base checkout. Run python review_dec25/align_task4.py --check to validate coverage. Pass the completed CSV path in place of --check to compute exploratory agreement using the same stratification on 5,119 available judgments. The script reports the two human-only decisions separately. They never overwrite or augment the automated cache. This analysis is supplementary because the original report requires complete labels.

## 2. Retention

Reproduced split membership and exact-text exclusions. Verified all 470 saved QA rows against the summary across five arms and both cohorts. No retraining or fresh judging. On the 92-question primary cohort, learned retention vs user-recency yielded 35.9% vs 16.3% complete retention, 22.8% vs 14.1% dense top-five complete recall and 27.2% vs 17.4% judged accuracy. The last difference has a paired question interval of −1.1 to 20.7 points. Exact text exclusion does not eliminate semantic overlap. The stricter 65-question subset yielded 40.0% learned retention.

The LoCoMo oracle can keep the 50 turns with most questions, covering 62.57%. Uniform reservoir sampling has exact expected coverage 8.63%, leaving 53.93 points [50.50, 58.24] under conversation resampling. This integrates out reservoir randomness. The saved learned transfer covers 22.01%, leaving 40.55 points. The original weaker-transfer prediction failed by its specified headroom criterion.

## 3. Chronology and MultiWOZ

See chronology.json for all sample sizes, question mix, support multiplicity, exposure limits and fixed-order intervals. The 65-history subset gives a matched complete-support gain of 7.69 points [1.54, 15.38]. Across 100 overlap exclusion orders, the sign changes. Mean per-question turn recall gains remain positive across those orders. The intervals do not capture selection-order uncertainty. MultiWOZ was integrated as an exploratory retrieval result using the existing counts.

## 4. City changes

The local follow-up reused the 12 saved first notes and changed only the rewrite prompt, with 36 new calls. Both city names survived in 12/12 versus 10/12, but former-city accuracy fell to 9/12 from 10/12. Current-city accuracy stayed at 12/12. Case 5 regressed. Cases 6 and 10 changed from unknown to the current city. Cases 3, 4 and 11 invented June 8. These are substitutions in one template. Keep this exploratory result out of the main claims.

## 5. Nick and independent human review

Nick’s remote branch remains at b25614a. Branch review/dates-dec25 records the corrections used for the pilot at cd5799c. It preserves all 118 questions and predictions, adds the 78-question timestamp check and the exclusion of f0853d11 as separate sensitivity analyses, and routes unsupported quantity units to independent review. The 81 date tests passed. The nine excluded questions produced 18 notes and 27 answers with zero failures, length limits or word cuts. The audit verified the frozen prompts, digest, session order, shared notes and all three answers per question. This is a pilot integrity check. No confirmatory accuracy is inferred.

The full experiment is blocked. The local draft under the date checkout’s data/longmemeval_dates/drafts folder needs 42 key entries completed and all 118 checked. The source worksheet covers 271 support sessions. Section 10 leaves the assignment open. The proposed division is for Nick to finish the 42 incomplete key entries, check the remainder and prepare the event and date references. Both authors should classify date errors independently before discussing differences. Juli should independently verify the files before placing approved copies at the paths required by the full-run checker. Do not move unreviewed drafts into those locations.

Both authors should label the same 134 ConvoMem items independently before discussing differences. ConvoMem’s original program saved indicators only. The separate replay uses the pinned model snapshots and dataset from extensions_dec20/README.md. In a fresh private directory run fetch.py from extensions_dec20, then run review_dec25/convo_replay.py inputs using absolute script paths. The replay checks every saved transfer field before writing replayed.jsonl. Run convomem_packet.py replayed.jsonl packet from that directory. Validate duplicates and references before distributing. Human assessment applies to replayed text. Agreement on binary scores cannot prove exact equality to unsaved strings.

## Offline reproduction

From the review worktree with the project environment active, use the same sibling checkouts, local datasets, embedding cache and private judge cache. The checks print aggregates. The final build command regenerates KDD2027/main.pdf.

```sh
python review_dec25/reader.py ../MemoryLLMAgentProject-task4run
python review_dec25/retention.py ../MemoryLLMAgentProject-learned
python review_dec25/chronology.py
python review_dec25/city.py ../MemoryLLMAgentProject
python review_dec25/dates_check.py ../MemoryLLMAgentProject-dates-check
python -m unittest discover -s review_dec25
python -m unittest discover -s chronology_dec21
python -m unittest discover -s KDD2027
python KDD2027/build.py --authors KDD2027/authors.tex
```

Sibling revisions are 0ad8296, 9184010, 81d445e and cd5799c respectively. Run python review_dec25/verify_offline.py to compare the saved summaries and validate the pilot and PDF. The raw model outputs and completed pilot are local dependencies. For independent artifact testing, supply a permitted reconstruction route for private inputs. The current workspace is not a standalone public release.

## Completed validation

The pinned CPU replay matched all stored fields for all 86 histories. The 172 outputs produced 134 unique blinded items, with five exact matches for the last 50 messages and twelve for full access. See convo_audit.json for the local replay checksum. The private ZIP contains only instructions and the two blinded CSVs. Neither key is included. All 133 tests passed. Five aggregate comparisons matched, and the 17-page manuscript compiled with references starting on page eight. The artifact still requires sibling worktrees and private inputs. Neither human validation nor the full date experiment is complete.

## Task 4 capped retry, December 25

After the two standard requests timed out, one authorized 256-token fallback per unresolved triple returned HTTP 200 with finishReason RECITATION and zero content parts in both cases. The study parser reported KeyError because it expected a text part. Neither request produced a verdict. The original timeouts have no confirmed cause. The existing successful labels and the preliminary paired estimates remain unchanged. Keep these two automated verdicts missing and report any independent human adjudication separately.
