# December 25 verification plan

Exploratory follow-up to existing results. Prior aggregate results were available before this plan.

1. Match all six Task 4 arms by conversation and question. Use successful cached labels only. Report paired complete cases with the original conversation bootstrap and worst-case bounds for missing judgments. Preserve the official report gate and human check.
2. Reconstruct held-out exclusions from training text. Match saved QA records to summaries. Compare LoCoMo retention under oracle selection at K=50 with the exact uniform reservoir expectation min(1,50/N) for each single target, weighting by questions. Use conversation resampling for differences.
3. Reuse chronology_dec21 timestamp cutoff, full labels, fixed unprefixed greedy exact-session exclusion and 100-order sensitivity. Report mixed and matched paired effects for strict and per-question mean turn recall at k=5. Separate cap infeasibility and retention. Bootstrap whole selected histories 10,000 times with NumPy seed 42, conditional on the fixed subset. Exact session exclusion cannot guarantee independent users.
4. Prepare paper changes, check Nick's pilot prerequisites and plan the relocation extension. Keep human labels and model runs separate from offline checks.
