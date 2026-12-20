# How much does the value of retrieval depend on access?

On LoCoMo at K = 50, dense retrieval gained **44.03 percentage points more** over recency with full history than with the bounded buffer. The conversation bootstrap interval was 39.38 to 49.22 points. Giving each conversation equal weight yielded 43.92 points. Dropping one conversation at a time gave 42.31 to 45.20 points.

We subtract the dense-minus-recency recall gap in the bounded condition from the same gap with full access. This [contrast of contrasts](https://rvlenth.github.io/emmeans/articles/interactions.html) explains why assigning credit to access or selection depends on the order of the comparisons. Either component alone misses their interaction.

| Data | Independent unit assumed | Interaction in points | 95% interval |
|---|---|---:|---:|
| Synthetic informative, K = 5 | 300 episodes, two questions each | 53.17 | 49.50 to 56.83 |
| LoCoMo, K = 50 | 10 conversations, 1,122 questions | 44.03 | 39.38 to 49.22 |
| LongMemEval-S, K = 50 | 470 non-abstention questions | 29.15 | 25.11 to 33.40 |

## Checks and limits

1. Recompute the four-cell contrasts from results/naacl/decomposition_orders.json. At all four LoCoMo budgets the FIFO buffer retains the latest five turns. Recency selection retrieves those same five under full access. See neurips_experiments/study.py (retain and select) and locomo_stream_study.py (build and run_cell). This makes the recency access effect zero for every question. We can therefore use each conversation's dense access effect in locomo_per_conversation.json for the K = 50 interaction. Other LoCoMo budgets have point estimates only.
2. Join results/neurips/per_question_records.jsonl by episode and question, and results/extensions/longmemeval_stream_records.jsonl by question within budget. Count strict recall of all required evidence. Reject duplicates and check the cell means against saved summaries for LongMemEval.
3. Resample whole units together across the four conditions, preserving question counts in the pooled estimate. See the [cluster bootstrap documentation](https://cran.r-project.org/web/packages/ClusterBootstrap/refman/ClusterBootstrap.html). Ten conversations give limited information about the population. Intervals across budgets reuse data and cannot establish independent replications. These estimates concern retrieval. They do not measure answer accuracy.

## Reproduction

This exploratory audit used 781de79 on December 19, 2026. Run the following in robustness_dec19 with Python 3.12 and NumPy 2.5.5.

```sh
python -m unittest -q
python audit.py > /tmp/MemoryLLMAgentProject_replay.json
cmp results.json /tmp/MemoryLLMAgentProject_replay.json
```

The [percentile intervals](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) use 20,000 draws with seed 20261219 and endpoints at the 2.5th and 97.5th percentiles. Each interval covers a single contrast. We make no family-wide significance claim. The full numbers are in [results.json](results.json).
