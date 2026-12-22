# Date-aware strict retrieval • exploratory supplement

This post hoc audit preserves the original 470 non-abstention questions and all published outcomes. It uses the question date supplied by [LongMemEval](https://arxiv.org/abs/2410.10813), at session resolution. It cannot recover within-session timing or establish that any reader saw the future. Three sessions tied with their question and were kept.

## Reproduce offline

From the repository root with Python 3.9.6, NumPy 2.0.2, rank-bm25 0.2.2 and SciPy 1.13.1:

    python chronology_dec21/replay.py data/longmemeval > /tmp/lme-replay.json
    cmp /tmp/lme-replay.json chronology_dec21/results.json
    python -m unittest discover -s chronology_dec21

The directory argument must contain longmemeval_s_cleaned.json and mpnet_embeddings.npz. The script verifies the benchmark SHA-256, reconstructs the sorted unique string ordering from neurips_experiments/longmemeval_stream_study.py and reads the numeric vectors without unpickling. The frozen cache SHA-256 was 41faf1277cdb9d5946837ae406cf37ba1a9b3052295612e9b6bb04bdd710a2fe. When absent, obtain the [source data](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/main), place it in data/longmemeval and use the original MPS embedding command `python neurips_experiments/longmemeval_stream_study.py embed` with locally available weights and the root requirements. The original encoder revision is not pinned. A regenerated cache may differ. All four original hit flags must match per question, a necessary check that does not prove identical embeddings. The replay never calls a provider.

## Definitions and limits

- The original, truncated and available groups respectively cover 470 unaltered questions, the same 470 after timestamp filtering, and the 430 whose complete labels survived. The clean group drops the entire history if any session postdates the question. All filters precede store construction and ranking. A removed label remains required, so shortening a list of required turns cannot inflate strict recall.
- Compare four selectors with the full store, FIFO of 50 and an untuned query-blind semantic diversity store of 50. Dense scores are normalized MPNet dot products. BM25 uses store-local term statistics and lowercase alphanumeric tokens. [Reciprocal rank fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) combines the two complete rankings with constant 60. Selection ties favor recent turns. The diversity store discards the older member of the closest pair on each overflow, breaking pair ties by earliest index. Its storage accounting excludes the transient incoming item and pairwise score matrix. It is an algorithmic control, with no learned retention training or token/cost matching.
- The *_pp values are gains over FIFO recency. Ranges use the greedy exclusion rule from round2 over exact remaining role/content sessions, hashing each ID with the 100 prefixes 0/ through 99/. The unprefixed order is reported separately. Order changes the sampled population. Neither resampling nor exact session deduplication guarantees independent users.
- The main analysis reports pointwise intervals. The new selectors, stores, truncation and overlap analyses are descriptive and do not support a winner claim. The proposed future family comprises dense, BM25 and fusion versus recency on the same FIFO store. Following the planning rationale of [Card et al.](https://aclanthology.org/2020.emnlp-main.745/), power averages the exact two-sided McNemar rejection probability over Binomial(n,0.10) discordant counts. Given discordance, the favorable outcome probability is 0.70. The per-test threshold is 0.05/3. This is a prospective illustration under independent histories, not an estimate of power in overlapping samples.

## Release checklist

Distribute scripts, aggregate outputs, dependency versions and the split rule. The cleaned LongMemEval card lists MIT. Preserve applicable copyright and license notices if redistributing permitted material. The LoCoMo release is separately identified as CC BY-NC 4.0 in the root README. Keep external datasets, caches, model weights, private annotations and raw text outside this package. Check each upstream dataset, checkpoint and derivative permission separately before redistribution. No project-wide license is granted here. Obtain author approval for a code license and separately document consent and access conditions before releasing human annotations or identifying fields. KDD2027/build.py renders the same manuscript in ACM format. The preview lacks approved author metadata and a public artifact link.

## External persona sensitivity

Use extensions_dec20/fetch.py to fetch the pinned ConvoMem inputs into an empty inputs directory. From the repository root run
`python chronology_dec21/persona.py inputs extensions_dec20/memory_checked.json`.
The dense results reuse previously computed hits. BM25 is reranked with local suffix statistics, ties by ascending position. The disjoint subset is order dependent. Neither the persona IDs nor disjoint token sequences establish human independence.

[ConvoMem](https://huggingface.co/datasets/Salesforce/ConvoMem) lists CC BY-NC 4.0. [LongMemEval cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) lists MIT. Retain upstream attribution and notices. Use upstream downloads for these datasets. Hold LoCoMo redistribution, annotations, private histories and embeddings for permission review. This inventory confers no publication approval.
