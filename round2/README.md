# Evidence across sessions

From this directory, use Python 3.12 with NumPy and the existing trusted LongMemEval-S data directory containing longmemeval_s_cleaned.json and mpnet_embeddings.npz. The script verifies the input digest and compares retrieval with the existing stream records. Do not load pickled arrays from untrusted sources.

    python history.py "$DATA" > replay.json
    cmp result.json replay.json
    python -m unittest

We sort by the benchmark timestamps before ranking. We exclude histories extending beyond the question time only in the disjoint analysis. We hash the exact sequence of message roles and content. We vary the greedy selection order by prefixing each question ID with an integer from 0 through 99 and a slash before hashing. This tests sensitivity to overlap removal. It does not yield a confidence interval.

Related work includes [LongMemEval](https://arxiv.org/abs/2410.10813) and [MemoryAgentBench](https://arxiv.org/abs/2507.05257).
