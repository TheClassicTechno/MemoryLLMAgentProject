# LongMemEval follow-up plan • 21 Dec 2026

1. Preserve the original 470 questions and dated benchmark analyses. Treat all new results as exploratory because we have already seen the full benchmark and the earlier overlap diagnostic.
2. Verify the source digest and all dense and recency strict hits at K=50, top five. Remove only sessions later than question time before retention and ranking. Keep ties. Report both all questions (removed required labels count as failures) and the subset with every label still available. Count complete and partial support loss.
3. Compare FIFO, full-history recency and dense retrieval, corpus-local BM25 and an untuned reciprocal rank fusion of BM25 and dense rankings on identical candidates. Neither truncated messages nor labels may inform scoring. Add a query-blind diversity store if feasible.
4. Repeat overlap checks under a fixed hash order and 100 alternate orders. Diagnose exact-session dependence, report paired effect sizes, disclose family choices and calculate prospective sample sizes under stated assumptions.
5. Verify methods against papers. Document data provenance, reproducibility and release restrictions. Integrate checked counts and limitations in the active manuscript. Test edge cases and replay, rebuild the PDF and check the diff. No provider calls, writes to upstream data, commits or pushes.
