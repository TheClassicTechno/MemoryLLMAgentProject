# Memory benchmark audit, December 26

The Stanford Agentic Reviewer PDF is dated December 22 and evaluates the KDD version. I edited the later shared manuscript on review/dec25, starting at dad2d8c. The review is AI-generated. Its suggestions were checked against code, results and sources. The two PDFs are alternative layouts of one paper. Each source archive contains no responses, raw data or reviewer key.

The [December 27 follow-up](../review_dec27/README.md) supersedes the counts below for the current build. The new ACL draft has 23 pages, KDD has 18 and the bibliography includes EMBER as a 46th source. The checksum file tracks the current build.

## What changed

| Reviewer issue | Evidence and decision |
|---|---|
| Unequal access | The abstract starts with 20 versus 1 complete hits on identical 50-turn stores. The difference grows from 4.0 to 33.2 points when dense search sees all 470 original histories. Changing selectors changes the scoring rule. Recency sees the same five turns in either store. The allocations depend on order. |
| Chronology and dependence | After removing later sessions, 430 histories retain all labels, 425 fit the five-turn display and dense search finds 151. The corresponding bounded counts are 30, 30 and 20. Exact-session exclusion leaves 54–68 histories across 100 orders. The matched complete-recall gain ranges from −1.7 to +15.8 points. The fixed 65-history subset is exploratory. Its intervals do not include order uncertainty. The appendix adds the mix of questions and the 63 feasible cases. |
| Credible baselines | The December 25 draft already included reservoir sampling and learned transfer. I refit the frozen logistic model twice. Its LoCoMo retention was 22.0% with user prefixes and 19.4% with original speaker prefixes. The privileged oracle leads the primary rule by 40.6 points with a paired 95% interval of 36.1–45.3. The expected reservoir rate is 8.6%. BM25 beats dense on the truncated full store, 242 versus 151. There is no claim of a universally best retriever. |
| Reader replay | The existing 1,122-question LoCoMo experiment uses a fixed reader and six conditions. I verified the 6,732 exposure records and added prompt lengths and conditional outcomes. The two dense conditions have prompt medians of 301.5 and 320 tokens. Display order differed. Conditional groups differ in composition. Equal-length, fixed-order replay would require new generations. |
| Storage units | The original study counted whitespace words. A new hard MPNet cap keeps whole observations only. Citation coverage is 324/1,122 versus 101/1,122 raw, a paired gap of 19.9 points [16.2, 23.8]. See token_audit.json for every cap and first excluded length. This says nothing conclusive about answerability, storage bytes, index cost or inference cost. |
| Attribution error | The SQuAD figure of 20.3 points belongs to Jaccard versus recency. Dense versus recency gains 22.0 [17.3, 26.7]. Dense reaches the oracle on this store, so their paired differences against recency coincide. A regression check now tests the named contrasts. |
| Seeds | The historical random-admission plus random-selection cells used a shared random stream, which changed subsequent buffers. Separate admission and ranking streams give 30.5% instead of 27.8% in both synthetic grids and 25.7% instead of 25.3% in SQuAD. The revised tables use random_control.json. The appendix reports ranges across 50 seed pairs. Archived files preserve the original draws. Do not use a historical random/random cell as a matched-store selector contrast. |
| Statistical scope | Differences are paired. The unit varies by study. Intervals are pointwise. The 92-question learned-retention answer gain of 9.8 points [−1.1, 20.7] is inconclusive. The paper does not claim significance across the grid, independent dialogue histories or robustness to arbitrary models and generation seeds. |
| Writing and related work | The opening uses a relocation example. The method separates retained, displayable and exposed sets. The revised literature discussion distinguishes CoRA-Bench, EviCover and learned relevance eviction. Unsubstantiated compute equivalence and broad causal language are excluded. See CITATIONS.md. The style pass retained mathematical contrasts, experimental labels, actual prompt text and qualifications about uncertainty. No intentional draft placeholders remain in the ACL text. |

## Evidence checked

- 211 test executions passed across the main suite (52), December review, chronology, layout, reader and date suites (133), and benchmark, downstream, session, robustness and extension suites (26). The extension check needed Python 3.12 and newer SciPy. The multi-session replay needed a Python version supporting strict zip.
- The nine original table checks cover 253 printed values. The new parser covers another 246 numbers in eight inline tables. Four LoCoMo paired rows and missing-verdict bounds were checked separately. Three generated tables matched on regeneration. These checks do not prove every sentence. The synthetic figure rendered identically after regeneration. The decomposition plot was regenerated from the stored estimates with a more precise selector label.
- The synthetic grid and 42,000 records matched byte for byte from cached embeddings and reranker scores. The SQuAD rerun recomputed embeddings and reranker scores and matched byte for byte. The LoCoMo replay re-encoded 9,542 texts and scored 128,921 cross-encoder pairs. Its 112-cell aggregate file matched byte for byte. The 47,000 LongMemEval records and summary matched using saved MPNet vectors and a temporary accelerated implementation of the same frequency eviction rule. The slower duplicate run was stopped after exact agreement. The standard script remains the reproduction path. The original chronology replay, disjoint sensitivity and multi-session replay matched.
- MultiWOZ inputs matched both pinned hashes. Domain exclusion and full totals reproduced from freshly encoded text. Python 3.9 needed a temporary equal-length assertion in place of strict zip. The repository implementation for newer Python remains unchanged.
- The refit used the preselected regularization and frozen split, without reselecting hyperparameters. The local linear algebra library also warned in a downstream zero-vector fixture whose tests passed. During the refit it emitted divide, overflow and invalid-operation warnings. Both fits reproduced reported retention. On the second fit all final training, evaluation and transfer scores were finite and matched a separate elementwise dot product within numerical tolerance. This checks scores, not every optimization step.
- Recomputed 3,000 synthetic answer labels and 4,400 update outcomes from saved responses, including primary and lenient summaries. Replayed the five December checks, city comparison, original human audit tests, robustness statistics and grouped reader summaries. Some ConvoMem and bAbI records contain only indicators. The original response strings cannot be verified from those records.
- All 45 references resolve. [CITATIONS.md](CITATIONS.md) maps each to its use. We checked relevant passages in 43 papers and the Qwen model card. For Bélády (1966) we checked excerpts and secondary evidence. Access to the complete primary scan failed. This is a focused check of cited claims, not a line-by-line replication of the cited papers.
- The ACL draft has 22 pages with the conclusion on page 8. The named KDD draft has 17 pages including appendices. Both standalone archives compiled with matching extracted text, no unresolved references and no overfull boxes. The KDD layout now includes a repository link. The anonymous layout omits it.
- The revised date scorer and its tests come from d9d5f8a. Amendment 2 routes longer ambiguous replies naming a wrong option to blind review. The nine excluded pilot questions do not count toward the full study.
- With committed files alone the main suite passed 172 tests and skipped two that require LoCoMo. Linking only the upstream locomo10.json under ignored data made all 174 pass. The layout and review suites passed another 2 and 8 tests. These overlap with the earlier runs. The local worktree uses a symlink to the data directory, which prevents Git from checking ignore rules below it. The clean checkout uses normal paths and passed the privacy test unchanged.

## Still open

1. Two of 5,121 distinct Gemini verdicts are missing. The paper reports complete pairs and extreme assignments. An independent check of the automated ratings remains pending.
2. The new 80-question matched audit has 160 condition-hidden records. See MATCHED_REVIEW.md. Keep the key private. The prior human sample covered unbounded observations. Neither sample validates every derived representation. Separate ConvoMem review is pending.
3. Only nine excluded date questions were run as a pipeline check. The 118-question study still needs independent reference and key verification. No full-study accuracy was inferred.
4. No new paid model requests were made in this revision. The public repository includes code, summaries and anonymous counts. The repository is not a standalone anonymous benchmark release. It still relies on sibling checkouts, upstream data, cached embeddings, restricted records and local model artifacts. Confirm release permissions and a reviewer-accessible distribution before claiming availability. Additional published systems mentioned by the reviewer were not benchmarked.

## Checks from a clean clone

Use Python with requirements.txt, TeX Live including latexmk, acmart and BibTeX, and Poppler. Verify the original checksums before rebuilding. TeX timestamps can change PDF bytes. The build compares extracted text within the same environment.

~~~sh
shasum -a 256 -c review_dec25/AUDIT.sha256
make test check-tables
python review_dec25/build_papers.py
python review_dec25/verify_paper.py --public
python neurips_experiments/task3_reproduction_check.py
~~~

The public audit reruns both random policies from synthetic episodes and SQuAD target positions. It checks the token caps and recomputes the coverage interval from ten conversation totals. It also recomputes the learned retention and oracle gap intervals for both prefix choices and all four reader contrasts with missing-verdict bounds. These checks start after prediction. They cannot certify individual judge decisions. Source positions are checked against the upstream SQuAD file in the local run.

The refit code, frozen split, validation selection, test summaries, reader implementation and date protocol are now in this tree. Regenerate paired counts with `python review_dec25/paired_counts.py --extract ../MemoryLLMAgentProject-task4run` using the authorized raw records. For the refit, an optional second argument names the output JSON for conversation totals. Compare it with refit_counts.json.

## Additional checks with the original data and model caches

Run from the review worktree. Use the project environment and the sibling directories in README.md. Do not use optimized Python, which disables assertions. Use trusted local embedding files only. Historical grids are rebuilt in a temporary directory. SQuAD and LoCoMo need cached model snapshots. The correction layer is separate so that the archived outputs stay reproducible.

~~~sh
source ../MemoryLLMAgentProject/.venv/bin/activate
(cd NAACL/submission && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex)
python KDD2027/build.py --authors KDD2027/authors.tex
make test check-tables
python review_dec25/verify_offline.py
python review_dec25/verify_paper.py
python neurips_experiments/task3_reproduction_check.py
python review_dec25/replay_grids.py synthetic squad locomo longmemeval
python chronology_dec21/replay.py data/longmemeval | cmp - chronology_dec21/results.json
python review_dec25/random_control.py | cmp - review_dec25/random_control.json
HF_HUB_OFFLINE=1 python review_dec25/refit.py . | cmp - review_dec25/refit.json
python review_dec25/token_audit.py ~/.cache/huggingface/hub/models--sentence-transformers--all-mpnet-base-v2/snapshots/e8c3b32edf5434bc2275fc9bab85f82640a19130/tokenizer.json | cmp - review_dec25/token_audit.json
~~~

Use the local READMEs in benchmark_review, checks_dec21, extensions_dec20, round2 and robustness_dec19 for their separate environments. Cite only the results that can be supported by the data available for the intended release.
