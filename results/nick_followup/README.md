# Timestamps and changing facts in conversational memory

## What the experiments measure

**LoCoMo session dates.** The comparison covers all 280 category-2 questions in the existing single-evidence evaluation records, across ten conversations. The original dataset contains one further single-evidence temporal question with an unresolved turn ID (`D30:05`), absent from the project evaluation records. The run also includes the two additional, non-category-2 items among the four explicitly date-tagged human-audit misses. Those two are excluded from the temporal aggregate.

Each question uses every released observation from its labeled evidence session in the original order. The reader sees either these notes alone or the identical notes preceded by the source conversation timestamp. Both arms therefore receive the correct session. This measures reading after session selection. It does not measure retrieval across sessions or whether a generated note writer can preserve dates under a storage budget. The reader sees no reference answers, judge decisions, evidence IDs, or notes from other sessions. Each query is a fresh chat. The two arms are run in a seeded random order for each question.

The primary descriptive score is standalone calendar-normalized exact match. It accepts case and punctuation differences, standard calendar formats, and explicitly anchored weekday equivalents. Wording variants can still miss. A stricter punctuation-normalized score is also supplied. The exploratory reader-plus-resolver score converts selected relative phrases such as “last Friday” using the date supplied in the dated arm. This represents a system that exposes or resolves the timestamp downstream. The intervals are percentile intervals from 10,000 paired resamples of conversations. Ten conversations limit precision.

**Relocation pilot.** Each of 12 city pairs uses the same two-session conversation template. The first session names the old city. The second names only the new city. A question-blind writer rewrites the first note after the update. The final note is capped at 35 whitespace-delimited words. The same reader then answers the old- and current-city questions in separate calls. City substitutions test a single formulation and should not be treated as independent samples of conversation styles. The pilot uses a dedicated short-note prompt.

**LongMemEval spot check.** Four selected histories have explicit previous and current values in paired or dual-value benchmark answers. For the sneaker example, IDs 07741c44 and 07741c45 share the same support sessions. Only user turns from the two labeled support sessions are used, in chronological order. Both conditions see the same input evidence. The raw reader receives the two sessions together. The compressed reader receives one note of at most 35 words, rewritten after each session. The writer never sees the probes. This is a selected-case demonstration under a tight budget. Full credit requires the referenced value, allowing listed wording variants. “In rack” earns partial qualitative credit for the sneakers and misses the full location “in a shoe rack in my closet.”

## Reproduction

Run from the repository root with the existing LoCoMo and LongMemEval data and the Ollama model `qwen3.5:9b` (digest `c97eb11d70b1acdc88af01eef566c1fe4f7fbe93eb1afc06871132f293ff425a`). The generation code uses temperature zero and seed 42. The scripts resume from saved rows. Use an empty output directory in a separate checkout for a fresh run.

```sh
python3 neurips_experiments/nick_followup.py
python3 neurips_experiments/nick_benchmark_updates.py
python3 neurips_experiments/score_nick_followup.py
```

The JSONL files preserve each prediction and the update experiments' note snapshots. In scores.json, the paired cell “01” counts a miss without the timestamp that became a match with it. “10” counts the reverse.

## Measured results

| Temporal benchmark, 280 paired questions | Matches | Rate |
|---|---:|---:|
| Notes alone, standalone answer | 10 | 3.6% |
| Notes with source date, standalone answer | 14 | 5.0% |
| Notes with source date, exploratory relative-date resolver | 58 | 20.7% |

Under standalone scoring, five pairs improved and one regressed. The net gain was 1.43 percentage points (paired conversation-bootstrap 95% interval 0.33 to 2.78 points). The resolver was developed after inspecting some outputs. Its result measures the combined reader and deterministic postprocessing on this set. Many of the gained matches are relative phrases that become interpretable when the source date is available.

The city pilot recovered the current city in 12/12 cases and the former city in 10/12. In both misses the original note named the former city and the rewrite dropped it. Four rewrites invented the exact move date June 8 from “last month” in a July 8 session.

Across the four selected LongMemEval histories, full-credit previous/current/both counts were 1/2/0 after compression and 3/3/2 with uncompressed user turns. For example, the compressed engineering note kept the current headcount of five and dropped the former count of four. The compressed tennis note described the old weekly schedule as current.

The four date-tagged audit cases include a malformed reference for John's firefighter call-out. The cited turn D26:4 says “last Sunday” in a July 31 session. The published reference says “The sunday before 3` July 2023”. Published-reference scores retain that discrepancy. A separate reconstruction check matched all 80 audit note sets and their order to the frozen human audit sheet.
