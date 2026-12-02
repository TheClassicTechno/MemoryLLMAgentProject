# legacy/ — original memory-agent code (INVALID, kept for history only)

This directory holds the first version of the project: a streaming-QA environment, a
memory agent, and a baseline comparison (`agent/`, `baselines/`, `env/`, `eval/`,
`memory/`, `main.py`, `tests.py`, `debug_accuracy.py`, `run_ablations.py`,
`run_baseline_comparison.py`, `squad_validation.py`).

**Do not run it, build on it, or cite any number it produced.** A later audit found that
the code was measuring the evaluation setup rather than the memory methods. The five
findings:

1. **Unequal access.** The strongest methods re-ranked the *full* history at question
   time, while the weakest methods only saw a small buffer. "Better retrieval" was really
   "more access", so the capacity budget was not comparable across methods.
2. **Template bug.** A question template deleted the word that identified which fact was
   being asked about, so queries literally read "What is the is?".
3. **Detectable distractors.** Distractor facts carried a literal "Distraction fact:"
   prefix, which a lexical scorer could detect without understanding the question.
4. **No seeds.** Episodes were regenerated randomly inside each method's loop, so every
   method was scored on different random episodes.
5. **Wrong metric.** The reported "accuracy" was really retrieval recall of the required
   fact; the LLM's answer was never scored.

## What replaced it

The valid harness is in [`../neurips_experiments/`](../neurips_experiments/) (start with
`study.py`). It separates *retention* (what to keep, decided before the question) from
*selection* (what to show, decided with the question), crosses them in a grid, and scores
every cell on the same seeded episodes. See the root [`README.md`](../README.md).

## Notes

- Nothing in `neurips_experiments/` imports from this directory (checked when it was
  moved here). The moved files still import each other by their old top-level names
  (`from env...`, `from agent...`); the scripts now sit beside those packages, so they
  resolve when run from inside `legacy/`. `main.py` also imports `utils/` (still at the repo
  root), so it needs the repo root on `PYTHONPATH`. We do not recommend running any of it.
- The files were moved with `git mv`, so `git log --follow <file>` still shows history.
