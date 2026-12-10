"""Descriptive statistics of the synthetic episodes (no rule or model is run).

Regenerates the main episode set exactly as study.py does (generate_episode_set, seed 20260829,
300 episodes, T=10, 2 queries, density 0.3) and writes
results/extensions/synthetic_episode_stats.json with:
  delay            facts observed after each query's target (T-1-timestamp), counted over 600 queries
  target_types     how many query targets are identifier / attribute / event facts
  value_repeated   queries whose gold value also occurs in another fact of the same episode
  recency_check    share of queries with delay < K=5, which must equal the recency retention
                   rate stored in results (the last K facts are exactly those with delay < K)
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "neurips_experiments"))
import study  # noqa: E402

OUT = ROOT / "results" / "extensions" / "synthetic_episode_stats.json"


def main():
    eps = study.generate_episode_set(study.N_EPISODES, study.SEED,
                                     distractor_density=study.DISTRACTOR_DENSITY)
    delay, types, repeated, n = Counter(), Counter(), 0, 0
    for e in eps:
        T = len(e.facts)
        for q in e.questions:
            f = e.facts[q.required_fact_id]
            n += 1
            delay[T - 1 - f.timestamp] += 1
            types[f.fact_type] += 1
            repeated += any(g.value == f.value and g.fact_id != f.fact_id for g in e.facts)
    within_k = sum(c for d, c in delay.items() if d < study.K_MEMORY) / n
    out = {"n_episodes": len(eps), "n_queries": n, "seed": study.SEED,
           "density": study.DISTRACTOR_DENSITY, "K": study.K_MEMORY,
           "delay": dict(sorted(delay.items())),
           "delay_mean": sum(d * c for d, c in delay.items()) / n,
           "target_types": dict(sorted(types.items())),
           "value_repeated": {"count": repeated, "rate": repeated / n},
           "recency_check": {"share_delay_lt_K": within_k}}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
