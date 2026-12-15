"""Failure analysis over the saved per-query records (checklist.md 19, 28.4, 34).

Classifies every failure of a realistic bounded agent into the memory-specific
categories of checklist.md 34, and writes concrete examples so the categories are
grounded in observed cases rather than asserted:

  F1 relevant-memory eviction  target never survived retention
  F2 distractor selection      target was retained but a distractor outranked it
  F5 similarity confusion      as F2, where the winning distractor outscores the
                               target under the query scorer itself
  F6 retrieval-success /       target reached the model and the model still
     answer-failure            answered wrongly (needs the LLM records)

Reads only saved artifacts; runs in seconds and invokes no model.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from study import (  # noqa: E402
    DISTRACTOR_DENSITY, K_MEMORY, K_RETRIEVAL, RESULTS_DIR, SEED,
    generate_episode_set, retain, select, tokenize,
)

N_EXAMPLES = 5


def jaccard(q: set[str], t: set[str]) -> float:
    u = len(q | t)
    return len(q & t) / u if u else 0.0


def main() -> None:
    episodes = generate_episode_set(300, SEED, distractor_density=DISTRACTOR_DENSITY)
    by_id = {e.episode_id: e for e in episodes}

    out: dict = {
        "config": {
            "source": "synthetic grid, informative queries, K=5, k=3, seed 20260829",
            "condition": "recency retention + query (Jaccard) selection -- a realistic bounded agent",
            "categories": {
                "F1": "relevant-memory eviction: target did not survive retention",
                "F2": "distractor selection: target retained but displaced from the top-k",
                "F5": "similarity confusion: as F2, and a distractor outscores the target",
                "F6": "retrieval success / answer failure: target reached the model, model erred",
            },
        },
        "counts": {},
        "examples": {"F1": [], "F2": [], "F5": [], "F6": []},
    }

    for cond_name, ret_rule, sel_rule in (
        ("recency_retention_query_selection", "recency", "jaccard"),
        ("recency_retention_recency_selection", "recency", "recency"),
    ):
        rng = random.Random(SEED)
        counts = Counter()
        for ep in episodes:
            buf = retain(ret_rule, ep.facts, K_MEMORY, rng)
            buf_ids = {f.fact_id for f in buf}
            for q in ep.questions:
                qt = q.text(informative=True)
                chosen = select(sel_rule, buf, qt, K_RETRIEVAL, q.required_fact_id, rng)
                sel_ids = {f.fact_id for f in chosen}
                if q.required_fact_id in sel_ids:
                    counts["correct"] += 1
                    continue
                if q.required_fact_id not in buf_ids:
                    counts["F1"] += 1
                    cat = "F1"
                else:
                    qtok = tokenize(qt)
                    target = next(f for f in ep.facts if f.fact_id == q.required_fact_id)
                    ts = jaccard(qtok, tokenize(target.content))
                    beat = [f for f in chosen if jaccard(qtok, tokenize(f.content)) > ts]
                    cat = "F5" if beat else "F2"
                    counts[cat] += 1
                if cond_name.endswith("query_selection") and len(out["examples"][cat]) < N_EXAMPLES:
                    target = next(f for f in ep.facts if f.fact_id == q.required_fact_id)
                    out["examples"][cat].append({
                        "episode_id": ep.episode_id, "query": qt,
                        "target_fact": target.content, "gold": q.answer,
                        "retained": [f.content for f in buf],
                        "exposed": [f.content for f in chosen],
                    })
        total_fail = sum(counts[k] for k in ("F1", "F2", "F5"))
        out["counts"][cond_name] = {
            "n_queries": sum(counts.values()),
            "correct": counts["correct"],
            "failures": total_fail,
            "F1_eviction": counts["F1"],
            "F2_displacement": counts["F2"],
            "F5_similarity_confusion": counts["F5"],
            "F1_share_of_failures": round(counts["F1"] / total_fail, 4) if total_fail else None,
        }

    # F6 needs the language-model records.
    llm_path = RESULTS_DIR / "llm_answer_records.jsonl"
    if llm_path.exists():
        recs = [json.loads(l) for l in open(llm_path)]
        bq = [r for r in recs if r["condition"] == "bounded_query"]
        f6 = [r for r in bq if r["required_present"] and not r["correct"]]
        out["counts"]["llm_bounded_query"] = {
            "n": len(bq),
            "fact_absent": sum(1 for r in bq if not r["required_present"]),
            "F6_present_but_wrong": len(f6),
            "correct": sum(r["correct"] for r in bq),
        }
        for r in f6[:N_EXAMPLES]:
            out["examples"]["F6"].append(
                {"episode_id": r["episode_id"], "gold": r["gold"], "prediction": r["prediction"]})

    (RESULTS_DIR.parent / "error_cases.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["counts"], indent=2))
    print(f"\nwrote {RESULTS_DIR.parent / 'error_cases.json'}")


if __name__ == "__main__":
    main()
