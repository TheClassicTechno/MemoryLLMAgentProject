"""Does required-fact recall actually predict answer correctness?

The main study is retrieval-side: it measures whether the required fact reaches
the agent, not whether the agent then answers correctly. That gap is the main
stated limitation of the paper. This script closes it by putting a real language
model at the end of the pipeline and comparing bounded memory against full
context.

Five context conditions, all scored on the SAME queries:

  no_memory        no facts at all                     -- floor
  bounded_recency  K=5 recency retention, recency top-3
  bounded_query    K=5 recency retention, query  top-3 -- a realistic agent
  full_context     all 10 facts                        -- no forgetting
  oracle_fact      the required fact alone             -- perfect memory

From these we can separate two failure modes that downstream accuracy otherwise
conflates: the fact never arrived (a memory failure) versus the fact arrived and
the model still got it wrong (an answering failure).

Decoding is greedy, so the run is deterministic and reproducible. Run with an
environment that has torch + transformers:

    /Users/julih/Documents/evaluateLDR/.venv/bin/python3 neurips_experiments/llm_answer_study.py
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from study import (  # noqa: E402
    DISTRACTOR_DENSITY,
    K_MEMORY,
    K_RETRIEVAL,
    RESULTS_DIR,
    SEED,
    generate_episode_set,
    retain,
    select,
)

MODEL_NAME = "google/flan-t5-large"
N_EPISODES = 150          # 150 x 2 questions = 300 queries per condition
MAX_NEW_TOKENS = 8
BATCH = 32

PROMPT = (
    "Answer the question using only the context.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)
NO_CONTEXT = "(no information available)"


def normalize(s: str) -> str:
    """Lowercase, strip punctuation and articles, collapse whitespace."""
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def build_conditions(episodes):
    """Return {condition: [(prompt, gold, required_present), ...]} plus query ids."""
    rng = random.Random(SEED)
    conds: dict[str, list] = {k: [] for k in
                              ("no_memory", "bounded_recency", "bounded_query",
                               "full_context", "oracle_fact")}
    keys: list[tuple[int, int]] = []

    for ep in episodes:
        buf = retain("recency", ep.facts, K_MEMORY, rng)
        for q in ep.questions:
            qt = q.text(informative=True)
            keys.append((ep.episode_id, q.question_id))

            sel_rec = select("recency", buf, qt, K_RETRIEVAL, q.required_fact_id, rng)
            sel_qry = select("jaccard", buf, qt, K_RETRIEVAL, q.required_fact_id, rng)
            required = next(f for f in ep.facts if f.fact_id == q.required_fact_id)

            for name, facts in (
                ("no_memory", []),
                ("bounded_recency", sel_rec),
                ("bounded_query", sel_qry),
                ("full_context", ep.facts),
                ("oracle_fact", [required]),
            ):
                ctx = "\n".join(f.content for f in facts) if facts else NO_CONTEXT
                present = any(f.fact_id == q.required_fact_id for f in facts)
                conds[name].append(
                    (PROMPT.format(context=ctx, question=qt), q.answer, present)
                )
    return conds, keys


def main() -> None:
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"loading {MODEL_NAME} on {device}")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device).eval()

    episodes = generate_episode_set(N_EPISODES, SEED, distractor_density=DISTRACTOR_DENSITY)
    conds, keys = build_conditions(episodes)

    results: dict = {
        "config": {
            "model": MODEL_NAME,
            "device": device,
            "decoding": "greedy (do_sample=False, num_beams=1)",
            "max_new_tokens": MAX_NEW_TOKENS,
            "seed": SEED,
            "n_episodes": N_EPISODES,
            "n_queries_per_condition": len(keys),
            "k_memory": K_MEMORY,
            "k_retrieval": K_RETRIEVAL,
            "distractor_density": DISTRACTOR_DENSITY,
            "scoring": "normalized exact match (lowercase, strip punctuation/articles)",
            "prompt_template": PROMPT,
        },
        "conditions": {},
    }
    records = []

    for name, items in conds.items():
        t0 = time.time()
        correct = 0
        preds: list[str] = []
        for i in range(0, len(items), BATCH):
            chunk = items[i:i + BATCH]
            enc = tok([c[0] for c in chunk], return_tensors="pt",
                      padding=True, truncation=True, max_length=512).to(device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS,
                                     do_sample=False, num_beams=1)
            preds.extend(tok.batch_decode(out, skip_special_tokens=True))

        for (prompt, gold, present), pred, (eid, qid) in zip(items, preds, keys):
            ok = normalize(pred) == normalize(gold)
            correct += ok
            records.append({
                "episode_id": eid, "question_id": qid, "condition": name,
                "gold": gold, "prediction": pred.strip(),
                "correct": int(ok), "required_present": int(present),
            })

        n = len(items)
        pres = [r for r in records if r["condition"] == name and r["required_present"]]
        absent = [r for r in records if r["condition"] == name and not r["required_present"]]
        results["conditions"][name] = {
            "answer_accuracy": correct / n,
            "n": n,
            "recall": sum(1 for r in records
                          if r["condition"] == name and r["required_present"]) / n,
            "acc_given_fact_present": (sum(r["correct"] for r in pres) / len(pres)) if pres else None,
            "acc_given_fact_absent": (sum(r["correct"] for r in absent) / len(absent)) if absent else None,
            "seconds": round(time.time() - t0, 1),
        }
        c = results["conditions"][name]
        print(f"  {name:<17} acc={c['answer_accuracy']:.3f}  recall={c['recall']:.3f}  "
              f"acc|present={c['acc_given_fact_present']}  ({c['seconds']}s)")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "llm_answer_study.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(RESULTS_DIR / "llm_answer_records.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {RESULTS_DIR/'llm_answer_study.json'}")


if __name__ == "__main__":
    main()
