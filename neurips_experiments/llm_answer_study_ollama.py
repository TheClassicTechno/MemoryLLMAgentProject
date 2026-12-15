"""Replicate the recall -> answer-accuracy check with a recent open LLM.

Identical to `llm_answer_study.py` (same seeded episodes, same 5 context
conditions, same 300 queries, same prompt template, same normalized exact-match
scorer), except the reader model is a recent instruction-tuned LLM served by a
local Ollama instance instead of FLAN-T5-large.

Pre-specified deviations, fixed before any result was inspected:
  * a system message asking for the answer only, because a chat model otherwise
    answers in full sentences and exact match would score format, not content;
  * thinking disabled (`think: false`), temperature 0, fixed seed;
  * the first non-empty line of the reply is scored.

Writes to results/naacl/ so the FLAN-T5 result files are never overwritten.

    python3 neurips_experiments/llm_answer_study_ollama.py [model]
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from study import DISTRACTOR_DENSITY, K_MEMORY, K_RETRIEVAL, SEED, generate_episode_set  # noqa: E402
from llm_answer_study import N_EPISODES, PROMPT, build_conditions, normalize  # noqa: E402

MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5:9b"
OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "naacl"
SYSTEM = "Reply with only the answer: a single word or short phrase, no explanation."
OLLAMA = "http://localhost:11434/api/chat"


def ask(prompt: str) -> str:
    body = json.dumps({
        "model": MODEL_NAME,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": SEED, "num_predict": 32},
    }).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        text = json.loads(r.read())["message"]["content"]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[0] if lines else ""


def main() -> None:
    episodes = generate_episode_set(N_EPISODES, SEED, distractor_density=DISTRACTOR_DENSITY)
    conds, keys = build_conditions(episodes)

    results: dict = {
        "config": {
            "model": MODEL_NAME, "backend": "ollama /api/chat",
            "decoding": "temperature 0, think=false, num_predict=32, first non-empty line scored",
            "system_prompt": SYSTEM, "seed": SEED, "n_episodes": N_EPISODES,
            "n_queries_per_condition": len(keys), "k_memory": K_MEMORY,
            "k_retrieval": K_RETRIEVAL, "distractor_density": DISTRACTOR_DENSITY,
            "scoring": "normalized exact match (lowercase, strip punctuation/articles)",
            "prompt_template": PROMPT,
        },
        "conditions": {},
    }
    records = []
    for name, items in conds.items():
        t0 = time.time()
        rows = []
        for (prompt, gold, present), (eid, qid) in zip(items, keys):
            pred = ask(prompt)
            rows.append({"episode_id": eid, "question_id": qid, "condition": name,
                         "gold": gold, "prediction": pred,
                         "correct": int(normalize(pred) == normalize(gold)),
                         "required_present": int(present)})
        records.extend(rows)
        pres = [r for r in rows if r["required_present"]]
        absent = [r for r in rows if not r["required_present"]]
        n = len(rows)
        results["conditions"][name] = {
            "answer_accuracy": sum(r["correct"] for r in rows) / n, "n": n,
            "recall": len(pres) / n,
            "acc_given_fact_present": sum(r["correct"] for r in pres) / len(pres) if pres else None,
            "acc_given_fact_absent": sum(r["correct"] for r in absent) / len(absent) if absent else None,
            "seconds": round(time.time() - t0, 1),
        }
        print(name, results["conditions"][name], flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = MODEL_NAME.replace(":", "_").replace("/", "_")
    (OUT_DIR / f"llm_answer_study_{tag}.json").write_text(json.dumps(results, indent=2))
    with open(OUT_DIR / f"llm_answer_records_{tag}.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print("wrote", OUT_DIR / f"llm_answer_study_{tag}.json")


if __name__ == "__main__":
    main()
