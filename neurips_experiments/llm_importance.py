"""L4: LLM importance score for a single turn (design: results/learned/prespec/L1_learned_retention.md).

The model sees ONE turn and never a question. Prompt and model are fixed by the pre-spec:
qwen3.5:9b via Ollama, temperature 0, "How likely is it that this message will matter in a later
conversation? Answer 1-10." Thinking is disabled so the reply is the number only.

    python neurips_experiments/llm_importance.py throughput   # times a train-split sample only
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "qwen3.5:9b"
URL = "http://localhost:11434/api/chat"
PROMPT = ("How likely is it that this message will matter in a later conversation? Answer 1-10.\n\n"
          "Message:\n{turn}\n\nAnswer with a single integer from 1 to 10.")
MAX_CHARS = 2000  # long turns are cut to their first 2000 characters (recorded in the output)


def score_turn(text: str, timeout: float = 120.0) -> tuple[int | None, str]:
    body = {"model": MODEL, "stream": False, "think": False,
            "options": {"temperature": 0, "seed": 0, "num_predict": 8},
            "messages": [{"role": "user", "content": PROMPT.format(turn=text[:MAX_CHARS])}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        reply = json.loads(r.read())["message"]["content"]
    m = re.search(r"\b(10|[1-9])\b", reply)
    return (int(m.group(1)) if m else None), reply


def throughput(n: int = 200, workers: int = 4):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import random
    import longmemeval_stream_study as L
    root = Path(__file__).resolve().parent.parent
    split = json.loads((root / "results" / "learned" / "longmemeval_split.json").read_text())
    train = set(split["train"])
    turns = [t.content for q in L.build(L.load()) if q["qid"] in train for t in q["turns"]]
    sample = random.Random(0).sample(turns, n)
    score_turn("warm-up")  # load the model before timing
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(score_turn, sample))
    dt = time.time() - t0
    parsed = sum(s is not None for s, _ in res)
    print(f"{n} train turns, {workers} workers: {dt:.1f} s, {n/dt:.2f} turns/s, parsed {parsed}/{n}")
    print("example replies:", [r for _, r in res[:5]])
    return n / dt, parsed / n


if __name__ == "__main__":
    {"throughput": throughput}[sys.argv[1]]()
