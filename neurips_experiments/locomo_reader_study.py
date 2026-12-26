"""LLM reader on LoCoMo (onboarding Task 4): does evidence recall predict answer accuracy?

QUESTION
    RQ4 ("recall predicts accuracy") is shown only on the synthetic task (Table tab_llm).
    Here the exposed set E of LoCoMo cells from locomo_stream_study.py is handed to the
    paper's open reader (Qwen3.5-9B through Ollama), and its answers are scored with
    LoCoMo's token-F1 and an LLM judge, overall and split by whether the evidence turn
    was in E.

PRE-SPECIFICATION
    design/prespec_task4_reader.md. Predictions are committed separately, before any
    reader number exists for a pre-specified cell.

DESIGN (details and deviations in the pre-spec)
    - Questions: the 1,122 used in Section 5.1 (locomo_stream_study.build, unchanged).
    - Exposed sets, rebuilt with study.retain / study.select exactly as run_cell does,
      seed 20261012, k = 5:
          no_memory            nothing ("(no information available)")
          evidence_only        the evidence turn alone
          recency50_recency    recency retention K=50, recency selection
          recency50_jaccard    recency retention K=50, Jaccard selection
          recency50_dense      recency retention K=50, dense selection
          keepall_dense        keep_all, dense selection
    - Reader: llm_answer_study_ollama.py's request, byte for byte (system prompt,
      PROMPT template, think=false, temperature 0, seed 20260829, num_predict 32, first
      non-empty line scored). Only the context lines differ: each turn the reader sees
      is prefixed with its session's date ("[1:56 pm on 8 May, 2023] Caroline: ...").
      Selection runs on the plain "Speaker: text", so E is unchanged.
    - Scores: LoCoMo token-F1 (port of snap-research/locomo task_eval/evaluation.py at
      3eb6f2c) and a gemini-2.5-flash-lite judge that sees only question, gold answer
      and reply.
    - Unit: the conversation (10); percentile bootstrap over conversations, paired for
      contrasts, 2,000 resamples.

GATES (the `read` step stops at the first failure, before any LoCoMo answer is read)
    1. Retrieval reproduction: the evidence recall of each of the four retrieval cells
       equals results/naacl/locomo_stream_results.json exactly, and the rebuilt exposed
       sets give the same per-question recall as locomo_stream_study.run_cell.
    2. Reader identity (default model only): the local qwen3.5:9b digest starts with
       c97eb11d70b1.
    3. Reader reproduction (default model only): the synthetic `bounded_query` condition
       (300 prompts) gives every prediction saved in
       results/naacl/llm_answer_records_qwen3.5_9b.jsonl, and accuracy 149/300.
    Plus a context check: the longest LoCoMo prompt must fit well inside the smallest
    default Ollama context (2,048 tokens), because Ollama truncates long prompts silently.

USAGE (from the repo root, with the venv active and `ollama serve` running)
    python neurips_experiments/locomo_reader_study.py read   [--model M] [--resume]
    python neurips_experiments/locomo_reader_study.py judge  [--model M]   # GEMINI_API_KEY
    python neurips_experiments/locomo_reader_study.py report [--model M]
    python neurips_experiments/locomo_reader_study.py sheet  [--model M]   # 50-item check
    python neurips_experiments/locomo_reader_study.py agreement [--model M] # after labelling
  Common options: --out-dir DIR (default results/naacl), --conversations 0,3 (plumbing
  tests only; gate 1 always uses all 10 conversations).

OUTPUT (in --out-dir; <tag> is the model name with ":" and "/" replaced by "_")
    locomo_reader_run_<tag>.json        run config and gate results (mode "x")
    locomo_reader_records_<tag>.jsonl   one line per reader call (created with "x";
                                        appended to only with --resume)
    locomo_reader_judge_<tag>.jsonl     judge cache, one line per distinct
                                        (question, gold, reply); append-only
    locomo_reader_<tag>.json            summary (mode "x")
    locomo_reader_check_<tag>/          hand-check sheet.csv and key.json (mode "x").
                                        Do not open key.json before the sheet is labelled.
                                        The labelled copy is saved as annotated.csv;
                                        `agreement` writes agreement.json (mode "x").
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gc
import hashlib
import json
import random
import re
import string
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study  # noqa: E402
import locomo_stream_study as lss  # noqa: E402
import llm_answer_study_ollama as ollama_study  # noqa: E402
from llm_answer_study import NO_CONTEXT, PROMPT  # noqa: E402
from study import retain, select  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = lss.DATA
OUT_DIR = ROOT / "results" / "naacl"
STREAM_RESULTS = ROOT / "results" / "naacl" / "locomo_stream_results.json"
SYNTH_RECORDS = ROOT / "results" / "naacl" / "llm_answer_records_qwen3.5_9b.jsonl"
SYNTH_SUMMARY = ROOT / "results" / "naacl" / "llm_answer_study_qwen3.5_9b.json"

DEFAULT_MODEL = "qwen3.5:9b"
DEFAULT_DIGEST_PREFIX = "c97eb11d70b1"
OLLAMA = ollama_study.OLLAMA
OLLAMA_BASE = OLLAMA.rsplit("/api/", 1)[0]
SYSTEM = ollama_study.SYSTEM
READER_SEED = study.SEED          # 20260829, as in the synthetic Ollama run
NUM_PREDICT = 32
SELECTION_SEED = lss.SEED         # 20261012, as in locomo_stream_study.py
K_MEM = 50
K_RETRIEVAL = lss.K_RETRIEVAL     # 5
N_BOOT = lss.N_BOOT               # 2000
MAX_PROMPT_TOKENS = 2048 - NUM_PREDICT - 64  # margin under the smallest default context
SYNTH_CHECK_CONDITION = "bounded_query"
JUDGE_WORKERS = 8
# Deviation (added 2026-12-18, after the plumbing run, before any full-run judge call):
# gemini-2.5-flash-lite in JSON mode sometimes emits a complete JSON verdict and then
# repeats its tail ('...illes'."}\nilles'."}...'). The shared `call` then fails with
# JSONDecodeError, or times out at 120 s; at temperature 0 retries fail the same way.
# Only for such failed calls, one more request is made with an output cap and the FIRST
# complete JSON object is read. Calls that succeed are untouched. Rows recovered this
# way carry "fallback": true and are counted in the summary.
JUDGE_FALLBACK_ERRORS = ("JSONDecodeError", "timeout")
JUDGE_FALLBACK_MAX_TOKENS = 256
HAND_CHECK_QUOTAS = {("CORRECT", "f1>=0.5"): 13, ("WRONG", "f1<0.5"): 13,
                     ("CORRECT", "f1<0.5"): 12, ("WRONG", "f1>=0.5"): 12}

# name -> (retention, selection), or None for the two conditions without retrieval
CONDITIONS = {
    "no_memory": None,
    "evidence_only": None,
    "recency50_recency": ("recency", "recency"),
    "recency50_jaccard": ("recency", "jaccard"),
    "recency50_dense": ("recency", "dense"),
    "keepall_dense": ("keep_all", "dense"),
}
# name -> (a, b): reported as a minus b, paired over conversations
CONTRASTS = {
    "mixed_keepall_dense_vs_recency50_recency": ("keepall_dense", "recency50_recency"),
    "access_keepall_dense_vs_recency50_dense": ("keepall_dense", "recency50_dense"),
    "query_awareness_recency50_dense_vs_recency50_recency": ("recency50_dense", "recency50_recency"),
    "dense_vs_jaccard_recency50": ("recency50_dense", "recency50_jaccard"),
}
TEMPORAL_CATEGORY = 2

JUDGE_PROMPT = """You are grading a short answer to a question about a conversation between two people.

QUESTION: {question}
GOLD ANSWER: {gold}
GENERATED ANSWER: {prediction}

Label the generated answer CORRECT if it conveys the same information as the gold answer, and WRONG otherwise.
- Paraphrases, different wording and different date formats count as CORRECT.
- Extra detail is fine if it does not contradict the gold answer.
- If the gold answer lists several items, the generated answer is CORRECT only if it gives at least half of them.
- An answer that says the information is not available, refuses, or answers a different question is WRONG.
- A relative time ("last week", "yesterday") is WRONG when the gold answer is a date or a time period, because it cannot be checked against it.
- Do not use outside knowledge about the people.

Return JSON only: {{"label": "CORRECT" or "WRONG", "reason": "one short sentence"}}
"""


def tag_for(model: str) -> str:
    return model.replace(":", "_").replace("/", "_")


def paths(out_dir: Path, model: str) -> dict:
    t = tag_for(model)
    return {
        "run": out_dir / f"locomo_reader_run_{t}.json",
        "records": out_dir / f"locomo_reader_records_{t}.jsonl",
        "judge": out_dir / f"locomo_reader_judge_{t}.jsonl",
        "summary": out_dir / f"locomo_reader_{t}.json",
        "check_dir": out_dir / f"locomo_reader_check_{t}",
    }


def write_new(path: Path, obj) -> None:
    """Write JSON to a file that must not exist yet (never overwrite a result)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fh = open(path, "x")
    except FileExistsError:
        raise SystemExit(f"refusing to overwrite {path}")
    with fh:
        fh.write(json.dumps(obj, indent=2))


# --------------------------------------------------------------------------
# Data: questions, gold answers, session dates
# --------------------------------------------------------------------------

def attach_gold(data, convs) -> None:
    """Add c["golds"] (str gold answers) aligned with c["qs"].

    build() keeps questions in qa order after its filter, so the same filter, in the
    same order, gives the answers. Question text is not a usable key: conversation 7
    repeats question texts and conversation 1 has a category-4 and a category-5
    question with the same text."""
    for c, x in zip(convs, data):
        ids = {next(iter(t.cites)) for t in c["turns"]}
        kept = []
        for q in x["qa"]:
            ev = q.get("evidence", [])
            if q.get("category") == 5 or len(ev) != 1 or ev[0] not in ids:
                continue
            kept.append(q)
        got = [(q["question"], q["evidence"][0], q["category"]) for q in kept]
        want = [(q["question"], q["evidence"], q["category"]) for q in c["qs"]]
        if got != want:
            raise SystemExit(f"gold alignment failed in conversation {c['cid']}")
        if any(q.get("answer") is None for q in kept):
            raise SystemExit(f"missing gold answer in conversation {c['cid']}")
        c["golds"] = [str(q["answer"]) for q in kept]


def session_dates(x) -> dict:
    conv = x["conversation"]
    return {int(k.split("_")[1]): conv[k] for k in conv
            if k.startswith("session_") and k.endswith("_date_time")}


def reader_line(turn, dates: dict) -> str:
    """What the reader sees for one turn: its session date, then "Speaker: text"."""
    dia_id = next(iter(turn.cites))
    session = int(dia_id.split(":")[0][1:])
    return f"[{dates[session]}] {turn.content}"


def make_prompt(question: str, turns, dates: dict) -> str:
    ctx = "\n".join(reader_line(t, dates) for t in turns) if turns else NO_CONTEXT
    return PROMPT.format(context=ctx, question=question)


def load_convs():
    data = json.loads(DATA.read_text())
    convs, dropped = lss.build(data)
    attach_gold(data, convs)
    for c, x in zip(convs, data):
        c["dates"] = session_dates(x)
    return convs, dropped


# --------------------------------------------------------------------------
# Exposed sets and gate 1
# --------------------------------------------------------------------------

def exposed_sets(convs, retention: str, selection: str, k_mem: int = K_MEM) -> dict:
    """{cid: [selected turns per question]}, built exactly as lss.run_cell builds them:
    one generator seeded with the study seed, consumed conversation by conversation."""
    rng = random.Random(SELECTION_SEED)
    out = {}
    for c in convs:
        buf = retain(retention, c["turns"], k_mem, rng)
        rows = []
        for q in c["qs"]:
            req_ids = [it.fact_id for it in buf if q["evidence"] in it.cites]
            req = req_ids[0] if req_ids else -1
            rows.append(select(selection, buf, q["question"], K_RETRIEVAL, req, rng))
        out[c["cid"]] = rows
    return out


def all_exposed(convs) -> dict:
    out = {}
    for name, cell in CONDITIONS.items():
        if name == "no_memory":
            out[name] = {c["cid"]: [[] for _ in c["qs"]] for c in convs}
        elif name == "evidence_only":
            out[name] = {c["cid"]: [[next(t for t in c["turns"] if q["evidence"] in t.cites)]
                                    for q in c["qs"]] for c in convs}
        else:
            out[name] = exposed_sets(convs, *cell)
    return out


def recall_rows(convs, exposed_cell) -> dict:
    return {c["cid"]: [lss.cites_any(e, q["evidence"]) for q, e in zip(c["qs"], exposed_cell[c["cid"]])]
            for c in convs}


def check_retrieval(convs, exposed: dict, saved_grid: dict, run_cell=lss.run_cell) -> dict:
    """Gate 1. Raises SystemExit on any mismatch."""
    report = {}
    for name, cell in CONDITIONS.items():
        if cell is None:
            continue
        ret, sel = cell
        # Every buffer here holds at least k turns, so every exposed set has exactly k.
        if any(len(e) != K_RETRIEVAL for c in convs for e in exposed[name][c["cid"]]):
            raise SystemExit(f"gate 1: {name} has an exposed set without exactly {K_RETRIEVAL} turns")
        mine = recall_rows(convs, exposed[name])
        theirs = run_cell(convs, ret, sel, K_MEM, SELECTION_SEED)
        for c in convs:
            if mine[c["cid"]] != [r[1] for r in theirs[c["cid"]]]:
                raise SystemExit(f"gate 1: {name} exposed sets differ from run_cell "
                                 f"(conversation {c['cid']})")
        rec = lss.pooled(theirs, 1)
        saved = saved_grid[str(K_MEM)][ret][sel]["recall"]
        if rec != saved:
            raise SystemExit(f"gate 1: {name} recall {rec!r} != saved {saved!r}; stopping")
        report[name] = {"recall": rec, "saved_recall": saved, "match": True}
    for c in convs:
        if any(lss.cites_any(e, q["evidence"]) != 1 for q, e in zip(c["qs"], exposed["evidence_only"][c["cid"]])):
            raise SystemExit("gate 1: evidence_only does not contain the evidence turn")
    return report


def encode_like_stream_study(convs) -> None:
    """Fill study._EMB exactly as locomo_stream_study.main does (same texts, same sorted
    order, same batch size), so dense selection reproduces the committed cells."""
    from sentence_transformers import SentenceTransformer

    texts = sorted({t.content for c in convs for t in c["turns"]}
                   | {o.content for c in convs for o in c["obs"]}
                   | {q["question"] for c in convs for q in c["qs"]})
    model = SentenceTransformer(lss.MODEL_NAME)
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    study._EMB = {t: np.asarray(v, dtype=np.float32) for t, v in zip(texts, vecs)}
    del model, vecs
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass
    print(f"encoded {len(texts)} texts with {lss.MODEL_NAME}", flush=True)


# --------------------------------------------------------------------------
# Reader (Ollama)
# --------------------------------------------------------------------------

def request_body(model: str, prompt: str) -> bytes:
    """Byte-identical to llm_answer_study_ollama.ask's request."""
    return json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": READER_SEED, "num_predict": NUM_PREDICT},
    }).encode()


def chat(model: str, prompt: str) -> dict:
    req = urllib.request.Request(OLLAMA, data=request_body(model, prompt),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def first_line(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[0] if lines else ""


def prompt_tokens(resp: dict) -> int:
    return int(resp.get("prompt_eval_count", 0)) + int(resp.get("prompt_eval_cached_count", 0) or 0)


def ollama_get(path: str) -> dict:
    with urllib.request.urlopen(OLLAMA_BASE + path, timeout=30) as r:
        return json.loads(r.read())


def model_digest(model: str, tags: dict) -> str:
    for m in tags.get("models", []):
        if m.get("name") == model or m.get("model") == model:
            return m["digest"]
    raise SystemExit(f"model {model} is not pulled in this Ollama (ollama pull {model})")


def check_digest(model: str, digest: str) -> dict:
    """Gate 2 (default model only)."""
    if model != DEFAULT_MODEL:
        return {"checked": False, "reason": f"model is not {DEFAULT_MODEL}"}
    if not digest.startswith(DEFAULT_DIGEST_PREFIX):
        raise SystemExit(f"gate 2: {model} digest {digest[:12]} != {DEFAULT_DIGEST_PREFIX}; stopping")
    return {"checked": True, "digest": digest, "match": True}


def compare_synthetic(predictions: list, saved_rows: list, saved_accuracy: float) -> dict:
    """Gate 3 comparison. predictions are (episode_id, question_id, pred, correct)."""
    if len(predictions) != len(saved_rows):
        raise SystemExit("gate 3: number of synthetic predictions differs from the saved run")
    diffs = [(p, s) for p, s in zip(predictions, saved_rows)
             if (p[0], p[1], p[2]) != (s["episode_id"], s["question_id"], s["prediction"])]
    acc = sum(p[3] for p in predictions) / len(predictions)
    if diffs or acc != saved_accuracy:
        ex = [{"episode": s["episode_id"], "question": s["question_id"], "saved": s["prediction"],
               "now": p[2]} for p, s in diffs[:5]]
        raise SystemExit(f"gate 3: reader does not reproduce the saved synthetic run "
                         f"({len(diffs)} predictions differ, accuracy {acc} vs {saved_accuracy}); "
                         f"first differences: {ex}; stopping")
    return {"checked": True, "condition": SYNTH_CHECK_CONDITION, "n": len(predictions),
            "accuracy": acc, "saved_accuracy": saved_accuracy, "predictions_identical": True}


def check_synthetic_reader(model: str) -> dict:
    """Gate 3 (default model only): rerun one synthetic condition of the paper's Qwen run."""
    if model != DEFAULT_MODEL:
        return {"checked": False, "reason": f"model is not {DEFAULT_MODEL}; numbers are not "
                                            "comparable with the paper's Qwen results"}
    from llm_answer_study import N_EPISODES, build_conditions, normalize
    from study import DISTRACTOR_DENSITY, SEED, generate_episode_set

    episodes = generate_episode_set(N_EPISODES, SEED, distractor_density=DISTRACTOR_DENSITY)
    conds, keys = build_conditions(episodes)
    saved_rows = [json.loads(ln) for ln in SYNTH_RECORDS.read_text().splitlines()]
    saved_rows = [r for r in saved_rows if r["condition"] == SYNTH_CHECK_CONDITION]
    saved_acc = json.loads(SYNTH_SUMMARY.read_text())["conditions"][SYNTH_CHECK_CONDITION]["answer_accuracy"]
    preds = []
    t0 = time.time()
    for (prompt, gold, _), (eid, qid) in zip(conds[SYNTH_CHECK_CONDITION], keys):
        pred = first_line(chat(model, prompt)["message"]["content"])
        preds.append((eid, qid, pred, int(normalize(pred) == normalize(gold))))
    out = compare_synthetic(preds, saved_rows, saved_acc)
    out["seconds"] = round(time.time() - t0, 1)
    return out


# --------------------------------------------------------------------------
# read
# --------------------------------------------------------------------------

def run_config(model: str, conversations: list, n_questions: int, digest: str, ollama_version: str) -> dict:
    return {
        "dataset": "LoCoMo (locomo10.json, snap-research/locomo, CC BY-NC 4.0)",
        "question_filter": "categories 1-4, exactly one evidence turn (locomo_stream_study.build)",
        "conversations": conversations, "n_questions": n_questions,
        "conditions": {k: (list(v) if v else None) for k, v in CONDITIONS.items()},
        "k_memory": K_MEM, "k_retrieval": K_RETRIEVAL, "selection_seed": SELECTION_SEED,
        "dense_model": lss.MODEL_NAME,
        "model": model, "model_digest": digest, "ollama_version": ollama_version,
        "backend": "ollama /api/chat",
        "decoding": f"temperature 0, think=false, num_predict={NUM_PREDICT}, seed {READER_SEED}, "
                    "first non-empty line scored",
        "system_prompt": SYSTEM, "prompt_template": PROMPT, "no_context": NO_CONTEXT,
        "context_line": "[<session date_time>] <Speaker>: <text>, in selection order",
        "plumbing_only": model != DEFAULT_MODEL or len(conversations) != 10,
    }


def cmd_read(args) -> None:
    p = paths(args.out_dir, args.model)
    convs, dropped = load_convs()
    nq_all = sum(len(c["qs"]) for c in convs)
    print(f"{len(convs)} conversations, {nq_all} questions ({dropped} dropped)", flush=True)

    # Gate 1 always runs on all ten conversations.
    encode_like_stream_study(convs)
    exposed = all_exposed(convs)
    gate1 = check_retrieval(convs, exposed, json.loads(STREAM_RESULTS.read_text())["grid"])
    print("gate 1 passed:", {k: round(v["recall"], 4) for k, v in gate1.items()}, flush=True)

    version = ollama_get("/api/version").get("version", "unknown")
    digest = model_digest(args.model, ollama_get("/api/tags"))
    gate2 = check_digest(args.model, digest)
    print("gate 2:", gate2, flush=True)
    gate3 = check_synthetic_reader(args.model)
    print("gate 3:", gate3, flush=True)

    chosen = [c for c in convs if args.conversations is None or c["cid"] in args.conversations]
    nq = sum(len(c["qs"]) for c in chosen)
    jobs = []
    for name in CONDITIONS:
        for c in chosen:
            for qi, (q, e) in enumerate(zip(c["qs"], exposed[name][c["cid"]])):
                jobs.append((name, c, qi, q, e, make_prompt(q["question"], e, c["dates"])))

    longest = max(jobs, key=lambda j: len(j[5]))
    ntok = prompt_tokens(chat(args.model, longest[5]))
    if ntok > MAX_PROMPT_TOKENS:
        raise SystemExit(f"context check: longest prompt is {ntok} tokens (> {MAX_PROMPT_TOKENS}); stopping")
    print(f"context check passed: longest prompt {ntok} tokens", flush=True)

    config = run_config(args.model, [c["cid"] for c in chosen], nq, digest, version)
    run = {"config": config, "gates": {"retrieval_reproduction": gate1, "reader_identity": gate2,
                                       "reader_reproduction": gate3,
                                       "context_check": {"longest_prompt_tokens": ntok,
                                                         "limit": MAX_PROMPT_TOKENS}}}
    done = set()
    if args.resume:
        if not p["run"].exists():
            raise SystemExit(f"--resume: {p['run']} not found")
        old = json.loads(p["run"].read_text())["config"]
        if old != config:
            diff = sorted(k for k in set(old) | set(config) if old.get(k) != config.get(k))
            raise SystemExit(f"--resume: config differs from the original run in {diff}; stopping")
        for ln in p["records"].read_text().splitlines():
            r = json.loads(ln)
            done.add((r["condition"], r["cid"], r["q_index"]))
        fh = open(p["records"], "a")
    else:
        write_new(p["run"], run)
        try:
            fh = open(p["records"], "x")
        except FileExistsError:
            raise SystemExit(f"{p['records']} exists; use --resume to continue that run")

    todo = [j for j in jobs if (j[0], j[1]["cid"], j[2]) not in done]
    print(f"{len(todo)} reader calls to make ({len(done)} already done)", flush=True)
    t0 = time.time()
    with fh:
        for i, (name, c, qi, q, e, prompt) in enumerate(todo, 1):
            t = time.time()
            resp = chat(args.model, prompt)
            ntok = prompt_tokens(resp)
            if ntok > MAX_PROMPT_TOKENS:
                raise SystemExit(f"prompt of {ntok} tokens for {name} {c['cid']}:{qi}; stopping")
            raw = resp["message"]["content"]
            fh.write(json.dumps({
                "condition": name, "cid": c["cid"], "q_index": qi, "category": q["category"],
                "question": q["question"], "gold": c["golds"][qi], "evidence": q["evidence"],
                "exposed": [next(iter(t_.cites)) for t_ in e],
                "evidence_present": lss.cites_any(e, q["evidence"]),
                "prediction": first_line(raw), "raw_reply": raw,
                "done_reason": resp.get("done_reason"), "prompt_tokens": ntok,
                "eval_count": resp.get("eval_count"), "seconds": round(time.time() - t, 3),
            }) + "\n")
            fh.flush()
            if i % 100 == 0 or i == len(todo):
                rate = (time.time() - t0) / i
                print(f"  {i}/{len(todo)}  {rate:.2f} s/call  eta {rate * (len(todo) - i) / 60:.0f} min",
                      flush=True)
    print(f"wrote {p['records']}")


# --------------------------------------------------------------------------
# Scoring: LoCoMo token-F1 (port of task_eval/evaluation.py, commit 3eb6f2c)
# --------------------------------------------------------------------------

_PUNCT = set(string.punctuation)
_STEMMER = None


def _stem(w: str) -> str:
    global _STEMMER
    if _STEMMER is None:
        from nltk.stem import PorterStemmer
        _STEMMER = PorterStemmer()
    return _STEMMER.stem(w)


def normalize_answer(s: str) -> str:
    """LoCoMo's normalize_answer: drop commas, lowercase, strip punctuation, drop
    a/an/the/and, collapse whitespace."""
    s = s.replace(",", "")
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    return " ".join(s.split())


def f1_score(prediction: str, ground_truth: str) -> float:
    p = [_stem(w) for w in normalize_answer(prediction).split()]
    g = [_stem(w) for w in normalize_answer(ground_truth).split()]
    same = sum((Counter(p) & Counter(g)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def f1_multi(prediction: str, ground_truth: str) -> float:
    preds = [x.strip() for x in prediction.split(",")]
    golds = [x.strip() for x in ground_truth.split(",")]
    return float(np.mean([max(f1_score(p, g) for p in preds) for g in golds]))


def locomo_f1(prediction: str, gold: str, category: int) -> float:
    """eval_question_answering's per-question score for categories 1-4."""
    gold = str(gold)
    if category == 3:
        gold = gold.split(";")[0].strip()
    if category in (2, 3, 4):
        return float(f1_score(prediction, gold))
    if category == 1:
        return f1_multi(prediction, gold)
    raise ValueError(f"category {category} is not scored here")


def abstains(prediction: str) -> bool:
    """LoCoMo's own test for a 'no answer' reply (used there for category 5)."""
    p = prediction.lower()
    return "no information available" in p or "not mentioned" in p


# --------------------------------------------------------------------------
# judge
# --------------------------------------------------------------------------

def triple_key(question: str, gold: str, prediction: str) -> str:
    return hashlib.sha256(json.dumps([question, gold, prediction]).encode()).hexdigest()


def load_jsonl(path: Path) -> list:
    return [json.loads(ln) for ln in path.read_text().splitlines()] if path.exists() else []


def judge_index(path: Path) -> dict:
    return {r["key"]: r for r in load_jsonl(path) if r.get("ok")}


def first_json_object(text: str):
    """The first complete JSON value in `text`; anything after it is ignored."""
    return json.JSONDecoder().raw_decode(text.lstrip())[0]


def call_capped(key: str, prompt: str, c, model: str) -> dict:
    """One judge request with an output cap, parsed with first_json_object (see
    JUDGE_FALLBACK_ERRORS). Same endpoint, prompt, temperature and JSON mode as `call`."""
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                                            "maxOutputTokens": JUDGE_FALLBACK_MAX_TOKENS}}).encode()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json",
                                                          "x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=120, context=c) as r:
            d = json.load(r)
        cand = d["candidates"][0]
        parsed = first_json_object(cand["content"]["parts"][0]["text"])
        return {"ok": True, "parsed": parsed, "model_version": d.get("modelVersion"),
                "finish_reason": cand.get("finishReason")}
    except Exception as e:  # noqa: BLE001 -- recorded, the row stays failed
        return {"ok": False, "error": f"fallback {type(e).__name__}"}


def cmd_judge(args) -> None:
    from locomo_provenance_validation import MODEL as JUDGE_MODEL, call, ctx, load_key

    p = paths(args.out_dir, args.model)
    records = load_jsonl(p["records"])
    if not records:
        raise SystemExit(f"no records in {p['records']}; run `read` first")
    have = judge_index(p["judge"])
    todo = {}
    for r in records:
        if not r["prediction"]:
            continue  # an empty reply is scored WRONG without a judge call
        k = triple_key(r["question"], r["gold"], r["prediction"])
        if k not in have:
            todo[k] = (r["question"], r["gold"], r["prediction"])
    print(f"{len(todo)} distinct (question, gold, reply) triples to judge "
          f"({len(have)} cached) with {JUDGE_MODEL}", flush=True)
    key, c = load_key(), ctx()

    def one(item):
        k, (q, g, pred) = item
        prompt = JUDGE_PROMPT.format(question=q, gold=g, prediction=pred)
        res = call(key, prompt, c)
        fallback = False
        if not res["ok"] and res.get("error") in JUDGE_FALLBACK_ERRORS:
            res, fallback = call_capped(key, prompt, c, JUDGE_MODEL), True
        label = None
        if res["ok"]:
            parsed = res["parsed"] if isinstance(res["parsed"], dict) else {}
            label = str(parsed.get("label", "")).strip().upper()
            if label not in ("CORRECT", "WRONG"):
                res = {"ok": False, "error": f"bad label {label!r}",
                       "model_version": res.get("model_version")}
        return {"key": k, "judge_model": JUDGE_MODEL, "ok": res["ok"], "label": label if res["ok"] else None,
                "reason": res.get("parsed", {}).get("reason") if res["ok"] else None,
                "model_version": res.get("model_version"), "error": res.get("error"),
                **({"fallback": True, "finish_reason": res.get("finish_reason")} if fallback else {})}

    with open(p["judge"], "a") as fh, cf.ThreadPoolExecutor(JUDGE_WORKERS) as ex:
        for i, row in enumerate(ex.map(one, todo.items()), 1):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if i % 200 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    failed = len(todo) - len(judge_index(p["judge"])) + len(have)
    print(f"wrote {p['judge']} ({max(failed, 0)} failed calls; rerun `judge` to retry them)")


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def score_records(records: list, judged: dict) -> list:
    out = []
    for r in records:
        s = dict(r)
        s["f1"] = locomo_f1(r["prediction"], r["gold"], r["category"])
        if not r["prediction"]:
            s["judge"] = 0
        else:
            j = judged.get(triple_key(r["question"], r["gold"], r["prediction"]))
            s["judge"] = None if j is None else int(j["label"] == "CORRECT")
        s["abstain"] = int(abstains(r["prediction"]))
        out.append(s)
    return out


def per_conv(rows: list, field: str, keep=lambda r: True) -> dict:
    """{cid: [values]} over rows passing `keep` with a non-missing value."""
    out: dict = {}
    for r in rows:
        if keep(r) and r[field] is not None:
            out.setdefault(r["cid"], []).append(r[field])
    return out


def mean_ci(pc: dict, seed: int = 1):
    vals = [v for vs in pc.values() for v in vs]
    if not vals:
        return {"mean": None, "n": 0, "ci95": None}
    keys = sorted(pc)
    rng = random.Random(seed)
    stats = []
    for _ in range(N_BOOT):
        pooled = [v for _ in keys for v in pc[keys[rng.randrange(len(keys))]]]
        if pooled:
            stats.append(sum(pooled) / len(pooled))
    return {"mean": sum(vals) / len(vals), "n": len(vals),
            "ci95": [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]}


def paired_contrast(a: dict, b: dict, seed: int = 2):
    """mean(a) - mean(b) over the same questions, bootstrapping conversations."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"diff": None, "ci95": None}

    def d(ks):
        va = [v for k in ks for v in a[k]]
        vb = [v for k in ks for v in b[k]]
        return sum(va) / len(va) - sum(vb) / len(vb)

    rng = random.Random(seed)
    stats = [d([keys[rng.randrange(len(keys))] for _ in keys]) for _ in range(N_BOOT)]
    return {"diff": d(keys), "ci95": [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]}


def summarize_group(rows: list) -> dict:
    out = {"n": len(rows), "evidence_recall": mean_ci(per_conv(rows, "evidence_present"))}
    for metric in ("f1", "judge"):
        out[metric] = {
            "all": mean_ci(per_conv(rows, metric)),
            "evidence_present": mean_ci(per_conv(rows, metric, lambda r: r["evidence_present"] == 1)),
            "evidence_absent": mean_ci(per_conv(rows, metric, lambda r: r["evidence_present"] == 0)),
        }
    out["abstain_rate"] = sum(r["abstain"] for r in rows) / len(rows) if rows else None
    out["n_judge_missing"] = sum(r["judge"] is None for r in rows)
    out["n_truncated"] = sum(r["done_reason"] == "length" for r in rows)
    out["max_prompt_tokens"] = max((r["prompt_tokens"] for r in rows), default=None)
    return out


def build_summary(run: dict, scored: list) -> dict:
    by_cond = {name: [r for r in scored if r["condition"] == name] for name in CONDITIONS}
    out = {"config": run["config"], "gates": run["gates"],
           "scoring": {"f1": "LoCoMo token-F1 (snap-research/locomo task_eval/evaluation.py @ 3eb6f2c: "
                             "Porter stem, drop a/an/the/and and punctuation; category 1 split on ','; "
                             "category 3 gold cut at ';')",
                       "judge_prompt": JUDGE_PROMPT,
                       "abstain": "reply contains 'no information available' or 'not mentioned'"},
           "conditions": {}, "contrasts": {}}
    try:
        import nltk
        out["scoring"]["nltk_version"] = nltk.__version__
    except ImportError:
        pass
    for name, rows in by_cond.items():
        if not rows:
            continue
        res = summarize_group(rows)
        res["temporal"] = summarize_group([r for r in rows if r["category"] == TEMPORAL_CATEGORY])
        res["non_temporal"] = summarize_group([r for r in rows if r["category"] != TEMPORAL_CATEGORY])
        res["by_category"] = {str(k): summarize_group([r for r in rows if r["category"] == k])
                              for k in sorted({r["category"] for r in rows})}
        out["conditions"][name] = res
    for cname, (a, b) in CONTRASTS.items():
        if not by_cond[a] or not by_cond[b]:
            continue
        out["contrasts"][cname] = {}
        for metric in ("evidence_present", "f1", "judge"):
            ra = {(r["cid"], r["q_index"]): r[metric] for r in by_cond[a]}
            rb = {(r["cid"], r["q_index"]): r[metric] for r in by_cond[b]}
            common = sorted(k for k in ra if k in rb and ra[k] is not None and rb[k] is not None)
            pa, pb = {}, {}
            for k in common:
                pa.setdefault(k[0], []).append(ra[k])
                pb.setdefault(k[0], []).append(rb[k])
            out["contrasts"][cname][metric] = dict(paired_contrast(pa, pb), n=len(common))
    return out


def cmd_report(args) -> None:
    p = paths(args.out_dir, args.model)
    run = json.loads(p["run"].read_text())
    records = load_jsonl(p["records"])
    n_expected = run["config"]["n_questions"] * len(CONDITIONS)
    if len(records) != n_expected:
        raise SystemExit(f"{len(records)} records, expected {n_expected}; finish `read` first")
    scored = score_records(records, judge_index(p["judge"]))
    missing = sum(r["judge"] is None for r in scored)
    if missing and not run["config"]["plumbing_only"]:
        raise SystemExit(f"{missing} replies have no judge label; rerun `judge` before `report` "
                         "(the summary cannot be overwritten later)")
    summary = build_summary(run, scored)
    used = {triple_key(r["question"], r["gold"], r["prediction"]) for r in records if r["prediction"]}
    judged = judge_index(p["judge"])
    summary["judge_fallback"] = {
        "n_distinct_judged": len(used),
        "n_fallback": sum(1 for k in used if judged.get(k, {}).get("fallback")),
        "by_condition": {name: sum(1 for r in records if r["condition"] == name and r["prediction"]
                                   and judged.get(triple_key(r["question"], r["gold"], r["prediction"]),
                                                  {}).get("fallback"))
                         for name in CONDITIONS},
        "rule": "first complete JSON object of a capped retry, only after JSONDecodeError/timeout",
        "max_output_tokens": JUDGE_FALLBACK_MAX_TOKENS}
    write_new(p["summary"], summary)
    print(f"wrote {p['summary']}")
    print(f"judge fallback: {summary['judge_fallback']['n_fallback']} distinct triples; replies by condition "
          f"{summary['judge_fallback']['by_condition']}")
    print(f"{'condition':<20}{'recall':>8}{'F1':>8}{'judge':>8}{'judge|E':>9}{'judge|~E':>9}{'temp.judge':>11}")
    for name, r in summary["conditions"].items():
        f = lambda x: "    -" if x["mean"] is None else f"{x['mean'] * 100:5.1f}"
        print(f"{name:<20}{f(r['evidence_recall']):>8}{f(r['f1']['all']):>8}{f(r['judge']['all']):>8}"
              f"{f(r['judge']['evidence_present']):>9}{f(r['judge']['evidence_absent']):>9}"
              f"{f(r['temporal']['judge']['all']):>11}")


# --------------------------------------------------------------------------
# sheet: 50 judge decisions for a hand check
# --------------------------------------------------------------------------

def f1_band(f1: float) -> str:
    return "f1>=0.5" if f1 >= 0.5 else "f1<0.5"


def sample_hand_check(scored: list, seed: int = SELECTION_SEED) -> list:
    """Distinct (question, gold, reply) triples, stratified by judge label x F1 band,
    HAND_CHECK_QUOTAS per stratum, shuffled. Returns dicts with the stratum."""
    pool: dict = {}
    for r in scored:
        if r["judge"] is None or not r["prediction"]:
            continue
        k = triple_key(r["question"], r["gold"], r["prediction"])
        stratum = ("CORRECT" if r["judge"] else "WRONG", f1_band(r["f1"]))
        pool.setdefault(stratum, {})[k] = {"key": k, "question": r["question"], "gold": r["gold"],
                                           "prediction": r["prediction"], "category": r["category"],
                                           "f1": r["f1"], "judge_label": stratum[0],
                                           "stratum": list(stratum)}
    rng = random.Random(seed)
    items = []
    for stratum, quota in HAND_CHECK_QUOTAS.items():
        cands = [pool.get(stratum, {})[k] for k in sorted(pool.get(stratum, {}))]
        picked = rng.sample(cands, min(quota, len(cands)))
        for it in picked:
            it["stratum_size"] = len(cands)
        items.extend(picked)
    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["item"] = i
    return items


def fallback_keys(judge_path: Path) -> set:
    """Triple keys whose judge label came from the capped retry (JUDGE_FALLBACK_ERRORS)."""
    return {k for k, r in judge_index(judge_path).items() if r.get("fallback")}


def add_fallback_items(items: list, scored: list, fb_keys: set, seed: int = SELECTION_SEED) -> list:
    """Every fallback-judged triple is checked by hand too (suggested by the co-author,
    2026-12-18). The stratified sample is drawn first and is unchanged; fallback triples not
    already in it are added, then the whole sheet is shuffled and renumbered so the
    annotator cannot tell the two sets apart."""
    for it in items:
        it["set"] = "stratified"
        it["fallback"] = it["key"] in fb_keys
    have = {it["key"] for it in items}
    extra = {}
    for r in scored:
        if not r["prediction"]:
            continue
        k = triple_key(r["question"], r["gold"], r["prediction"])
        if k in fb_keys and k not in have and k not in extra and r["judge"] is not None:
            extra[k] = {"key": k, "question": r["question"], "gold": r["gold"], "prediction": r["prediction"],
                        "category": r["category"], "f1": r["f1"],
                        "judge_label": "CORRECT" if r["judge"] else "WRONG",
                        "stratum": None, "set": "fallback", "fallback": True}
    out = items + [extra[k] for k in sorted(extra)]
    random.Random(seed + 1).shuffle(out)
    for i, it in enumerate(out, 1):
        it["item"] = i
    return out


def cmd_sheet(args) -> None:
    p = paths(args.out_dir, args.model)
    scored = score_records(load_jsonl(p["records"]), judge_index(p["judge"]))
    missing = sum(r["judge"] is None for r in scored)
    if missing:
        raise SystemExit(f"{missing} replies have no judge label; rerun `judge` first")
    items = add_fallback_items(sample_hand_check(scored), scored, fallback_keys(p["judge"]))
    d = p["check_dir"]
    d.mkdir(parents=True, exist_ok=True)
    try:
        fh = open(d / "sheet.csv", "x", newline="")
    except FileExistsError:
        raise SystemExit(f"refusing to overwrite {d / 'sheet.csv'}")
    with fh:
        w = csv.writer(fh)
        w.writerow(["item", "question", "gold_answer", "generated_answer", "label", "note"])
        for it in items:
            w.writerow([it["item"], it["question"], it["gold"], it["prediction"], "", ""])
    write_new(d / "key.json", {"items": items, "quotas": {"|".join(k): v for k, v in HAND_CHECK_QUOTAS.items()}})
    print(f"wrote {d / 'sheet.csv'} ({len(items)} items). Label each CORRECT or WRONG using the judge's "
          f"rubric (JUDGE_PROMPT), save the filled copy as {d / 'annotated.csv'}, and do not open key.json.")


def cmd_agreement(args) -> None:
    d = paths(args.out_dir, args.model)["check_dir"]
    res = hand_check_agreement(d / "annotated.csv", d / "key.json")
    write_new(d / "agreement.json", res)
    print(f"wrote {d / 'agreement.json'}: raw {res['raw_agreement']:.3f}, "
          f"weighted {res['weighted_agreement']:.3f} (n={res['n']})")


def hand_check_agreement(annotated: Path, key: Path) -> dict:
    labels = {}
    with open(annotated, newline="") as fh:
        for row in csv.DictReader(fh):
            lab = row["label"].strip().upper()
            if lab not in ("CORRECT", "WRONG"):
                raise SystemExit(f"hand check: item {row['item']} has label {row['label']!r}")
            labels[int(row["item"])] = lab
    all_items = json.loads(key.read_text())["items"]
    if set(labels) != {it["item"] for it in all_items}:
        raise SystemExit("hand check: annotated items do not match the key")
    items = [it for it in all_items if it.get("set", "stratified") == "stratified"]
    fb = [it for it in all_items if it.get("fallback")]
    strata: dict = {}
    for it in items:
        s = "|".join(it["stratum"])
        st = strata.setdefault(s, {"n": 0, "agree": 0, "size": it["stratum_size"]})
        st["n"] += 1
        st["agree"] += int(labels[it["item"]] == it["judge_label"])
    total = sum(s["size"] for s in strata.values())
    return {"n": len(items),
            "raw_agreement": sum(s["agree"] for s in strata.values()) / len(items),
            "weighted_agreement": sum(s["size"] / total * s["agree"] / s["n"] for s in strata.values()),
            "strata": strata,
            "fallback": {"n": len(fb),
                         "agree": sum(int(labels[it["item"]] == it["judge_label"]) for it in fb),
                         "judge_labels": dict(Counter(it["judge_label"] for it in fb))}}


# --------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["read", "judge", "report", "sheet", "agreement"])
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama reader model (default {DEFAULT_MODEL})")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--conversations", type=lambda s: [int(x) for x in s.split(",")], default=None,
                    help="comma-separated conversation indices (plumbing tests only)")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted `read`")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    {"read": cmd_read, "judge": cmd_judge, "report": cmd_report, "sheet": cmd_sheet,
     "agreement": cmd_agreement}[args.step](args)


if __name__ == "__main__":
    main()
