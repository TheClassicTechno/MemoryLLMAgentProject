"""Answer accuracy for the frozen retention rules (design: results/learned/prespec/L2_answer_accuracy.md).

    python neurips_experiments/learned_retention_answers.py run

Reader: qwen3.5:9b (Ollama). Primary judge: gpt-4o-2024-08-06 with the official LongMemEval
judge prompts, copied verbatim below from xiaowu0162/LongMemEval, src/evaluation/evaluate_qa.py
(commit 9e0b455f4ef0e2ab8f2e582289761153549043fc, file SHA-256
ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251, lines 24-43).
Secondary judge: the same prompts with qwen3.5:9b.
The OpenAI key is read from the environment or ./.env and never printed or stored.
OUTPUT
    results/learned/answer_accuracy.json, results/learned/answer_accuracy_records.jsonl (mode "x")
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study  # noqa: E402
import longmemeval_stream_study as L  # noqa: E402
import learned_retention as lr  # noqa: E402
import learned_retention_study as S  # noqa: E402
import learned_retention_test as T  # noqa: E402
import retention_ext as rx  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "learned" / "answer_accuracy.json"
OUT_REC = ROOT / "results" / "learned" / "answer_accuracy_records.jsonl"
TEST_RES = ROOT / "results" / "learned" / "learned_retention_test.json"
K = 50
READER = "qwen3.5:9b"
JUDGE = "gpt-4o-2024-08-06"
OLLAMA = "http://localhost:11434/api/chat"
SYSTEM = ("Answer the question using only the conversation excerpts below. If they do not contain the "
          "answer, say that you do not know. Be brief.")
NUM_CTX = 16384
CONDITIONS = ["C1_recency", "C2_user_recency", "C3_learned_L1", "C4_future_oracle", "C5_evidence_only"]
BOOT_SEED = 20261214
N_BOOT = 2000


# ---- official LongMemEval judge prompt (verbatim) -------------------------------------------
def get_anscheck_prompt(task, question, answer, response, abstention=False):
    if not abstention:
        if task in ['single-session-user', 'single-session-assistant', 'multi-session']:
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'temporal-reasoning':
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'knowledge-update':
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'single-session-preference':
            template = "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        else:
            raise NotImplementedError
    else:
        template = "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."
        prompt = template.format(question, answer, response) 
    return prompt
# ---- end of verbatim copy ---------------------------------------------------------------------


def openai_key():
    k = os.environ.get("OPENAI_API_KEY")
    if not k:
        for line in (ROOT / ".env").read_text().splitlines() if (ROOT / ".env").exists() else []:
            if line.startswith("OPENAI_API_KEY="):
                k = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not k:
        raise SystemExit("OPENAI_API_KEY not found")
    return k


def _post(url, body, headers, timeout=300, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as e:  # rate limits / transient errors: exponential backoff
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def ollama_chat(messages, num_predict):
    body = {"model": READER, "messages": messages, "stream": False, "think": False,
            "options": {"temperature": 0, "seed": 0, "num_predict": num_predict, "num_ctx": NUM_CTX}}
    r = _post(OLLAMA, body, {"Content-Type": "application/json"})
    return r["message"]["content"], r.get("prompt_eval_count")


def judge_openai(prompt, key):
    body = {"model": JUDGE, "messages": [{"role": "user", "content": prompt}], "n": 1,
            "temperature": 0, "max_tokens": 10}
    r = _post("https://api.openai.com/v1/chat/completions", body,
              {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    return r["choices"][0]["message"]["content"].strip()


def judge_local(prompt):
    return ollama_chat([{"role": "user", "content": prompt}], 10)[0].strip()


def turn_dates(raw):
    """Per question id: the session date of every turn, in L.build's stream order."""
    out = {}
    for x in raw:
        if x["question_id"].endswith("_abs"):
            continue
        order = sorted(range(len(x["haystack_sessions"])), key=lambda i: x["haystack_dates"][i])
        out[x["question_id"]] = [x["haystack_dates"][si] for si in order for _ in x["haystack_sessions"][si]]
    return out


def reader_prompt(excerpts, dates, q):
    lines = [f"[{dates[t.fact_id]}] {t.content}" for t in sorted(excerpts, key=lambda t: t.fact_id)]
    return "\n".join(lines) + f"\n\nCurrent date: {q['question_date']}\nQuestion: {q['question']}"


def boot_diff(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(d), size=(N_BOOT, len(d)))
    s = d[idx].mean(1)
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]}


def run():
    for p in (OUT, OUT_REC):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    key = openai_key()
    t0 = time.time()
    raw = L.load()
    meta = {x["question_id"]: x for x in raw}
    dates = turn_dates(raw)
    val = json.loads(T.VAL.read_text())
    qs, split, by_id, emb = T.load_all()
    for q in qs:  # dates align with the stream
        assert len(dates[q["qid"]]) == len(q["turns"]), q["qid"]
    test_ids = set(split["test"])
    t_qs = [q for q in qs if q["qid"] in test_ids]
    clean = set(split["test_clean"])

    # frozen rules; refit must reproduce the L1 test strict retention at K
    scorers = T.fit_rules([by_id[i] for i in split["train"]], emb, val)(emb)
    l1 = S.cached_rule(scorers["L1"])
    bufs = {
        "C1_recency": None, "C2_user_recency": [lr.user_recency(q["turns"], K) for q in t_qs],
        "C3_learned_L1": [l1(q["turns"], K) for q in t_qs],
        "C4_future_oracle": [rx.future_oracle(q["turns"], K, [set(q["evidence"])]) for q in t_qs],
    }
    rng = random.Random(L.SEED)
    rec_all = [study.retain("recency", q["turns"], K, rng) for q in qs]  # same call order as committed
    bufs["C1_recency"] = [b for b, q in zip(rec_all, qs) if q["qid"] in test_ids]
    committed = json.loads(TEST_RES.read_text())["longmemeval"]["L1"]["test_all"][str(K)]["strict"]
    got = float(np.mean([S.strict(b, q["evidence"]) for b, q in zip(bufs["C3_learned_L1"], t_qs)]))
    assert abs(got - committed) < 1e-12, (got, committed)

    excerpts = {}
    for c in CONDITIONS[:4]:
        r = random.Random(L.SEED)
        excerpts[c] = [study.select("dense", b, q["question"], L.K_RETRIEVAL, -1, r) for b, q in zip(bufs[c], t_qs)]
    excerpts["C5_evidence_only"] = [rx.oracle_select_multi(q["turns"], q["evidence"], L.K_RETRIEVAL) for q in t_qs]

    records = []
    with OUT_REC.open("x") as fh:
        for c in CONDITIONS:
            for q, ex in zip(t_qs, excerpts[c]):
                m = meta[q["qid"]]
                prompt = reader_prompt(ex, dates[q["qid"]], m)
                reply, n_tok = ollama_chat([{"role": "system", "content": SYSTEM},
                                            {"role": "user", "content": prompt}], 128)
                jp = get_anscheck_prompt(q["type"], m["question"], m["answer"], reply)
                j1 = judge_openai(jp, key)
                j2 = judge_local(jp)
                rec = {"qid": q["qid"], "type": q["type"], "condition": c, "clean": q["qid"] in clean,
                       "all_evidence_in_top5": S.strict(ex, q["evidence"]), "reply": reply,
                       "prompt_tokens": n_tok, "truncated": bool(n_tok is not None and n_tok >= NUM_CTX),
                       "judge_primary": j1, "correct_primary": int("yes" in j1.lower()),
                       "judge_secondary": j2, "correct_secondary": int("yes" in j2.lower())}
                records.append(rec)
                fh.write(json.dumps(rec) + "\n")
            print(f"{c}: done ({time.time() - t0:.0f} s)", flush=True)

    out = {"design": "results/learned/prespec/L2_answer_accuracy.md", "K": K, "reader": READER,
           "judge_primary": JUDGE, "judge_secondary": READER, "refit_check": got,
           "n_truncated": sum(r["truncated"] for r in records), "populations": {}}
    for pop, keep in (("test_clean", lambda r: r["clean"]), ("test_all", lambda r: True)):
        R = {c: [r for r in records if r["condition"] == c and keep(r)] for c in CONDITIONS}
        acc = {c: [r["correct_primary"] for r in R[c]] for c in CONDITIONS}
        rec5 = {c: [r["all_evidence_in_top5"] for r in R[c]] for c in CONDITIONS}
        res = {"n": len(R["C1_recency"]), "conditions": {}}
        for c in CONDITIONS:
            rows = R[c]
            hit = [r["correct_primary"] for r in rows if r["all_evidence_in_top5"]]
            miss = [r["correct_primary"] for r in rows if not r["all_evidence_in_top5"]]
            res["conditions"][c] = {
                "accuracy": float(np.mean(acc[c])), "dense_recall_all_evidence": float(np.mean(rec5[c])),
                "accuracy_secondary_judge": float(np.mean([r["correct_secondary"] for r in rows])),
                "acc_given_all_evidence": float(np.mean(hit)) if hit else None, "n_all_evidence": len(hit),
                "acc_given_not_all_evidence": float(np.mean(miss)) if miss else None,
                "by_type": {t: float(np.mean([r["correct_primary"] for r in rows if r["type"] == t]))
                            for t in sorted({r["type"] for r in rows})}}
        res["C3_minus_C2"] = boot_diff(acc["C3_learned_L1"], acc["C2_user_recency"])
        res["C3_minus_C1"] = boot_diff(acc["C3_learned_L1"], acc["C1_recency"])
        res["C3_minus_C2_dense_recall"] = boot_diff(rec5["C3_learned_L1"], rec5["C2_user_recency"])
        allr = [r for c in CONDITIONS for r in R[c]]
        res["judge_agreement"] = float(np.mean([r["correct_primary"] == r["correct_secondary"] for r in allr]))
        a = {c: res["conditions"][c]["accuracy"] for c in CONDITIONS}
        res["P1_order"] = bool(a["C5_evidence_only"] >= a["C4_future_oracle"] >= a["C3_learned_L1"]
                               > a["C2_user_recency"] >= a["C1_recency"])
        res["P2_C3_gt_C2"] = bool(res["C3_minus_C2"]["ci95"][0] > 0)
        res["P3_acc_gain_lt_recall_gain"] = bool(res["C3_minus_C2"]["diff"] < res["C3_minus_C2_dense_recall"]["diff"])
        res["P4_judge_agreement_ge_85"] = bool(res["judge_agreement"] >= 0.85)
        out["populations"][pop] = res
    out["runtime_s"] = round(time.time() - t0, 1)
    with OUT.open("x") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out["populations"]["test_clean"], indent=1)[:3000])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
