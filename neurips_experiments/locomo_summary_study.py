"""Study C: query-blind recursive summarization vs. raw turns and released memories on LoCoMo.

PREDICTIONS
    Pre-registered in neurips_experiments/PREDICTIONS_2026-12.md (Study C, C1-C5), committed
    (707baa3) before any summary was generated. The design below copies that file.

DESIGN (summary)
    Per conversation c, the budget B_c is the whitespace-token count of the K=50 raw recency buffer,
    taken from results/naacl/locomo_stream_results.json. Memories at that budget:
      R  last 50 raw turns;  O  most recent LoCoMo observations fitting B_c;
      L  most recent LoCoMo session summaries fitting B_c;
      S  our recursive summary (Qwen3.5-9B via Ollama), updated once per session, never shown a
         question; an over-budget update is compressed (amendment A1) so the carried
         memory always fits B_c words;
      R_inf  all raw turns (unbounded reference).
    Metric: locomo_provenance_validation.contains_answer (unchanged) on the 1,122 questions of
    Section 5.1. Control: the same memory type from conversation (c+1) mod 10.
    Bootstrap over the 10 conversations, 2000 resamples, paired for contrasts.
USAGE
    python neurips_experiments/locomo_summary_study.py summarize   # ~10+ h; resumable
    python neurips_experiments/locomo_summary_study.py score
OUTPUT
    data/locomo_derived/summary_updates.jsonl   generated memories (git-ignored: derived from
                                                LoCoMo, CC BY-NC; the committed JSON has hashes)
    results/extensions/locomo_summary_results.json (refuses to overwrite)
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study  # noqa: E402
from locomo_stream_study import build, session_keys, token_budget_recency, ntok, SFact  # noqa: E402
from locomo_provenance_validation import contains_answer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "locomo" / "locomo10.json"
BUDGETS = ROOT / "results" / "naacl" / "locomo_stream_results.json"
UPDATES = ROOT / "data" / "locomo_derived" / "summary_updates.jsonl"
OUT = ROOT / "results" / "extensions" / "locomo_summary_results.json"
OLLAMA = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:9b"
SEED = 20261208
N_BOOT = 2000
K = 50

SYSTEM = ("You maintain the long-term memory of an assistant that will later be asked unknown "
          "questions about a conversation between {A} and {B}.")
USER = ("Current memory (at most {B} words):\n{memory}\n\nNew session, dated {date}:\n{turns}\n\n"
        "Rewrite the memory so that it includes the important information from the new session while "
        "keeping the important earlier information. Keep concrete facts: names, events, places, dates, "
        "plans, preferences, and changes. Convert relative times such as \"yesterday\" or \"last week\" "
        "into absolute dates using the session date. Write at most {B} words. Output only the memory.")
# Amendment A1 (2026-12-08, before any scoring; see PREDICTIONS_2026-12.md): the memory carried to the
# next session must fit B_c. An over-budget update is shortened by this query-blind prompt (at most
# MAX_COMPRESS tries); if it is still over, it is cut to its first B_c words (counted and reported).
# Amendment A2: the compression prompt asks for TARGET_FRAC * B_c words (the limit stays B_c), because
# the model lands slightly over whatever count it is given; at most MAX_COMPRESS tries.
COMPRESS = ("The memory below has {n} words, more than the limit of {B} words. Rewrite it in at most {T} "
            "words. Keep concrete facts (names, events, places, dates, plans, preferences, and changes) from "
            "every session, including the most recent ones; drop generic themes and repetition. Output only "
            "the memory.\n\nMemory:\n{memory}")
MAX_COMPRESS = 2
TARGET_FRAC = 0.7


def budgets():
    b = json.loads(BUDGETS.read_text())["compressed"][str(K)]["token_budget_per_conversation"]
    return {int(k): int(v) for k, v in b.items()}


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def chat(system, user, num_predict):
    body = json.dumps({"model": MODEL, "stream": False, "think": False,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                       "options": {"temperature": 0, "seed": SEED, "num_ctx": 8192, "num_predict": num_predict}}).encode()
    for attempt in range(5):
        try:
            req = urllib.request.Request(OLLAMA, body, {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=1800))
            return r["message"]["content"].strip(), r.get("eval_count"), r.get("done_reason")
        except Exception as e:  # noqa: BLE001 - retry transient server errors, then fail loudly
            if attempt == 4:
                raise
            print(f"retry after error: {e}", flush=True)
            time.sleep(10 * (attempt + 1))


def summarize():
    data = json.loads(DATA.read_text())
    B = budgets()
    UPDATES.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if UPDATES.exists():
        for line in UPDATES.read_text().splitlines():
            r = json.loads(line)
            done[(r["cid"], r["session"])] = r
    with UPDATES.open("a") as fh:
        for cid, x in enumerate(data):
            conv = x["conversation"]
            system = SYSTEM.format(A=conv["speaker_a"], B=conv["speaker_b"])
            memory = ""
            for sk in session_keys(conv):
                key = (cid, sk)
                turns = "\n".join(f"{t['speaker']}: {t['text']}" for t in conv[sk])
                user = USER.format(B=B[cid], memory=memory or "(empty)", date=conv[f"{sk}_date_time"], turns=turns)
                if key in done:
                    if done[key]["prompt_sha256"] != sha(system + "\n" + user):
                        raise SystemExit(f"resume mismatch at {key}: prompt changed")
                    memory = done[key]["memory"]
                    continue
                t0 = time.time()
                raw, n_out, reason = chat(system, user, 2 * B[cid])
                memory, tries, reasons = raw, 0, []
                while len(memory.split()) > B[cid] and tries < MAX_COMPRESS:
                    memory, _, r2 = chat(system, COMPRESS.format(n=len(memory.split()), B=B[cid], T=round(TARGET_FRAC * B[cid]), memory=memory),
                                         2 * B[cid])
                    tries += 1
                    reasons.append(r2)
                hard = len(memory.split()) > B[cid]
                if hard:
                    memory = " ".join(memory.split()[:B[cid]])
                rec = {"cid": cid, "session": sk, "budget": B[cid], "raw_words": len(raw.split()),
                       "over_budget": len(raw.split()) > B[cid], "eval_count": n_out, "done_reason": reason,
                       "n_compress": tries, "compress_done_reasons": reasons, "hard_truncated": hard,
                       "words": len(memory.split()), "prompt_sha256": sha(system + "\n" + user),
                       "raw_memory": raw, "memory": memory, "seconds": round(time.time() - t0, 1)}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(f"conv {cid} {sk}: raw {rec['raw_words']} -> {rec['words']} words (budget {B[cid]}, "
                      f"{tries} compress, hard={hard}) {rec['seconds']}s", flush=True)


def questions_with_answers(data, convs):
    """Same filter as locomo_stream_study.build, plus the gold answer; asserts identical order."""
    out = {}
    for c, x in zip(convs, data):
        ids = {next(iter(t.cites)) for t in c["turns"]}
        qa = [q for q in x["qa"] if q.get("category") != 5 and len(q.get("evidence", [])) == 1
              and q["evidence"][0] in ids]
        assert [q["question"] for q in qa] == [q["question"] for q in c["qs"]]
        out[c["cid"]] = [(q["question"], q["answer"], q["category"]) for q in qa]
    return out


def boot(per_conv, seed=1):
    keys = sorted(per_conv)
    sums = np.array([sum(per_conv[k]) for k in keys], float)
    cnts = np.array([len(per_conv[k]) for k in keys], float)
    idx = np.random.default_rng(seed).integers(0, len(keys), size=(N_BOOT, len(keys)))
    s = sums[idx].sum(1) / cnts[idx].sum(1)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def rate(per_conv):
    return sum(map(sum, per_conv.values())) / sum(map(len, per_conv.values()))


def score():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    data = json.loads(DATA.read_text())
    convs, _ = build(data)
    B = budgets()
    qa = questions_with_answers(data, convs)
    upd = [json.loads(l) for l in UPDATES.read_text().splitlines()]
    n_sessions = {c["cid"]: len(session_keys(data[c["cid"]]["conversation"])) for c in convs}
    final = {}
    for c in convs:
        rows = [r for r in upd if r["cid"] == c["cid"]]
        assert len(rows) == n_sessions[c["cid"]], f"conversation {c['cid']} incomplete"
        final[c["cid"]] = rows[-1]["memory"]

    texts = {}
    for c in convs:
        cid, x = c["cid"], data[c["cid"]]
        raw = study.retain("recency", c["turns"], K, random.Random(0))
        assert sum(ntok(t.content) for t in raw) == B[cid], "raw K=50 buffer must reproduce the committed budget"
        summ_items = [SFact(i, x["session_summary"][f"{sk}_summary"], i, set())
                      for i, sk in enumerate(session_keys(x["conversation"]))]
        texts[("R", cid)] = "\n".join(t.content for t in raw)
        texts[("O", cid)] = "\n".join(o.content for o in token_budget_recency(c["obs"], B[cid]))
        texts[("L", cid)] = "\n".join(s.content for s in token_budget_recency(summ_items, B[cid]))
        texts[("S", cid)] = " ".join(final[cid].split()[:B[cid]])
        texts[("R_inf", cid)] = "\n".join(t.content for t in c["turns"])
    kinds = ["R", "O", "L", "S", "R_inf"]
    cids = [c["cid"] for c in convs]

    def cover(kind, src, mask=lambda cat: True):
        return {cid: [int(contains_answer(texts[(kind, src(cid))], a)) for (_, a, cat) in qa[cid] if mask(cat)]
                for cid in cids}

    own = lambda cid: cid
    other = lambda cid: (cid + 1) % 10
    out = {"config": {
        "model": MODEL, "decoding": "think=false, temperature 0, seed %d, num_ctx 8192, num_predict 2*B_c" % SEED,
        "system_prompt": SYSTEM, "user_prompt": USER, "compress_prompt": COMPRESS,
        "max_compress": MAX_COMPRESS, "target_frac": TARGET_FRAC,
        "amendment": "A1 (carried memory capped at B_c) and A2 (compression target 0.7*B_c, 2 tries), PREDICTIONS_2026-12.md", "k_raw_turns": K, "budget_words_per_conversation": B,
        "metric": "locomo_provenance_validation.contains_answer on the memory text",
        "control": "same memory type from conversation (c+1) mod 10",
        "n_questions": sum(len(v) for v in qa.values()), "n_boot": N_BOOT,
        "preregistration": "neurips_experiments/PREDICTIONS_2026-12.md (Study C), commit 707baa3",
        "summary_sha256": {cid: sha(final[cid]) for cid in cids},
        "words_used": {k: {cid: len(texts[(k, cid)].split()) for cid in cids} for k in kinds},
        "updates": {"n": len(upd), "over_budget": sum(r["over_budget"] for r in upd),
                    "final_over_budget": sum(len(final[c].split()) > B[c] for c in cids),
                    "hit_num_predict": sum(r["done_reason"] == "length" for r in upd),
                    "compressed": sum(r["n_compress"] > 0 for r in upd),
                    "compress_calls": sum(r["n_compress"] for r in upd),
                    "hard_truncated": sum(r["hard_truncated"] for r in upd)},
    }, "coverage": {}, "control": {}, "contrasts": {}, "by_category": {}, "excluding_category_2": {}}
    cov = {k: cover(k, own) for k in kinds}
    for k in kinds:
        out["coverage"][k] = {"rate": rate(cov[k]), "ci95": boot(cov[k])}
        ctl = cover(k, other)
        out["control"][k] = {"rate": rate(ctl), "ci95": boot(ctl)}

    def pd(a, b):
        d = {cid: [x - y for x, y in zip(a[cid], b[cid])] for cid in cids}
        return {"diff": rate(d), "ci95": boot(d)}

    for a, b in (("S", "R"), ("S", "O"), ("S", "L"), ("R_inf", "S"), ("O", "R"), ("L", "R")):
        out["contrasts"][f"{a}_minus_{b}"] = pd(cov[a], cov[b])
    no2 = lambda cat: cat != 2
    cov2 = {k: cover(k, own, no2) for k in kinds}
    out["excluding_category_2"] = {"n": sum(len(v) for v in cov2["S"].values()),
                                   **{k: rate(cov2[k]) for k in kinds},
                                   "S_minus_R": pd(cov2["S"], cov2["R"])}
    for cat in sorted({c for v in qa.values() for (_, _, c) in v}):
        cc = {k: cover(k, own, lambda x, cat=cat: x == cat) for k in kinds}
        out["by_category"][str(cat)] = {"n": sum(len(v) for v in cc["S"].values()), **{k: rate(cc[k]) for k in kinds}}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    for k in kinds:
        print(f"{k:<6} coverage {out['coverage'][k]['rate']*100:5.1f} {[round(v*100,1) for v in out['coverage'][k]['ci95']]}"
              f"   control {out['control'][k]['rate']*100:5.1f}")
    for name, v in out["contrasts"].items():
        print(f"{name:<14} {v['diff']*100:+6.1f} pp {[round(x*100,1) for x in v['ci95']]}")
    print("excluding cat 2:", {k: round(v * 100, 1) if isinstance(v, float) else v
                               for k, v in out["excluding_category_2"].items() if k != "S_minus_R"},
          "S-R", round(out["excluding_category_2"]["S_minus_R"]["diff"] * 100, 1),
          [round(x * 100, 1) for x in out["excluding_category_2"]["S_minus_R"]["ci95"]])
    print("updates:", out["config"]["updates"])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    {"summarize": summarize, "score": score}[sys.argv[1]]()
