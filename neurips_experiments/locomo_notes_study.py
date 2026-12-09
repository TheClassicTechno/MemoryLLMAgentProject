"""Study E: a summarizing memory under our control -- per-session notes with hierarchical merging.

Replaces Study C (a single rewritten memory), which was stopped before scoring because Qwen3.5-9B
could not keep one long memory within the budget. Here every model output is short, so the length
limit is easier to meet, and a hard cut can only ever touch old content.

MEMORY (query-blind; no question is ever shown to the model)
    After each session the model writes one note about that session only (at most NOTE_CAP words).
    The memory is the list of notes, oldest first. While the total exceeds the budget B_c, the two
    oldest notes are merged by the model into one note of at most half their combined length.
    Fallbacks, counted and reported: a session note longer than NOTE_CAP is cut to NOTE_CAP words; a
    merged note longer than its limit is cut to the limit. Each merge strictly shortens the memory,
    so the loop ends, and the final memory always fits B_c.
    B_c is the whitespace-token count of the K=50 raw recency buffer, as in Studies C and D.

MODES
    pilot      length control only, on LongMemEval-S sessions (never LoCoMo); writes
               results/extensions/notes_pilot_longmemeval.json. Used to fix the settings below
               before pre-registration. Nothing is scored.
    summarize  LoCoMo, resumable; writes data/locomo_derived/notes_updates.jsonl (git-ignored)
    score      writes results/extensions/locomo_notes_results.json (refuses to overwrite)

PREDICTIONS: neurips_experiments/PREDICTIONS_2026-12.md, Study E (committed before `summarize`).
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
from locomo_summary_study import budgets, questions_with_answers, boot, rate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "locomo" / "locomo10.json"
LME = ROOT / "data" / "longmemeval" / "longmemeval_s_cleaned.json"
UPDATES = ROOT / "data" / "locomo_derived" / "notes_updates.jsonl"
PILOT_OUT = ROOT / "results" / "extensions" / "notes_pilot_longmemeval.json"
OUT = ROOT / "results" / "extensions" / "locomo_notes_results.json"
OLLAMA = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:9b"
SEED = 20261208
N_BOOT = 2000
K = 50

# ---- settings fixed by the LongMemEval pilot (see PREDICTIONS_2026-12.md, Study E) ----
NOTE_CAP = 120          # hard limit on a session note, in words
NOTE_ASK = 120          # words requested in the note prompt
MERGE_ASK_FRAC = 0.7    # words requested in the merge prompt, as a fraction of the merge limit

SYSTEM = ("You maintain the long-term memory of an assistant that will later be asked unknown "
          "questions about a conversation between {A} and {B}.")
NOTE = ("Session dated {date}:\n{turns}\n\nWrite a memory note about this session in at most {n} words. "
        "Start with the date. Keep concrete facts: names, events, places, dates, plans, preferences, and "
        "changes. Convert relative times such as \"yesterday\" or \"last week\" into absolute dates using "
        "the session date. Output only the note.")
# Pilot 1 used: "Note 1:\n{a}\n\nNote 2:\n{b}\n\nThese two memory notes cover consecutive periods of the
# conversation. Combine them into one note of at most {n} words. Keep concrete facts and their dates; drop
# repetition. Output only the note." (with MERGE_ASK_FRAC 1.0); the model mostly concatenated the notes.
MERGE = ("Summarize the two memory notes below, which cover consecutive periods of the conversation and "
         "together have {m} words, into one shorter note of at most {n} words. Keep the most important "
         "concrete facts and their dates; leave out minor details. Output only the note.\n\n"
         "Note 1:\n{a}\n\nNote 2:\n{b}")


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def nw(s):
    return len(s.split())


def cut(s, n):
    return " ".join(s.split()[:n])


def chat(system, user, num_predict):
    body = json.dumps({"model": MODEL, "stream": False, "think": False,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                       "options": {"temperature": 0, "seed": SEED, "num_ctx": 8192, "num_predict": num_predict}}).encode()
    for attempt in range(5):
        try:
            req = urllib.request.Request(OLLAMA, body, {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=1800))
            return r["message"]["content"].strip(), r.get("done_reason")
        except Exception as e:  # noqa: BLE001 - retry transient server errors, then fail loudly
            if attempt == 4:
                raise
            print(f"retry after error: {e}", flush=True)
            time.sleep(10 * (attempt + 1))


def update(notes, system, date, turns, budget):
    """Add one session to the memory. Returns (new notes, log of model calls)."""
    log = []
    user = NOTE.format(date=date, turns=turns, n=NOTE_ASK)
    note, reason = chat(system, user, 4 * NOTE_CAP)
    log.append({"op": "note", "words": nw(note), "limit": NOTE_CAP, "cut": nw(note) > NOTE_CAP,
                "done_reason": reason, "prompt_sha256": sha(system + "\n" + user)})
    notes = notes + [cut(note, NOTE_CAP)]
    while sum(map(nw, notes)) > budget:
        assert len(notes) >= 2, "a single note is capped at NOTE_CAP, which is below every budget"
        a, b = notes[0], notes[1]
        limit = (nw(a) + nw(b)) // 2
        merged, reason = chat(system, MERGE.format(a=a, b=b, m=nw(a) + nw(b), n=max(1, round(MERGE_ASK_FRAC * limit))),
                              4 * max(limit, 1) + 16)
        log.append({"op": "merge", "in_words": nw(a) + nw(b), "words": nw(merged), "limit": limit,
                    "cut": nw(merged) > limit, "done_reason": reason})
        notes = [cut(merged, limit)] + notes[2:]
    return notes, log


def summarize_stats(logs):
    notes = [x for x in logs if x["op"] == "note"]
    merges = [x for x in logs if x["op"] == "merge"]
    over = lambda xs: [x["words"] / x["limit"] for x in xs if x["limit"] > 0]
    return {"n_notes": len(notes), "notes_cut": sum(x["cut"] for x in notes),
            "note_words_median": float(np.median([x["words"] for x in notes])) if notes else None,
            "note_words_max": max((x["words"] for x in notes), default=None),
            "n_merges": len(merges), "merges_cut": sum(x["cut"] for x in merges),
            "merge_ratio_median": float(np.median(over(merges))) if merges else None,
            "merge_ratio_max": max(over(merges), default=None),
            "hit_num_predict": sum(x["done_reason"] == "length" for x in logs)}


# ------------------------------------------------------------------------------ pilot (LongMemEval)

def pilot(n_histories=2, n_sessions=20, budget=1150, tag="default"):
    """Length control only. Sessions of 200-1,000 words (LoCoMo's range), in date order."""
    data = json.loads(LME.read_text())
    data = [q for q in data if not q["question_id"].endswith("_abs")]
    rng = random.Random(SEED)
    picks = rng.sample(range(len(data)), n_histories)
    system = SYSTEM.format(A="the user", B="the assistant")
    logs, finals, t0 = [], [], time.time()
    for qi in picks:
        q = data[qi]
        order = sorted(range(len(q["haystack_sessions"])), key=lambda i: q["haystack_dates"][i])
        sess = [i for i in order if 200 <= sum(nw(t["content"]) for t in q["haystack_sessions"][i]) <= 1000][:n_sessions]
        notes = []
        for i in sess:
            turns = "\n".join(f"{t['role']}: {t['content']}" for t in q["haystack_sessions"][i])
            notes, log = update(notes, system, q["haystack_dates"][i], turns, budget)
            logs += log
            print(f"pilot q{qi} s{i}: {[(x['op'], x['words'], x['limit']) for x in log]} total {sum(map(nw, notes))}",
                  flush=True)
        finals.append(sum(map(nw, notes)))
    out = {"tag": tag, "settings": {"NOTE_CAP": NOTE_CAP, "NOTE_ASK": NOTE_ASK, "MERGE_ASK_FRAC": MERGE_ASK_FRAC,
                                    "budget": budget, "histories": picks, "n_sessions": n_sessions,
                                    "note_prompt": NOTE, "merge_prompt": MERGE},
           "stats": summarize_stats(logs), "final_words": finals, "seconds": round(time.time() - t0)}
    runs = json.loads(PILOT_OUT.read_text()) if PILOT_OUT.exists() else []
    PILOT_OUT.parent.mkdir(parents=True, exist_ok=True)
    PILOT_OUT.write_text(json.dumps(runs + [out], indent=2))
    print(json.dumps(out, indent=2))


# ------------------------------------------------------------------------------ LoCoMo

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
            notes = []
            for sk in session_keys(conv):
                if (cid, sk) in done:
                    notes = done[(cid, sk)]["notes"]
                    continue
                t0 = time.time()
                turns = "\n".join(f"{t['speaker']}: {t['text']}" for t in conv[sk])
                notes, log = update(notes, system, conv[f"{sk}_date_time"], turns, B[cid])
                assert sum(map(nw, notes)) <= B[cid]
                rec = {"cid": cid, "session": sk, "budget": B[cid], "log": log, "notes": notes,
                       "words": sum(map(nw, notes)), "seconds": round(time.time() - t0, 1)}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(f"conv {cid} {sk}: {[(e['op'], e['words'], e['limit']) for e in log]} "
                      f"total {rec['words']}/{B[cid]} {rec['seconds']}s", flush=True)


def score():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    data = json.loads(DATA.read_text())
    convs, _ = build(data)
    B = budgets()
    qa = questions_with_answers(data, convs)
    upd = [json.loads(l) for l in UPDATES.read_text().splitlines()]
    texts, final = {}, {}
    for c in convs:
        cid, x = c["cid"], data[c["cid"]]
        rows = [r for r in upd if r["cid"] == cid]
        assert [r["session"] for r in rows] == session_keys(x["conversation"]), f"conversation {cid} incomplete"
        final[cid] = "\n".join(rows[-1]["notes"])
        raw = study.retain("recency", c["turns"], K, random.Random(0))
        assert sum(ntok(t.content) for t in raw) == B[cid], "raw K=50 buffer must reproduce the committed budget"
        summ_items = [SFact(i, x["session_summary"][f"{sk}_summary"], i, set())
                      for i, sk in enumerate(session_keys(x["conversation"]))]
        texts[("R", cid)] = "\n".join(t.content for t in raw)
        texts[("O", cid)] = "\n".join(o.content for o in token_budget_recency(c["obs"], B[cid]))
        texts[("L", cid)] = "\n".join(s.content for s in token_budget_recency(summ_items, B[cid]))
        texts[("N", cid)] = final[cid]
        texts[("R_inf", cid)] = "\n".join(t.content for t in c["turns"])
        assert nw(final[cid]) <= B[cid]
    kinds = ["R", "O", "L", "N", "R_inf"]
    cids = [c["cid"] for c in convs]

    def cover(kind, src, mask=lambda cat: True):
        return {cid: [int(contains_answer(texts[(kind, src(cid))], a)) for (_, a, cat) in qa[cid] if mask(cat)]
                for cid in cids}

    def pd(a, b):
        d = {cid: [x - y for x, y in zip(a[cid], b[cid])] for cid in cids}
        return {"diff": rate(d), "ci95": boot(d)}

    own = lambda cid: cid
    other = lambda cid: (cid + 1) % 10
    logs = [e for r in upd for e in r["log"]]
    out = {"config": {
        "model": MODEL, "decoding": f"think=false, temperature 0, seed {SEED}, num_ctx 8192",
        "system_prompt": SYSTEM, "note_prompt": NOTE, "merge_prompt": MERGE,
        "NOTE_CAP": NOTE_CAP, "NOTE_ASK": NOTE_ASK, "MERGE_ASK_FRAC": MERGE_ASK_FRAC,
        "budget_words_per_conversation": B, "k_raw_turns": K,
        "metric": "locomo_provenance_validation.contains_answer on the memory text",
        "control": "same memory type from conversation (c+1) mod 10",
        "n_questions": sum(len(v) for v in qa.values()), "n_boot": N_BOOT,
        "preregistration": "neurips_experiments/PREDICTIONS_2026-12.md (Study E)",
        "notes_sha256": {cid: sha(final[cid]) for cid in cids},
        "words_used": {k: {cid: nw(texts[(k, cid)]) for cid in cids} for k in kinds},
        "notes_kept": {cid: len(next(r for r in reversed(upd) if r["cid"] == cid)["notes"]) for cid in cids},
        "length_control": summarize_stats(logs),
    }, "coverage": {}, "control": {}, "contrasts": {}, "by_category": {}, "excluding_category_2": {}}
    cov = {k: cover(k, own) for k in kinds}
    for k in kinds:
        out["coverage"][k] = {"rate": rate(cov[k]), "ci95": boot(cov[k])}
        ctl = cover(k, other)
        out["control"][k] = {"rate": rate(ctl), "ci95": boot(ctl)}
    for a, b in (("N", "R"), ("R_inf", "N"), ("N", "L"), ("N", "O")):
        out["contrasts"][f"{a}_minus_{b}"] = pd(cov[a], cov[b])
    no2 = lambda cat: cat != 2
    cov2 = {k: cover(k, own, no2) for k in kinds}
    out["excluding_category_2"] = {"n": sum(len(v) for v in cov2["N"].values()),
                                   **{k: rate(cov2[k]) for k in kinds}, "N_minus_R": pd(cov2["N"], cov2["R"])}
    for cat in sorted({c for v in qa.values() for (_, _, c) in v}):
        cc = {k: cover(k, own, lambda x, cat=cat: x == cat) for k in kinds}
        out["by_category"][str(cat)] = {"n": sum(len(v) for v in cc["N"].values()), **{k: rate(cc[k]) for k in kinds}}
    pc = {k: {cid: rate({cid: cov[k][cid]}) for cid in cids} for k in kinds}
    out["per_conversation"] = pc
    out["n_conversations_N_gt_R"] = sum(pc["N"][c] > pc["R"][c] for c in cids)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    for k in kinds:
        print(f"{k:<6} coverage {out['coverage'][k]['rate']*100:5.1f} {[round(v*100,1) for v in out['coverage'][k]['ci95']]}"
              f"   control {out['control'][k]['rate']*100:5.1f} {[round(v*100,1) for v in out['control'][k]['ci95']]}")
    for name, v in out["contrasts"].items():
        print(f"{name:<12} {v['diff']*100:+6.1f} pp {[round(x*100,1) for x in v['ci95']]}")
    e = out["excluding_category_2"]
    print("excl. cat 2: n", e["n"], {k: round(e[k] * 100, 1) for k in kinds},
          "N-R", round(e["N_minus_R"]["diff"] * 100, 1), [round(x * 100, 1) for x in e["N_minus_R"]["ci95"]])
    print("by category:", {c: {k: (round(v * 100, 1) if k != "n" else v) for k, v in d.items()}
                           for c, d in out["by_category"].items()})
    print("conversations with N > R:", out["n_conversations_N_gt_R"], "/ 10")
    print("length control:", out["config"]["length_control"])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "pilot":
        pilot(tag=sys.argv[2], budget=int(sys.argv[3]) if len(sys.argv) > 3 else 1150)
    else:
        {"summarize": summarize, "score": score}[mode]()
