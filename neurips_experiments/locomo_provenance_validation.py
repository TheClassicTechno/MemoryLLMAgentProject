"""Validate the provenance rule used for LoCoMo's extracted-observation memory.

QUESTION (NAACL revision, round 2, 2026-10-12; plan E5 in idss-backend/NAACL/cross_paper_plan.md)
    Section 5.1 credits an observation with retaining a question's evidence if it
    CITES the evidence turn. Paraphrase, merging, or inference could make that rule
    miss information that survived (or credit information that did not). How well
    does citation agree with whether the observations actually convey the answer?

PREDICTION (written before running)
    Cited group (some observation cites the evidence turn): a blinded judge finds
    the answer conveyed by a citing observation for > 70% of questions.
    Uncited group: the judge finds the answer conveyed by some observation of the
    evidence session for < 30% of questions.
WEAKENING CRITERION
    >= 30% of uncited questions judged answerable => the 81.7% provenance coverage
    materially understates surviving information; report the judge-based figure.

DESIGN
    For each of the 1,122 questions used in Section 5.1, the judge (gemini-2.5-flash-
    lite, temperature 0, JSON) sees the question, the gold answer, and the numbered
    observations of the evidence turn's session. It is NOT told which observation
    cites the evidence turn. It returns the ids of observations that state enough to
    arrive at the gold answer. Secondary, deterministic check: all content tokens of
    the normalized gold answer appear in one observation.
    Unit of uncertainty: conversation (bootstrap over the 10 conversations).
OUTPUT
    results/naacl/locomo_provenance_raw.jsonl (resumable), locomo_provenance_validation.json
The API key is read from the env file named by IV_ENV_FILE and never printed.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import random
import re
import ssl
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from locomo_stream_study import build  # noqa: E402  (same question filter as Section 5.1)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "locomo" / "locomo10.json"
RAW = ROOT / "results" / "naacl" / "locomo_provenance_raw.jsonl"
OUT = ROOT / "results" / "naacl" / "locomo_provenance_validation.json"
MODEL = "gemini-2.5-flash-lite"
N_BOOT = 2000

PROMPT = """You are checking whether a set of notes contains the information needed to answer a question.

QUESTION: {question}
GOLD ANSWER: {answer}

NOTES (extracted from one conversation session):
{notes}

Which notes, on their own or together, state enough information to arrive at the gold answer? Count a note only if its content supports the answer; do not use outside knowledge. Paraphrases count. If the answer needs a date and a note gives a relative time ("last week") without the anchoring date, it does not count.

Return JSON only: {{"ids": [list of note numbers], "reason": "one short sentence"}}. Return {{"ids": [], "reason": "..."}} if no note suffices.
"""

STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "at", "for", "with", "is", "was", "her", "his",
        "their", "she", "he", "they", "it", "by", "from", "as", "that", "this"}


def norm_tokens(s):
    return [t for t in re.findall(r"[a-z0-9]+", str(s).lower()) if t not in STOP]


def contains_answer(text, answer):
    toks = norm_tokens(answer)
    if not toks:
        return False
    have = set(re.findall(r"[a-z0-9]+", text.lower()))
    return all(t in have for t in toks)


def load_key():
    for line in Path(os.environ["IV_ENV_FILE"]).read_text().splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("GEMINI_API_KEY not found")


def ctx():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def call(key, prompt, c, retries=5):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}).encode()
    for a in range(retries):
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=120, context=c) as r:
                d = json.load(r)
            text = d["candidates"][0]["content"]["parts"][0]["text"]
            return {"ok": True, "parsed": json.loads(text), "model_version": d.get("modelVersion")}
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503) and a < retries - 1:
                time.sleep(2 ** a * 2)
                continue
            return {"ok": False, "error": f"HTTP {e.code}"}
        except Exception as e:
            if a < retries - 1:
                time.sleep(2 ** a)
                continue
            return {"ok": False, "error": type(e).__name__}
    return {"ok": False, "error": "retries"}


def items():
    data = json.loads(DATA.read_text())
    convs, _ = build(data)
    for c, x in zip(convs, data):
        # observations grouped by session, in released order
        by_session = {}
        for sk, spk in x["observation"].items():
            sess = int(sk.split("_")[1])
            for _, its in spk.items():
                for text, did in its:
                    cites = set(did) if isinstance(did, list) else {did}
                    by_session.setdefault(sess, []).append((text, cites))
        all_obs = [o for v in by_session.values() for o in v]
        for qi, q in enumerate(c["qs"]):
            ev = q["evidence"]
            sess = int(ev.split(":")[0][1:])
            obs = by_session.get(sess, [])
            notes = "\n".join(f"{i + 1}. {t}" for i, (t, _) in enumerate(obs))
            answer = next(a for a in [qq.get("answer") for qq in x["qa"] if qq["question"] == q["question"]] if a is not None) \
                if any(qq["question"] == q["question"] and qq.get("answer") is not None for qq in x["qa"]) else ""
            prompt = PROMPT.format(question=q["question"], answer=answer, notes=notes or "(none)")
            yield {"cid": c["cid"], "qi": qi, "question": q["question"], "answer": str(answer), "evidence": ev,
                   "session": sess, "n_session_obs": len(obs),
                   "citing_ids": [i + 1 for i, (_, cs) in enumerate(obs) if ev in cs],
                   "cited_anywhere": any(ev in cs for _, cs in all_obs),
                   "string_any_session": any(contains_answer(t, answer) for t, _ in obs),
                   "string_citing": any(contains_answer(t, answer) for t, cs in obs if ev in cs),
                   "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "prompt": prompt}


def boot(rows, key_fn, seed=5):
    by = {}
    for r in rows:
        by.setdefault(r["cid"], []).append(key_fn(r))
    keys = list(by)
    pt = sum(sum(v) for v in by.values()) / sum(len(v) for v in by.values())
    rng = random.Random(seed)
    bs = sorted(sum(sum(by[k]) for k in ks) / sum(len(by[k]) for k in ks)
                for ks in ([keys[rng.randrange(len(keys))] for _ in keys] for _ in range(N_BOOT)))
    return {"rate": pt, "ci95": [bs[int(.025 * N_BOOT)], bs[int(.975 * N_BOOT) - 1]], "n": sum(len(v) for v in by.values())}


def main():
    work = list(items())
    done = {}
    if RAW.exists():
        for l in RAW.read_text().splitlines():
            r = json.loads(l)
            if r.get("ok"):
                done[r["prompt_sha256"]] = r
    todo = [w for w in work if w["prompt_sha256"] not in done]
    print(f"{len(work)} questions; {len(done)} cached; {len(todo)} to call", flush=True)
    if todo:
        key, c = load_key(), ctx()
        RAW.parent.mkdir(parents=True, exist_ok=True)
        with RAW.open("a") as fh, cf.ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(call, key, w["prompt"], c): w for w in todo}
            for i, f in enumerate(cf.as_completed(futs), 1):
                w, res = futs[f], f.result()
                rec = {k: v for k, v in w.items() if k != "prompt"}
                rec.update(res)
                rec["model"] = MODEL
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                if res.get("ok"):
                    done[w["prompt_sha256"]] = rec
                if i % 100 == 0:
                    print(f"  {i}/{len(todo)}", flush=True)
    rows = []
    for w in work:
        r = done.get(w["prompt_sha256"])
        if r is None:
            continue
        ids = [i for i in (r["parsed"].get("ids") or []) if isinstance(i, int) and 1 <= i <= w["n_session_obs"]]
        rows.append({**{k: v for k, v in w.items() if k != "prompt"},
                     "judge_ids": ids, "judge_any": bool(ids),
                     "judge_hits_citing": bool(set(ids) & set(w["citing_ids"]))})
    cited = [r for r in rows if r["citing_ids"]]
    uncited = [r for r in rows if not r["citing_ids"]]
    out = {
        "model": MODEL, "n_questions": len(work), "n_judged": len(rows), "n_failed": len(work) - len(rows),
        "n_cited_in_session": len(cited), "n_uncited_in_session": len(uncited),
        "n_cited_anywhere": sum(r["cited_anywhere"] for r in rows),
        "cited_group": {
            "judge_selects_a_citing_obs": boot(cited, lambda r: int(r["judge_hits_citing"])),
            "judge_selects_any_obs": boot(cited, lambda r: int(r["judge_any"])),
            "string_match_citing_obs": boot(cited, lambda r: int(r["string_citing"])),
        },
        "uncited_group": {
            "judge_selects_any_obs": boot(uncited, lambda r: int(r["judge_any"])),
            "string_match_any_session_obs": boot(uncited, lambda r: int(r["string_any_session"])),
        },
        "coverage": {
            "provenance_cites_evidence": boot(rows, lambda r: int(bool(r["citing_ids"]))),
            "judge_answer_conveyed_by_session_obs": boot(rows, lambda r: int(r["judge_any"])),
            "provenance_and_judge": boot(rows, lambda r: int(r["judge_hits_citing"])),
        },
        "examples_uncited_but_judged_answerable": [
            {k: r[k] for k in ("question", "answer", "evidence", "judge_ids")} for r in uncited if r["judge_any"]][:15],
        "examples_cited_but_not_judged": [
            {k: r[k] for k in ("question", "answer", "evidence", "citing_ids")} for r in cited if not r["judge_hits_citing"]][:15],
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("examples")}, indent=1))


if __name__ == "__main__":
    main()
