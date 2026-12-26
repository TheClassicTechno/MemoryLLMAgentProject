"""Tests for neurips_experiments/locomo_reader_study.py (Task 4, LLM reader on LoCoMo).

Run from the repo root (no model, no Ollama, no API key needed):

    python -m unittest discover -s tests -v

ReaderSettings
    The request sent to Ollama is byte-identical to llm_answer_study_ollama.ask's
    (system prompt, template, think=false, temperature 0, seed, num_predict 32), and the
    reply is cut to its first non-empty line the same way. The only change is the
    session-date prefix on context lines; selection still sees plain "Speaker: text".

LocomoF1
    Hand-checkable cases for the port of LoCoMo's token-F1 (stemming, article and "and"
    removal, comma-split for category 1, ";" cut for category 3).

GoldAlignment / ExposedSets
    A small LoCoMo-shaped fixture with repeated question texts, a category-5 twin and a
    malformed evidence id: gold answers line up with build()'s questions, the exposed
    sets reproduce locomo_stream_study.run_cell, and gate 1 stops on any mismatch.

Gates
    Gate 2 (digest) and gate 3 (synthetic reader reproduction) stop on a mismatch, and
    the committed synthetic records that gate 3 compares against are internally
    consistent and in the order build_conditions produces.

Outputs / Summary / HandCheck
    Result files are never overwritten; the summary's conditional and paired numbers
    are right on fake records; the hand-check sample follows its quotas and the
    agreement is weighted by stratum size.

RealData (skipped without data/locomo/locomo10.json)
    The 1,122 questions all get a gold answer and every evidence turn has a session date.
"""
from __future__ import annotations

import csv
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "neurips_experiments"))

import study  # noqa: E402
import locomo_stream_study as lss  # noqa: E402
import llm_answer_study_ollama as ollama_study  # noqa: E402
import locomo_reader_study as lrs  # noqa: E402
from llm_answer_study import NO_CONTEXT, PROMPT  # noqa: E402


class _FakeResponse:
    def __init__(self, payload):
        self._b = json.dumps(payload).encode()

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fixture(n_sessions=3, turns_per_session=25):
    """Two LoCoMo-shaped conversations. Conversation 0 repeats a question text (as
    conversation 7 does), has a category-5 twin of a category-4 question (as
    conversation 1 does), an int answer, a two-evidence question and a malformed id."""
    data = []
    for ci in range(2):
        conv = {"speaker_a": "Ann", "speaker_b": "Bo"}
        for s in range(1, n_sessions + 1):
            conv[f"session_{s}_date_time"] = f"1:00 pm on {s} May, 2023"
            conv[f"session_{s}"] = [
                {"speaker": "Ann" if i % 2 == 0 else "Bo", "dia_id": f"D{s}:{i + 1}",
                 "text": f"conv{ci} session{s} turn{i} about topic{(i * 7 + s) % 11}"}
                for i in range(turns_per_session)]
        obs = {f"session_{s}_observation": {"Ann": [[f"obs {ci}-{s}", f"D{s}:1"]]}
               for s in range(1, n_sessions + 1)}
        qa = [
            {"question": f"What about topic3 in conv{ci}?", "answer": "topic3", "evidence": ["D1:3"], "category": 4},
            {"question": "Repeated question?", "answer": "first", "evidence": ["D2:5"], "category": 4},
            {"question": "Repeated question?", "answer": "second", "evidence": ["D3:7"], "category": 4},
            {"question": "Twin question?", "answer": "a trophy", "evidence": ["D2:2"], "category": 4},
            {"question": "Twin question?", "adversarial_answer": "a trophy", "evidence": ["D2:2"], "category": 5},
            {"question": "Which year?", "answer": 2022, "evidence": ["D3:1"], "category": 2},
            {"question": "Two pieces?", "answer": "x, y", "evidence": ["D1:1", "D1:2"], "category": 1},
            {"question": "Malformed?", "answer": "z", "evidence": ["D9:99"], "category": 4},
            {"question": "Open domain?", "answer": "yes; because", "evidence": ["D3:20"], "category": 3},
        ]
        data.append({"conversation": conv, "observation": obs, "qa": qa})
    return data


def _fixture_convs():
    data = _fixture()
    convs, dropped = lss.build(data)
    lrs.attach_gold(data, convs)
    for c, x in zip(convs, data):
        c["dates"] = lrs.session_dates(x)
    return data, convs, dropped


def _fake_embeddings(convs):
    texts = ({t.content for c in convs for t in c["turns"]}
             | {q["question"] for c in convs for q in c["qs"]})
    rng = np.random.default_rng(0)
    emb = {}
    for t in sorted(texts):
        v = rng.normal(size=8).astype(np.float32)
        emb[t] = v / np.linalg.norm(v)
    return emb


class ReaderSettings(unittest.TestCase):
    def capture(self, fn):
        seen = []

        def fake(req, timeout=None):
            seen.append(req)
            return _FakeResponse({"message": {"content": "\n  Paris \nmore"}, "done_reason": "stop"})

        with mock.patch("urllib.request.urlopen", fake):
            out = fn()
        return seen[0], out

    def test_request_is_identical_to_the_synthetic_reader(self):
        prompt = PROMPT.format(context="[1 May] Ann: hi", question="Who?")
        with mock.patch.object(ollama_study, "MODEL_NAME", "qwen3.5:9b"):
            orig_req, orig_out = self.capture(lambda: ollama_study.ask(prompt))
        new_req, resp = self.capture(lambda: lrs.chat("qwen3.5:9b", prompt))
        self.assertEqual(new_req.data, orig_req.data)
        self.assertEqual(new_req.full_url, orig_req.full_url)
        self.assertEqual(new_req.headers, orig_req.headers)
        self.assertEqual(lrs.first_line(resp["message"]["content"]), orig_out)
        self.assertEqual(orig_out, "Paris")

    def test_settings_match_the_saved_config(self):
        cfg = json.loads((ROOT / "results/naacl/llm_answer_study_qwen3.5_9b.json").read_text())["config"]
        self.assertEqual(lrs.SYSTEM, cfg["system_prompt"])
        self.assertEqual(PROMPT, cfg["prompt_template"])
        self.assertEqual(lrs.READER_SEED, cfg["seed"])
        self.assertIn(f"num_predict={lrs.NUM_PREDICT}", cfg["decoding"])
        body = json.loads(lrs.request_body("m", "p"))
        self.assertIs(body["think"], False)
        self.assertEqual(body["options"], {"temperature": 0, "seed": 20260829, "num_predict": 32})

    def test_prompt_and_date_prefix(self):
        _, convs, _ = _fixture_convs()
        c = convs[0]
        self.assertEqual(lrs.make_prompt("Q?", [], c["dates"]), PROMPT.format(context=NO_CONTEXT, question="Q?"))
        t = c["turns"][26]  # session 2, second turn
        self.assertEqual(lrs.reader_line(t, c["dates"]), f"[1:00 pm on 2 May, 2023] {t.content}")
        self.assertTrue(t.content.startswith("Bo: "))  # selection text carries no date
        p = lrs.make_prompt("Q?", [c["turns"][0], t], c["dates"])
        self.assertIn("Context:\n[1:00 pm on 1 May, 2023] Ann: ", p)
        self.assertIn(f"\n[1:00 pm on 2 May, 2023] {t.content}\n\nQuestion: Q?\nAnswer:", p)


class LocomoF1(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(lrs.normalize_answer("The Red, and the Blue!"), "red blue")
        self.assertEqual(lrs.f1_score("The trophy", "a trophy"), 1.0)
        self.assertEqual(lrs.f1_score("red and blue", "blue, red"), 1.0)

    def test_stemming(self):
        self.assertEqual(lrs.f1_score("paintings", "painting"), 1.0)

    def test_partial(self):
        self.assertAlmostEqual(lrs.f1_score("went to Paris", "Paris"), 0.5)
        self.assertEqual(lrs.f1_score("", "Paris"), 0.0)
        self.assertEqual(lrs.f1_score("London", "Paris"), 0.0)

    def test_categories(self):
        self.assertEqual(lrs.locomo_f1("May 7, 2023", "7 May 2023", 2), 1.0)
        self.assertEqual(lrs.locomo_f1("2022", 2022, 2), 1.0)
        self.assertEqual(lrs.locomo_f1("Seraphim, Susie", "Susie, Seraphim", 1), 1.0)
        self.assertEqual(lrs.locomo_f1("Susie", "Susie, Seraphim", 1), 0.5)
        self.assertEqual(lrs.locomo_f1("yes", "yes; because she likes it", 3), 1.0)
        self.assertLess(lrs.locomo_f1("yes", "yes; because she likes it", 4), 1.0)
        with self.assertRaises(ValueError):
            lrs.locomo_f1("x", "y", 5)

    def test_abstain(self):
        self.assertTrue(lrs.abstains("No information available."))
        self.assertTrue(lrs.abstains("It is not mentioned"))
        self.assertFalse(lrs.abstains("Paris"))


class GoldAlignment(unittest.TestCase):
    def test_golds_follow_build_order(self):
        _, convs, dropped = _fixture_convs()
        self.assertEqual(dropped, 2)  # the malformed id, once per conversation
        c = convs[0]
        self.assertEqual([q["question"] for q in c["qs"]],
                         ["What about topic3 in conv0?", "Repeated question?", "Repeated question?",
                          "Twin question?", "Which year?", "Open domain?"])
        self.assertEqual(c["golds"], ["topic3", "first", "second", "a trophy", "2022", "yes; because"])

    def test_misalignment_stops(self):
        data = _fixture()
        convs, _ = lss.build(data)
        convs[1]["qs"] = convs[1]["qs"][1:]
        with self.assertRaises(SystemExit):
            lrs.attach_gold(data, convs)


class ExposedSets(unittest.TestCase):
    def setUp(self):
        self._emb = study._EMB
        _, self.convs, _ = _fixture_convs()
        study._EMB = _fake_embeddings(self.convs)

    def tearDown(self):
        study._EMB = self._emb

    def saved_grid(self):
        grid = {str(lrs.K_MEM): {}}
        for cell in lrs.CONDITIONS.values():
            if cell:
                pc = lss.run_cell(self.convs, *cell, lrs.K_MEM, lrs.SELECTION_SEED)
                grid[str(lrs.K_MEM)].setdefault(cell[0], {})[cell[1]] = {"recall": lss.pooled(pc, 1)}
        return grid

    def test_reproduces_run_cell_and_respects_k(self):
        exposed = lrs.all_exposed(self.convs)
        report = lrs.check_retrieval(self.convs, exposed, self.saved_grid())
        self.assertEqual(set(report), {k for k, v in lrs.CONDITIONS.items() if v})
        for name, cells in exposed.items():
            for c in self.convs:
                self.assertEqual(len(cells[c["cid"]]), len(c["qs"]))
                for e in cells[c["cid"]]:
                    self.assertLessEqual(len(e), lrs.K_RETRIEVAL)
        # 75 turns per conversation, K=50: recency keeps only the last 50
        self.assertTrue(all(t.timestamp >= 25 for rows in exposed["recency50_dense"].values()
                            for e in rows for t in e))
        self.assertEqual(lss.pooled({c["cid"]: [(1, x) for x in lrs.recall_rows(self.convs, exposed["evidence_only"])[c["cid"]]]
                                     for c in self.convs}, 1), 1.0)

    def test_gate1_stops_on_saved_mismatch(self):
        grid = self.saved_grid()
        grid[str(lrs.K_MEM)]["recency"]["dense"]["recall"] += 1e-9
        with self.assertRaises(SystemExit):
            lrs.check_retrieval(self.convs, lrs.all_exposed(self.convs), grid)

    def test_gate1_stops_on_exposed_mismatch(self):
        # wrong size
        exposed = lrs.all_exposed(self.convs)
        exposed["keepall_dense"][0] = [e[:4] for e in exposed["keepall_dense"][0]]
        with self.assertRaises(SystemExit):
            lrs.check_retrieval(self.convs, exposed, self.saved_grid())
        # right size, but per-question recall differs from run_cell
        exposed = lrs.all_exposed(self.convs)
        c = self.convs[0]
        ev = [next(t for t in c["turns"] if q["evidence"] in t.cites) for q in c["qs"]]
        self.assertNotEqual(lrs.recall_rows(self.convs, exposed["keepall_dense"])[0], [1] * len(ev))
        exposed["keepall_dense"][0] = [[t] * lrs.K_RETRIEVAL for t in ev]  # evidence always present
        with self.assertRaises(SystemExit):
            lrs.check_retrieval(self.convs, exposed, self.saved_grid())


class Gates(unittest.TestCase):
    def test_digest(self):
        tags = {"models": [{"name": "qwen3.5:9b", "digest": "c97eb11d70b1" + "0" * 52}]}
        d = lrs.model_digest("qwen3.5:9b", tags)
        self.assertTrue(lrs.check_digest("qwen3.5:9b", d)["match"])
        with self.assertRaises(SystemExit):
            lrs.check_digest("qwen3.5:9b", "deadbeef" * 8)
        self.assertFalse(lrs.check_digest("qwen3:0.6b", "deadbeef")["checked"])
        with self.assertRaises(SystemExit):
            lrs.model_digest("missing:1b", tags)

    def test_synthetic_comparison(self):
        saved = [{"episode_id": 0, "question_id": i, "prediction": p} for i, p in enumerate(["a", "b"])]
        ok = lrs.compare_synthetic([(0, 0, "a", 1), (0, 1, "b", 0)], saved, 0.5)
        self.assertTrue(ok["predictions_identical"])
        with self.assertRaises(SystemExit):
            lrs.compare_synthetic([(0, 0, "a", 1), (0, 1, "c", 0)], saved, 0.5)
        with self.assertRaises(SystemExit):
            lrs.compare_synthetic([(0, 0, "a", 1), (0, 1, "b", 1)], saved, 0.5)

    def test_committed_synthetic_records_line_up(self):
        from llm_answer_study import N_EPISODES, build_conditions, normalize
        episodes = study.generate_episode_set(N_EPISODES, study.SEED, distractor_density=study.DISTRACTOR_DENSITY)
        conds, keys = build_conditions(episodes)
        rows = [json.loads(ln) for ln in lrs.SYNTH_RECORDS.read_text().splitlines()]
        rows = [r for r in rows if r["condition"] == lrs.SYNTH_CHECK_CONDITION]
        self.assertEqual([(r["episode_id"], r["question_id"]) for r in rows], keys)
        self.assertEqual([r["gold"] for r in rows], [g for _, g, _ in conds[lrs.SYNTH_CHECK_CONDITION]])
        self.assertEqual([int(normalize(r["prediction"]) == normalize(r["gold"])) for r in rows],
                         [r["correct"] for r in rows])
        acc = json.loads(lrs.SYNTH_SUMMARY.read_text())["conditions"][lrs.SYNTH_CHECK_CONDITION]["answer_accuracy"]
        self.assertEqual(sum(r["correct"] for r in rows), 149)
        self.assertEqual(sum(r["correct"] for r in rows) / len(rows), acc)


class Outputs(unittest.TestCase):
    def test_never_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            lrs.write_new(p, {"a": 1})
            with self.assertRaises(SystemExit):
                lrs.write_new(p, {"a": 2})
            self.assertEqual(json.loads(p.read_text()), {"a": 1})

    def test_paths_default_to_results_naacl(self):
        p = lrs.paths(lrs.OUT_DIR, "qwen3.5:9b")
        self.assertEqual(p["summary"], ROOT / "results/naacl/locomo_reader_qwen3.5_9b.json")
        self.assertEqual(lrs.parse_args(["read"]).model, "qwen3.5:9b")


def _rec(cond, cid, qi, present, pred, gold, cat=4):
    return {"condition": cond, "cid": cid, "q_index": qi, "category": cat, "question": f"q{cid}-{qi}",
            "gold": gold, "evidence_present": present, "prediction": pred, "done_reason": "stop",
            "prompt_tokens": 100}


class Summary(unittest.TestCase):
    def test_conditional_and_paired(self):
        recs = []
        for cid in range(2):
            recs += [_rec("keepall_dense", cid, 0, 1, "paris", "paris"),
                     _rec("keepall_dense", cid, 1, 0, "rome", "london", cat=2),
                     _rec("recency50_dense", cid, 0, 0, "", "paris"),
                     _rec("recency50_dense", cid, 1, 0, "no information available", "london", cat=2)]
        judged = {lrs.triple_key(r["question"], r["gold"], r["prediction"]): {"label": "CORRECT" if r["prediction"] == r["gold"] else "WRONG"}
                  for r in recs if r["prediction"]}
        scored = lrs.score_records(recs, judged)
        s = lrs.build_summary({"config": {}, "gates": {}}, scored)
        kd = s["conditions"]["keepall_dense"]
        self.assertEqual(kd["evidence_recall"]["mean"], 0.5)
        self.assertEqual(kd["judge"]["evidence_present"]["mean"], 1.0)
        self.assertEqual(kd["judge"]["evidence_absent"]["mean"], 0.0)
        self.assertEqual(kd["temporal"]["n"], 2)
        self.assertEqual(kd["temporal"]["f1"]["all"]["mean"], 0.0)
        self.assertEqual(kd["non_temporal"]["f1"]["all"]["mean"], 1.0)
        rd = s["conditions"]["recency50_dense"]
        self.assertEqual(rd["judge"]["all"]["mean"], 0.0)  # empty reply scored WRONG
        self.assertEqual(rd["abstain_rate"], 0.5)
        self.assertEqual(rd["judge"]["evidence_present"]["n"], 0)
        acc = s["contrasts"]["access_keepall_dense_vs_recency50_dense"]
        self.assertEqual(acc["judge"]["diff"], 0.5)
        self.assertEqual(acc["evidence_present"]["diff"], 0.5)
        self.assertEqual(acc["judge"]["n"], 4)
        self.assertNotIn("mixed_keepall_dense_vs_recency50_recency", s["contrasts"])

    def test_contrast_without_data(self):
        self.assertEqual(lrs.paired_contrast({}, {}), {"diff": None, "ci95": None})
        recs = [_rec("keepall_dense", 0, 0, 1, "paris", "paris"), _rec("recency50_dense", 0, 0, 0, "rome", "paris")]
        s = lrs.build_summary({"config": {}, "gates": {}}, lrs.score_records(recs, {}))
        acc = s["contrasts"]["access_keepall_dense_vs_recency50_dense"]
        self.assertIsNone(acc["judge"]["diff"])
        self.assertEqual(acc["f1"]["diff"], 1.0)

    def test_report_needs_judge_labels_unless_plumbing(self):
        recs = [_rec(c, 0, 0, 1, "paris", "paris") for c in lrs.CONDITIONS]
        for plumbing in (False, True):
            with tempfile.TemporaryDirectory() as d:
                p = lrs.paths(Path(d), "m:1b")
                p["run"].write_text(json.dumps({"config": {"n_questions": 1, "plumbing_only": plumbing}, "gates": {}}))
                p["records"].write_text("".join(json.dumps(r) + "\n" for r in recs))
                args = lrs.parse_args(["report", "--out-dir", d, "--model", "m:1b"])
                if plumbing:
                    with mock.patch("builtins.print"):
                        lrs.cmd_report(args)
                    self.assertTrue(p["summary"].exists())
                else:
                    with self.assertRaises(SystemExit):
                        lrs.cmd_report(args)
                    self.assertFalse(p["summary"].exists())


class HandCheck(unittest.TestCase):
    def scored(self):
        rng = random.Random(0)
        recs = []
        for i in range(400):
            gold = f"g{i % 50}"
            pred = gold if rng.random() < 0.5 else f"p{i}"
            recs.append(_rec("keepall_dense", i % 10, i, 1, pred, gold))
        judged = {lrs.triple_key(r["question"], r["gold"], r["prediction"]):
                  {"label": "CORRECT" if rng.random() < 0.6 else "WRONG"} for r in recs}
        return lrs.score_records(recs, judged)

    def test_quotas_and_determinism(self):
        items = lrs.sample_hand_check(self.scored())
        self.assertEqual(len(items), 50)
        counts = {}
        for it in items:
            counts[tuple(it["stratum"])] = counts.get(tuple(it["stratum"]), 0) + 1
        self.assertEqual(counts, lrs.HAND_CHECK_QUOTAS)
        self.assertEqual(sorted(it["item"] for it in items), list(range(1, 51)))
        self.assertEqual([it["key"] for it in items], [it["key"] for it in lrs.sample_hand_check(self.scored())])

    def test_sheet_and_agreement_files(self):
        rng = random.Random(1)
        recs = [_rec("keepall_dense", i % 10, i, 1, f"g{i % 7}" if rng.random() < 0.5 else f"p{i}", f"g{i % 7}")
                for i in range(300)]
        with tempfile.TemporaryDirectory() as d:
            args = lrs.parse_args(["sheet", "--out-dir", d, "--model", "tiny:1b"])
            p = lrs.paths(Path(d), "tiny:1b")
            p["records"].write_text("".join(json.dumps(r) + "\n" for r in recs))
            with self.assertRaises(SystemExit):  # no judge labels yet
                lrs.cmd_sheet(args)
            with open(p["judge"], "w") as fh:
                for r in recs:
                    k = lrs.triple_key(r["question"], r["gold"], r["prediction"])
                    fh.write(json.dumps({"key": k, "ok": True,
                                         "label": "CORRECT" if rng.random() < 0.6 else "WRONG"}) + "\n")
            lrs.cmd_sheet(args)
            with open(p["check_dir"] / "sheet.csv", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 50)
            self.assertEqual(list(rows[0]), ["item", "question", "gold_answer", "generated_answer", "label", "note"])
            with self.assertRaises(SystemExit):
                lrs.cmd_sheet(args)  # never overwrites
            with open(p["check_dir"] / "annotated.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                for row in rows:
                    w.writerow(dict(row, label="WRONG"))
            lrs.cmd_agreement(args)
            res = json.loads((p["check_dir"] / "agreement.json").read_text())
            self.assertEqual(res["n"], 50)
            self.assertAlmostEqual(res["raw_agreement"], 25 / 50)
            with self.assertRaises(SystemExit):
                lrs.cmd_agreement(args)

    def test_weighted_agreement(self):
        items = [{"item": 1, "stratum": ["CORRECT", "f1>=0.5"], "judge_label": "CORRECT", "stratum_size": 90},
                 {"item": 2, "stratum": ["CORRECT", "f1>=0.5"], "judge_label": "CORRECT", "stratum_size": 90},
                 {"item": 3, "stratum": ["WRONG", "f1<0.5"], "judge_label": "WRONG", "stratum_size": 10},
                 {"item": 4, "stratum": ["WRONG", "f1<0.5"], "judge_label": "WRONG", "stratum_size": 10}]
        with tempfile.TemporaryDirectory() as d:
            key, ann = Path(d) / "key.json", Path(d) / "annotated.csv"
            key.write_text(json.dumps({"items": items}))
            with open(ann, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["item", "question", "gold_answer", "generated_answer", "label", "note"])
                for i, lab in [(1, "CORRECT"), (2, "correct"), (3, "CORRECT"), (4, "WRONG")]:
                    w.writerow([i, "", "", "", lab, ""])
            res = lrs.hand_check_agreement(ann, key)
        self.assertEqual(res["raw_agreement"], 0.75)
        self.assertAlmostEqual(res["weighted_agreement"], 0.9 * 1.0 + 0.1 * 0.5)

    def test_fallback_items_added_without_changing_the_sample(self):
        scored = self.scored()
        base = lrs.sample_hand_check(scored)
        base_keys = {it["key"] for it in base}
        keys = sorted({lrs.triple_key(r["question"], r["gold"], r["prediction"]) for r in scored})
        fb = {k for k in keys if k not in base_keys}
        fb = set(sorted(fb)[:7]) | {sorted(base_keys)[0]}  # 7 outside the sample, 1 inside it
        items = lrs.add_fallback_items(lrs.sample_hand_check(scored), scored, fb)
        self.assertEqual(len(items), 57)
        self.assertEqual({it["key"] for it in items if it["set"] == "stratified"}, base_keys)
        self.assertEqual({it["key"] for it in items if it["fallback"]}, fb)
        self.assertEqual(sorted(it["item"] for it in items), list(range(1, 58)))

    def test_agreement_keeps_fallback_separate(self):
        items = [{"item": 1, "stratum": ["CORRECT", "f1>=0.5"], "judge_label": "CORRECT", "stratum_size": 90,
                  "set": "stratified", "fallback": False},
                 {"item": 2, "stratum": ["WRONG", "f1<0.5"], "judge_label": "WRONG", "stratum_size": 10,
                  "set": "stratified", "fallback": True},
                 {"item": 3, "stratum": None, "judge_label": "WRONG", "set": "fallback", "fallback": True}]
        with tempfile.TemporaryDirectory() as d:
            key, ann = Path(d) / "key.json", Path(d) / "annotated.csv"
            key.write_text(json.dumps({"items": items}))
            with open(ann, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["item", "question", "gold_answer", "generated_answer", "label", "note"])
                for i, lab in [(1, "CORRECT"), (2, "WRONG"), (3, "CORRECT")]:
                    w.writerow([i, "", "", "", lab, ""])
            res = lrs.hand_check_agreement(ann, key)
        self.assertEqual(res["n"], 2)
        self.assertEqual(res["raw_agreement"], 1.0)
        self.assertEqual(res["fallback"], {"n": 2, "agree": 1, "judge_labels": {"WRONG": 2}})


@unittest.skipUnless(lrs.DATA.exists(), "data/locomo/locomo10.json not present")
class RealData(unittest.TestCase):
    def test_questions_golds_and_dates(self):
        convs, dropped = lrs.load_convs()
        self.assertEqual(sum(len(c["qs"]) for c in convs), 1122)
        self.assertEqual(dropped, 5)
        for c in convs:
            self.assertEqual(len(c["golds"]), len(c["qs"]))
            for q in c["qs"]:
                turn = next(t for t in c["turns"] if q["evidence"] in t.cites)
                self.assertRegex(lrs.reader_line(turn, c["dates"]), r"^\[.+\] .+: ")
        gina = [g for q, g in zip(convs[1]["qs"], convs[1]["golds"])
                if q["question"] == "What did Gina receive from a dance contest?"]
        self.assertEqual(gina, ["a trophy"])


class JudgeFallback(unittest.TestCase):
    """The capped retry is used only after JSONDecodeError/timeout, and reads the first JSON object."""

    def test_first_json_object_ignores_repeated_tail(self):
        t = '{"label": "WRONG", "reason": "x \'Brave\'."}\nilles\'."}\nilles\'."}\nil'
        self.assertEqual(lrs.first_json_object(t), {"label": "WRONG", "reason": "x 'Brave'."})
        self.assertEqual(lrs.first_json_object(' {"label": "CORRECT"}'), {"label": "CORRECT"})

    def _run_judge(self, first_result):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            p = lrs.paths(out, lrs.DEFAULT_MODEL)
            rec = {"question": "q", "gold": "g", "prediction": "p"}
            p["records"].write_text(json.dumps(rec) + "\n")
            capped = {"ok": True, "parsed": {"label": "WRONG", "reason": "r"}, "model_version": "v",
                      "finish_reason": "MAX_TOKENS"}
            import locomo_provenance_validation as lpv
            with mock.patch.object(lpv, "call", return_value=first_result), \
                 mock.patch.object(lpv, "load_key", return_value="k"), \
                 mock.patch.object(lpv, "ctx", return_value=None), \
                 mock.patch.object(lrs, "call_capped", return_value=capped) as cc:
                lrs.cmd_judge(type("A", (), {"out_dir": out, "model": lrs.DEFAULT_MODEL})())
            rows = [json.loads(l) for l in p["judge"].read_text().splitlines()]
            return rows, cc.call_count

    def test_success_is_untouched(self):
        rows, n = self._run_judge({"ok": True, "parsed": {"label": "CORRECT", "reason": "r"}, "model_version": "v"})
        self.assertEqual(n, 0)
        self.assertEqual(rows[0]["label"], "CORRECT")
        self.assertNotIn("fallback", rows[0])

    def test_decode_error_and_timeout_use_fallback(self):
        for err in ("JSONDecodeError", "timeout"):
            rows, n = self._run_judge({"ok": False, "error": err})
            self.assertEqual(n, 1)
            self.assertTrue(rows[0]["ok"])
            self.assertTrue(rows[0]["fallback"])
            self.assertEqual(rows[0]["label"], "WRONG")

    def test_other_errors_do_not_use_fallback(self):
        rows, n = self._run_judge({"ok": False, "error": "HTTP 400"})
        self.assertEqual(n, 0)
        self.assertFalse(rows[0]["ok"])


if __name__ == "__main__":
    unittest.main()
