"""Tests for the selection rules in neurips_experiments/study.py.

Run from the repo root (standard library only; pytest also works if you have it):

    python -m unittest discover -s tests -v

ExistingRulesUnchanged
    Every selection rule that existed before Task 3 (random, recency, jaccard, dense,
    oracle) is recomputed from the fixed seed and compared, question by question, with
    results/neurips/per_question_records.jsonl. That file was committed before the Task 3
    rules were added, so it is an independent record of the old behaviour: if adding a
    rule changes what an old rule retains or selects, this fails.

NewRuleContract
    Structural properties of the Task 3 rules: they return exactly k items when at least
    k were retained, never an item that was not retained, and the same output for the same
    seed. These run on a small episode set drawn with TEST_SEED, which is deliberately not
    the study seed: no test here computes the new rules' recall on a pre-specified grid
    cell (see design/prespec_task3_selection.md).

Bm25Behaviour
    Hand-checkable toy cases showing the rule is BM25 (term frequency and IDF over the
    retained candidates), tokenized like the Jaccard rule, with the recency tie-break.

DenseRerankBehaviour
    Toy cases with hand-written dense vectors and cross-encoder scores, injected the same
    way the SQuAD and LoCoMo scripts inject theirs. No model is loaded.

RerankCache
    The committed cross-encoder score cache for the synthetic environment covers every
    (query, fact) pair the generator can emit and records the pinned model revision; a
    cache from a different revision is refused.
"""
from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "neurips_experiments"))

import study  # noqa: E402

COMMITTED_RECORDS = ROOT / "results" / "neurips" / "per_question_records.jsonl"

# The rules that existed before Task 3. Listed here, not read from study.SELECTION_RULES,
# so that adding a rule to the harness cannot silently shrink or grow what this checks.
EXISTING_RULES = ["random", "recency", "jaccard", "dense", "oracle"]


class ExistingRulesUnchanged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.committed = {}
        with open(COMMITTED_RECORDS) as f:
            for line in f:
                r = json.loads(line)
                key = (r["informative"], r["retention"], r["selection"])
                cls.committed.setdefault(key, []).append(r)
        cls.episodes = study.generate_episode_set(
            study.N_EPISODES, study.SEED, distractor_density=study.DISTRACTOR_DENSITY
        )

    def test_committed_records_cover_every_existing_cell(self):
        expected = {
            (informative, ret, sel)
            for informative in (True, False)
            for ret in study.RETENTION_RULES
            for sel in EXISTING_RULES
        }
        self.assertEqual(set(self.committed), expected)

    def test_existing_rules_reproduce_committed_records_exactly(self):
        fields = ("episode_id", "question_id", "required_fact_id", "retained_ids",
                  "selected_ids", "retained", "recalled", "delay")
        for (informative, ret, sel), old in sorted(self.committed.items()):
            with self.subTest(informative=informative, retention=ret, selection=sel):
                new = study.run_cell(
                    self.episodes, ret, sel, informative, study.K_MEMORY,
                    study.K_RETRIEVAL, study.DISTRACTOR_DENSITY, study.SEED,
                )
                self.assertEqual(len(new), len(old))
                for n, o in zip(new, old):
                    self.assertEqual(
                        tuple(getattr(n, f) for f in fields), tuple(o[f] for f in fields)
                    )


# --------------------------------------------------------------------------
# Task 3 rules
# --------------------------------------------------------------------------

NEW_RULES = ["bm25", "dense_rerank"]
TEST_SEED = 7  # not study.SEED, on purpose
K_RETRIEVAL = 3


def small_episode_set():
    return study.generate_episode_set(40, TEST_SEED, distractor_density=0.3)


class TextFact:
    """A free-text item with the attributes the rules read, as the SQuAD and LoCoMo
    scripts build them. The timestamp is the position in the stream."""

    def __init__(self, fact_id, content):
        self.fact_id = fact_id
        self.content = content
        self.timestamp = fact_id
        self.fact_type = "relevant"


def fact(fact_id, text):
    return TextFact(fact_id, text)


class NewRuleContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = small_episode_set()

    def buffers(self):
        """(retained buffer, question) pairs across retention rules and budgets."""
        for ret in study.RETENTION_RULES:
            for k_mem in (2, 5, 20):
                rng = random.Random(TEST_SEED)
                for ep in self.episodes:
                    buf = study.retain(ret, ep.facts, k_mem, rng)
                    for q in ep.questions:
                        yield buf, q

    def test_returns_exactly_k_retained_items(self):
        # Exactly k whenever at least k items were retained; all of them otherwise (a
        # budget of 2 leaves fewer than k=3 to choose from).
        for rule in NEW_RULES:
            n_full = 0
            for buf, q in self.buffers():
                for informative in (True, False):
                    out = study.select(rule, buf, q.text(informative), K_RETRIEVAL,
                                       q.required_fact_id, random.Random(0))
                    self.assertEqual(len(out), min(K_RETRIEVAL, len(buf)), rule)
                    ids = [f.fact_id for f in out]
                    self.assertEqual(len(set(ids)), len(ids), f"{rule} returned a duplicate")
                    n_full += len(buf) >= K_RETRIEVAL
            self.assertGreater(n_full, 0, "no buffer held at least k items")

    def test_never_returns_an_item_that_was_not_retained(self):
        for rule in NEW_RULES:
            for buf, q in self.buffers():
                for informative in (True, False):
                    out = study.select(rule, buf, q.text(informative), K_RETRIEVAL,
                                       q.required_fact_id, random.Random(0))
                    retained = {id(f) for f in buf}
                    self.assertTrue(all(id(f) in retained for f in out), rule)

    def test_empty_buffer_returns_nothing(self):
        for rule in NEW_RULES:
            self.assertEqual(
                study.select(rule, [], "What is the token?", K_RETRIEVAL, 0, random.Random(0)),
                [],
            )

    def test_same_seed_gives_same_output(self):
        for rule in NEW_RULES:
            for ret in study.RETENTION_RULES:
                for informative in (True, False):
                    runs = [
                        study.run_cell(self.episodes, ret, rule, informative, 5,
                                       K_RETRIEVAL, 0.3, TEST_SEED)
                        for _ in range(2)
                    ]
                    self.assertEqual(
                        [r.selected_ids for r in runs[0]],
                        [r.selected_ids for r in runs[1]],
                        f"{rule} is not deterministic under {ret}",
                    )

    def test_output_does_not_depend_on_the_rng(self):
        """The new rules are deterministic functions of (candidates, query): they must
        not consume or depend on the random stream."""
        for rule in NEW_RULES:
            for buf, q in self.buffers():
                rng = random.Random(1)
                state = rng.getstate()
                a = study.select(rule, buf, q.text(True), K_RETRIEVAL, q.required_fact_id, rng)
                self.assertEqual(rng.getstate(), state, f"{rule} consumed the rng")
                b = study.select(rule, buf, q.text(True), K_RETRIEVAL, q.required_fact_id,
                                 random.Random(2))
                self.assertEqual([f.fact_id for f in a], [f.fact_id for f in b])


class Bm25Behaviour(unittest.TestCase):
    def select(self, facts, query, k):
        out = study.select("bm25", facts, query, k, -1, random.Random(0))
        return [f.fact_id for f in out]

    def test_term_frequency_ranks_above_recency(self):
        # Facts 0 and 1 have the same token SET and the same length, so Jaccard ties and
        # falls back to recency (fact 1). BM25 counts occurrences: fact 0 says "apple"
        # three times and must rank first.
        facts = [
            fact(0, "apple apple apple pear kiwi"),
            fact(1, "apple pear pear pear kiwi"),
            fact(2, "the train left the station early"),
            fact(3, "rain is expected over the weekend"),
            fact(4, "she parked the car outside"),
        ]
        self.assertEqual(self.select(facts, "apple", 2), [0, 1])
        jac = study.select("jaccard", facts, "apple", 2, -1, random.Random(0))
        self.assertEqual([f.fact_id for f in jac], [1, 0])

    def test_rare_query_term_outweighs_common_one(self):
        # "station" is in every fact but one; "orchid" is in exactly one. A query naming
        # both must rank the fact with the rare term first (IDF over the candidates).
        facts = [
            fact(0, "the orchid is by the window"),
            fact(1, "the station is closed today"),
            fact(2, "the station is open late"),
            fact(3, "the station is being repainted"),
            fact(4, "the station is far away"),
        ]
        self.assertEqual(self.select(facts, "orchid station", 1), [0])

    def test_tokenized_like_the_jaccard_rule(self):
        # Lowercased, alphanumeric runs only: case and punctuation must not matter.
        facts = [
            fact(0, "Nothing relevant here."),
            fact(1, "Her PASSWORD, apparently: Orchid-42!"),
            fact(2, "Lunch was at noon."),
            fact(3, "The meeting ran long."),
        ]
        self.assertEqual(self.select(facts, "password?", 1), [1])
        self.assertEqual(self.select(facts, "ORCHID", 1), [1])
        self.assertEqual(self.select(facts, "42", 1), [1])

    def test_ties_go_to_the_most_recent_item(self):
        facts = [
            fact(0, "the code is amber"),
            fact(1, "lunch was at noon"),
            fact(2, "the code is amber"),
            fact(3, "rain is expected"),
            fact(4, "the code is amber"),
        ]
        self.assertEqual(self.select(facts, "code", 3), [4, 2, 0])

    def test_no_lexical_overlap_falls_back_to_recency(self):
        facts = [fact(i, t) for i, t in enumerate(
            ["the code is amber", "lunch was at noon", "rain is expected", "she left early"]
        )]
        self.assertEqual(self.select(facts, "zebra", 3), [3, 2, 1])


def unit(*xs):
    import numpy as np

    v = np.asarray(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


class DenseRerankBehaviour(unittest.TestCase):
    QUERY = "where is the key?"

    def setUp(self):
        self._saved = (study._EMB, study._RERANK)

    def tearDown(self):
        study._EMB, study._RERANK = self._saved

    def inject(self, facts, dense_sims, ce_scores):
        """Give fact i cosine similarity dense_sims[i] to the query and cross-encoder
        score ce_scores[i]."""
        study._EMB = {self.QUERY: unit(1.0, 0.0)}
        for f, c in zip(facts, dense_sims):
            study._EMB[f.content] = unit(c, (1.0 - c * c) ** 0.5)
        study._RERANK = {(self.QUERY, f.content): s for f, s in zip(facts, ce_scores)}

    def select(self, facts, k):
        out = study.select("dense_rerank", facts, self.QUERY, k, -1, random.Random(0))
        return [f.fact_id for f in out]

    def test_candidate_pool_size_is_the_documented_constant(self):
        self.assertEqual(study.RERANK_CANDIDATES, 20)

    def test_cross_encoder_order_replaces_dense_order_within_the_pool(self):
        facts = [fact(i, f"item {i}") for i in range(4)]
        self.inject(facts, dense_sims=[0.9, 0.8, 0.7, 0.6], ce_scores=[-3.0, 5.0, 0.5, 2.0])
        dense = study.select("dense", facts, self.QUERY, 3, -1, random.Random(0))
        self.assertEqual([f.fact_id for f in dense], [0, 1, 2])
        self.assertEqual(self.select(facts, 3), [1, 3, 2])

    def test_only_the_dense_top_candidates_are_reranked(self):
        # 25 items. Dense similarity falls with the index, so the pool is items 0..19.
        # Item 22 has by far the best cross-encoder score but is outside the pool, so it
        # must not be returned; item 19, the last one inside, must come first.
        n = study.RERANK_CANDIDATES + 5
        facts = [fact(i, f"item {i}") for i in range(n)]
        dense_sims = [0.99 - 0.02 * i for i in range(n)]
        ce = [0.0] * n
        ce[22] = 100.0
        ce[19] = 9.0
        ce[3] = 4.0
        self.inject(facts, dense_sims, ce)
        self.assertEqual(self.select(facts, 2), [19, 3])

    def test_ties_go_to_the_most_recent_item(self):
        facts = [fact(i, f"item {i}") for i in range(5)]
        self.inject(facts, dense_sims=[0.5, 0.6, 0.7, 0.8, 0.9], ce_scores=[1.0, 2.0, 2.0, 1.0, 2.0])
        self.assertEqual(self.select(facts, 4), [4, 2, 1, 3])

    def test_missing_score_fails_loudly(self):
        facts = [fact(i, f"item {i}") for i in range(3)]
        self.inject(facts, dense_sims=[0.9, 0.8, 0.7], ce_scores=[1.0, 2.0, 3.0])
        del study._RERANK[(self.QUERY, "item 1")]
        with self.assertRaises(KeyError):
            self.select(facts, 2)


class RerankCache(unittest.TestCase):
    def setUp(self):
        self._saved = (study._RERANK, study.RESULTS_DIR)

    def tearDown(self):
        study._RERANK, study.RESULTS_DIR = self._saved

    def test_committed_cache_covers_every_synthetic_pair(self):
        import embed_cache

        study._RERANK = None
        scores = study._rerank_scores()
        facts, queries = embed_cache.all_strings()
        self.assertEqual(len(scores), len(facts) * len(queries))
        for q in queries:
            for f in facts:
                self.assertIn((q, f), scores)

    def test_committed_cache_records_the_pinned_revision(self):
        meta = json.loads((study.RESULTS_DIR / "rerank_scores_meta.json").read_text())
        self.assertEqual(meta["model"], "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.assertEqual(meta["model"], study.RERANK_MODEL)
        self.assertEqual(meta["revision"], study.RERANK_REVISION)
        self.assertRegex(meta["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(meta["rerank_candidates"], study.RERANK_CANDIDATES)

    def test_cache_from_another_revision_is_refused(self):
        real = study.RESULTS_DIR
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "rerank_scores.npz").write_bytes((real / "rerank_scores.npz").read_bytes())
            meta = json.loads((real / "rerank_scores_meta.json").read_text())
            meta["revision"] = "0" * 40
            (tmp / "rerank_scores_meta.json").write_text(json.dumps(meta))
            study.RESULTS_DIR = tmp
            study._RERANK = None
            with self.assertRaises(RuntimeError):
                study._rerank_scores()


if __name__ == "__main__":
    unittest.main()
