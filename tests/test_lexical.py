"""Check BM25 scoring, ranking, pseudo-relevance feedback and the lexical parameter files."""

import math
import tempfile
from dataclasses import replace
import unittest
from pathlib import Path

from agreewise.corpus import Corpus
from agreewise.evaluation import evaluate_ranking
from agreewise.index import InvertedIndex
from agreewise.lexical import (
    BM25Params,
    LexicalRetriever,
    PRFParams,
    bm25_scores,
    expand_query,
    idf,
    load_lexical_params,
    query_weights,
    rank,
    rank_matched,
    save_lexical_params,
)

from .fixtures import TEST_DOC, write_raw_dir


class BM25Test(unittest.TestCase):
    def setUp(self):
        # N = 3, avgdl = 2
        self.index = InvertedIndex([["share", "data", "share"], ["data", "locat"], ["cooki"]])

    def test_idf(self):
        self.assertAlmostEqual(idf(self.index, "share"), math.log(1 + 2.5 / 1.5))
        self.assertAlmostEqual(idf(self.index, "data"), math.log(1 + 1.5 / 2.5))
        self.assertGreater(idf(self.index, "unseen"), idf(self.index, "share"))

    def test_score_matches_formula(self):
        k1, b = 1.2, 0.75
        scores = bm25_scores(self.index, {"share": 1.0}, BM25Params(k1, b))
        tf, dl, avgdl = 2, 3, 2.0
        expected = idf(self.index, "share") * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
        self.assertAlmostEqual(scores[0], expected)
        self.assertEqual(scores[1:], [0.0, 0.0])

    def test_length_normalisation(self):
        # "data" occurs once in a 3-token and once in a 2-token document
        with_norm = bm25_scores(self.index, {"data": 1.0}, BM25Params(b=0.75))
        without = bm25_scores(self.index, {"data": 1.0}, BM25Params(b=0.0))
        self.assertGreater(with_norm[1], with_norm[0])
        self.assertAlmostEqual(without[0], without[1])

    def test_query_weights_are_linear(self):
        once = bm25_scores(self.index, {"share": 1.0})
        twice = bm25_scores(self.index, query_weights(["share", "share"]))
        self.assertAlmostEqual(twice[0], 2 * once[0])

    def test_rank_breaks_ties_by_position(self):
        self.assertEqual(rank([0.5, 2.0, 0.5, 0.0]), [1, 0, 2, 3])

    def test_rank_matched_leaves_out_zero_scores(self):
        self.assertEqual(rank_matched([0.5, 2.0, 0.5, 0.0]), [1, 0, 2])
        self.assertEqual(rank_matched([0.0, 0.0]), [])

    def test_rejects_bad_parameters(self):
        for bad in ({"k1": -0.1}, {"b": -0.1}, {"b": 1.5}):
            with self.assertRaises(ValueError):
                BM25Params(**bad)
        BM25Params(k1=0.0, b=0.0), BM25Params(b=1.0)  # the bounds themselves are allowed

    def test_empty_query_and_index(self):
        self.assertEqual(bm25_scores(self.index, {}), [0.0, 0.0, 0.0])
        self.assertEqual(bm25_scores(InvertedIndex([]), {"share": 1.0}), [])


class PRFTest(unittest.TestCase):
    def setUp(self):
        self.index = InvertedIndex([
            ["share", "data", "advertis"],
            ["share", "advertis", "partner"],
            ["market", "partner", "disclos"],  # no query term, but shares "partner" with doc 1
            ["cooki", "store"],
        ])
        self.query = {"share": 1.0}
        self.scores = bm25_scores(self.index, self.query)

    def test_feedback_reaches_passages_without_query_terms(self):
        expanded = expand_query(self.index, self.query, self.scores, PRFParams(fb_docs=2, fb_terms=5, weight=0.5))
        self.assertIn("partner", expanded)
        self.assertNotIn("cooki", expanded)
        new_scores = bm25_scores(self.index, expanded)
        self.assertEqual(self.scores[2], 0.0)
        self.assertGreater(new_scores[2], 0.0)
        self.assertEqual(new_scores[3], 0.0)

    def test_weights_are_mixed_and_scaled(self):
        expanded = expand_query(self.index, self.query, self.scores, PRFParams(fb_docs=2, fb_terms=3, weight=0.4))
        self.assertLessEqual(len(set(expanded) - set(self.query)), 3)
        self.assertTrue(all(0 < w <= 1.0 + 1e-9 for w in expanded.values()))
        self.assertGreaterEqual(expanded["share"], 0.6)  # original part (1 - weight) * 1

    def test_no_feedback_cases_return_the_query(self):
        self.assertEqual(expand_query(self.index, self.query, self.scores, PRFParams(weight=0.0)), self.query)
        no_match = {"unseen": 1.0}
        self.assertEqual(expand_query(self.index, no_match, bm25_scores(self.index, no_match)), no_match)
        self.assertEqual(expand_query(self.index, {}, self.scores), {})


class RetrieverTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.corpus = Corpus.from_raw(write_raw_dir(self.tmp / "raw"))

    def tearDown(self):
        self._tmp.cleanup()

    def test_scores_one_value_per_passage(self):
        retriever = LexicalRetriever(self.corpus)
        scores = retriever.score(TEST_DOC, "can i delete my data?")
        self.assertEqual(len(scores), len(self.corpus.passages(TEST_DOC)))
        self.assertEqual(scores[0], 0.0)  # "This policy explains our practices."
        # sentence 1 matches "delet" and "data", sentence 2 only "delet"
        self.assertEqual(retriever.rank(TEST_DOC, "can i delete my data?")[:2], [1, 2])
        self.assertEqual(retriever.name, "BM25")
        self.assertEqual(LexicalRetriever(self.corpus, prf=PRFParams()).name, "BM25+PRF")

    def test_evaluate_ranking(self):
        # majority gold is sentence 2, which BM25 ranks second
        result = evaluate_ranking(self.corpus, LexicalRetriever(self.corpus), "test", "majority")
        self.assertEqual(result["questions"], 1)
        self.assertAlmostEqual(result["MRR"], 0.5)
        self.assertAlmostEqual(result["nDCG@10"], 1 / math.log2(3))
        self.assertAlmostEqual(result["Recall@5"], 1.0)

    def test_rank_matched_keeps_only_passages_sharing_a_term(self):
        retriever = LexicalRetriever(self.corpus)
        question = "can i delete my data?"
        self.assertEqual(retriever.rank(TEST_DOC, question), [1, 2, 0])
        self.assertEqual(retriever.rank_matched(TEST_DOC, question), [1, 2])

    def test_evaluate_ranking_matched_only(self):
        # Only sentence 0 shares a term with this question; the majority gold is sentence 2.
        # Ranking every passage puts sentence 2 third, in document order; it was not retrieved.
        question = replace(self.corpus.questions_in("test")[0], text="what does this policy explain?")
        retriever = LexicalRetriever(self.corpus)
        ranked_all = evaluate_ranking(self.corpus, retriever, rule="majority", questions=[question])
        matched = evaluate_ranking(self.corpus, retriever, rule="majority", questions=[question], matched_only=True)
        self.assertAlmostEqual(ranked_all["MRR"], 1 / 3)
        self.assertEqual(matched["MRR"], 0.0)
        self.assertEqual(matched["Recall@5"], 0.0)

    def test_params_round_trip(self):
        params = {"sentence": (BM25Params(0.9, 0.5), PRFParams(2, 20, 0.1))}
        path = self.tmp / "results" / "params.json"
        save_lexical_params(path, params)
        self.assertEqual(load_lexical_params(path), params)


if __name__ == "__main__":
    unittest.main()
