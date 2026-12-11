"""End-to-end tests for hybrid retrieval and not-found answerability."""

import math
import tempfile
import unittest
from pathlib import Path

from agreewise.answerability import (
    format_signal_and_threshold,
    is_borderline,
    predict_not_found,
    top_score,
    tune_threshold,
)
from agreewise.corpus import Corpus
from agreewise.evaluation import evaluate_answerability
from agreewise.hybrid import HybridRetriever, rrf_scores
from agreewise.metrics import precision_recall_f1
from agreewise.pipeline import AgreeWise

from .fixtures import TEST_DOC, TRAIN_DOC, write_raw_dir


class FixedRetriever:
    """Returns fixed scores, to test fusion without real retrievers."""

    def __init__(self, scores, granularity="sentence", name="Fixed"):
        self.scores, self.granularity, self.name = scores, granularity, name

    def score(self, doc_id, question):
        return list(self.scores)

    def rank(self, doc_id, question):
        return sorted(range(len(self.scores)), key=lambda d: (-self.scores[d], d))


class RRFTest(unittest.TestCase):
    def test_rrf_scores(self):
        scores = rrf_scores([[0, 1, 2], [2, 0, 1]], k=10)
        self.assertAlmostEqual(scores[0], 1 / 11 + 1 / 12)
        self.assertAlmostEqual(scores[1], 1 / 12 + 1 / 13)
        self.assertAlmostEqual(scores[2], 1 / 13 + 1 / 11)

    def test_rrf_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            rrf_scores([])
        with self.assertRaises(ValueError):
            rrf_scores([[0, 1], [0, 1, 2]])

    def test_hybrid_combines_rankings(self):
        a = FixedRetriever([3.0, 2.0, 1.0, 0.0])  # ranks 0, 1, 2, 3
        b = FixedRetriever([0.1, 0.9, 0.8, 0.0])  # ranks 1, 2, 0, 3
        hybrid = HybridRetriever([a, b], k=60)
        self.assertEqual(hybrid.rank("doc", "q"), [1, 0, 2, 3])
        self.assertEqual(hybrid.granularity, "sentence")
        self.assertIs(hybrid.answerability_source, b)  # last component by default

    def test_hybrid_rejects_mixed_granularities(self):
        with self.assertRaises(ValueError):
            HybridRetriever([FixedRetriever([1.0]), FixedRetriever([1.0], granularity="paragraph")])


class ThresholdTest(unittest.TestCase):
    def test_separable(self):
        t = tune_threshold([0.1, 0.2, 0.8, 0.9], [True, True, False, False])
        self.assertAlmostEqual(t, 0.5)
        self.assertTrue(predict_not_found(0.2, t))
        self.assertFalse(predict_not_found(0.8, t))

    def test_noisy_picks_best_f1(self):
        # cut after 0.3: TP=2, FP=1, FN=0 -> F1 0.8; cut after 0.1: F1 2/3; after 0.5: F1 4/6.5
        t = tune_threshold([0.1, 0.2, 0.3, 0.5, 0.9], [True, False, True, False, False])
        self.assertAlmostEqual(t, 0.4)

    def test_ties_are_not_split(self):
        t = tune_threshold([0.5, 0.5, 0.9], [True, False, False])
        self.assertTrue(t > 0.5)  # both 0.5s fall on the same side

    def test_borderline_band_is_relative_to_threshold(self):
        # default margin 5%: the band around 0.5 is [0.475, 0.525], around 4.0 it is [3.8, 4.2]
        self.assertTrue(is_borderline(0.5, 0.5))
        self.assertTrue(is_borderline(0.49, 0.5))
        self.assertTrue(is_borderline(0.52, 0.5))
        self.assertFalse(is_borderline(0.47, 0.5))
        self.assertFalse(is_borderline(0.53, 0.5))
        self.assertTrue(is_borderline(3.85, 4.0))
        self.assertFalse(is_borderline(3.7, 4.0))
        self.assertTrue(is_borderline(0.47, 0.5, margin=0.1))

    def test_signal_and_threshold_never_look_equal_when_they_differ(self):
        self.assertEqual(format_signal_and_threshold(0.578, 0.4759), ("0.578", "0.476"))
        self.assertEqual(format_signal_and_threshold(0.4759146, 0.4759195), ("0.47591", "0.47592"))
        self.assertEqual(format_signal_and_threshold(2.5, 2.5), ("2.500000", "2.500000"))  # truly equal

    def test_all_positive_cut_and_errors(self):
        t = tune_threshold([0.3, 0.6], [True, True])
        self.assertTrue(predict_not_found(0.6, t))
        with self.assertRaises(ValueError):
            tune_threshold([0.1], [False])
        with self.assertRaises(ValueError):
            tune_threshold([], [])

    def test_top_score_uses_answerability_source(self):
        lexical = FixedRetriever([5.0, 1.0])
        dense = FixedRetriever([0.3, 0.7])
        self.assertEqual(top_score(lexical, "d", "q"), 5.0)
        self.assertEqual(top_score(HybridRetriever([lexical, dense]), "d", "q"), 0.7)
        self.assertEqual(top_score(FixedRetriever([]), "d", "q"), 0.0)


class PrecisionRecallTest(unittest.TestCase):
    def test_values(self):
        p, r, f1 = precision_recall_f1([True, True, False, False], [True, False, True, False])
        self.assertEqual((p, r), (0.5, 0.5))
        self.assertAlmostEqual(f1, 0.5)

    def test_no_positive_predictions(self):
        self.assertEqual(precision_recall_f1([False, False], [True, False]), (0.0, 0.0, 0.0))


class AnswerabilityEvaluationTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.corpus = Corpus.from_raw(write_raw_dir(self.root / "raw"))

    def tearDown(self):
        self._tmp.cleanup()

    def test_evaluate_answerability_on_train(self):
        # train: question 0 answerable, question 1 unanswerable
        signal = {f"{TRAIN_DOC}_0": 0.9, f"{TRAIN_DOC}_1": 0.1}
        result = evaluate_answerability(self.corpus, lambda q: signal[q.query_id], 0.5, "train")
        self.assertEqual((result["precision"], result["recall"], result["F1"]), (1.0, 1.0, 1.0))
        self.assertEqual(result["unanswerable"], 1)
        self.assertEqual(result["accuracy"], 1.0)

    def test_pipeline_lexical_without_tuned_files(self):
        self.corpus.save(self.root / "data" / "processed")
        system = AgreeWise(self.root)
        answer = system.ask(TEST_DOC, "can i delete my data?", method="bm25", top=2)
        self.assertFalse(system.tuned)
        self.assertIsNone(answer.threshold)
        self.assertFalse(answer.not_found)
        self.assertEqual([h.passage.start for h in answer.hits], [1, 2])
        self.assertTrue(math.isclose(answer.signal, answer.hits[0].score))
        with self.assertRaises(ValueError):
            system.retriever("tfidf")

    def test_pipeline_lexical_leaves_out_zero_score_passages(self):
        self.corpus.save(self.root / "data" / "processed")
        system = AgreeWise(self.root)
        # only sentences 1 and 2 of the test policy contain "delete"
        self.assertEqual([h.passage.start for h in system.ask(TEST_DOC, "delete", "bm25", top=5).hits], [1, 2])
        for method in ("bm25", "prf"):
            answer = system.ask(TEST_DOC, "can I get a refund?", method, top=5)  # no shared term
            self.assertEqual(answer.hits, [])
            self.assertEqual(answer.signal, 0.0)


if __name__ == "__main__":
    unittest.main()
