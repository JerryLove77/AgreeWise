"""Check evaluation, threshold objectives, error analysis and statistical comparisons."""

import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

from agreewise.analysis import (
    category_groups, group_means, length_group, overlap_group, shared_terms, short_policies,
)
from agreewise.answerability import tune_threshold
from agreewise.corpus import Corpus
from agreewise.evaluation import evaluate_answerability, evaluate_ranking, per_question_ranking
from agreewise.lexical import LexicalRetriever

from .fixtures import TEST_DOC, TRAIN_DOC, write_raw_dir


class ThresholdObjectiveTest(unittest.TestCase):
    # signals 0.1..0.4 with labels F, T, F, T (two unanswerable):
    #   predict none:   F1 0,    macro-F1 0.333, accuracy 0.5
    #   below 0.25:     F1 0.5,  macro-F1 0.5,   accuracy 0.5
    #   predict all:    F1 0.667, macro-F1 0.333, accuracy 0.5
    SIGNALS = [0.1, 0.2, 0.3, 0.4]
    LABELS = [False, True, False, True]

    def test_objectives_choose_different_thresholds(self):
        self.assertGreater(tune_threshold(self.SIGNALS, self.LABELS, "f1"), 0.4)  # everything "not found"
        self.assertAlmostEqual(tune_threshold(self.SIGNALS, self.LABELS, "macro_f1"), 0.25)
        self.assertLess(tune_threshold(self.SIGNALS, self.LABELS, "accuracy"), 0.1)  # ties keep the lowest

    def test_default_is_f1(self):
        self.assertEqual(tune_threshold(self.SIGNALS, self.LABELS), tune_threshold(self.SIGNALS, self.LABELS, "f1"))

    def test_unknown_objective(self):
        with self.assertRaises(ValueError):
            tune_threshold(self.SIGNALS, self.LABELS, "recall")


class FixtureCorpusTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.corpus = Corpus.from_raw(write_raw_dir(Path(self._tmp.name) / "raw"))
        self.test_q = self.corpus.questions_in("test")[0]

    def tearDown(self):
        self._tmp.cleanup()

    def test_per_question_matches_mean(self):
        retriever = LexicalRetriever(self.corpus)
        per_q = per_question_ranking(self.corpus, retriever, "train", "majority")
        self.assertEqual(list(per_q), [f"{TRAIN_DOC}_0"])  # the unanswerable question is skipped
        mean = evaluate_ranking(self.corpus, retriever, "train", "majority")
        self.assertAlmostEqual(mean["nDCG@10"], per_q[f"{TRAIN_DOC}_0"]["nDCG@10"])

    def test_macro_f1(self):
        # train: question 0 answerable, question 1 unanswerable; predict "not found" for both
        result = evaluate_answerability(self.corpus, lambda q: 0.0, 1.0, "train")
        self.assertAlmostEqual(result["F1"], 2 / 3)  # P 0.5, R 1
        self.assertEqual(result["macro_F1"], (2 / 3 + 0.0) / 2)  # no "found" answers at all

    def test_shared_terms(self):
        # "can i delete my data?" -> {delet, data}; majority gold: "We delete inactive accounts ..."
        self.assertEqual(shared_terms(self.corpus, self.test_q, "sentence", "majority"), 1)
        # any: also "You may request deletion of your data."
        self.assertEqual(shared_terms(self.corpus, self.test_q, "sentence", "any"), 2)

    def test_groups(self):
        self.assertEqual([overlap_group(n) for n in (0, 1, 2, 5)],
                         ["0 shared terms", "1 shared term", "2+ shared terms", "2+ shared terms"])
        self.assertEqual([length_group(n) for n in (0, 2, 3, 4, 5)],
                         ["0-2 terms", "0-2 terms", "3-4 terms", "3-4 terms", "5+ terms"])
        self.assertEqual(category_groups(self.test_q), ["(none)"])
        train_q0 = self.corpus.questions_in("train")[0]
        self.assertEqual(category_groups(train_q0), ["first", "third"])

    def test_short_policies(self):
        # train policy: 4 sentences -> 2 paragraphs (3 + 1); test policy: 3 sentences -> 1 paragraph
        self.assertEqual(short_policies(self.corpus, "train", "paragraph", 2), [TRAIN_DOC])
        self.assertEqual(short_policies(self.corpus, "train", "paragraph", 1), [])
        self.assertEqual(short_policies(self.corpus, "test", "sentence", 3), [TEST_DOC])
        self.assertEqual(short_policies(self.corpus, "test", "sentence", 2), [])
        self.assertEqual(short_policies(self.corpus, "test"), [TEST_DOC])  # default: paragraphs, at most 10

    def test_group_means(self):
        per_q = {"a": {"m": 1.0}, "b": {"m": 0.0}, "c": {"m": 0.5}}
        groups = {"a": ["x"], "b": ["x", "y"], "c": ["y"]}
        self.assertEqual(group_means(per_q, groups, "m"), {"x": (2, 0.5), "y": (2, 0.25)})


@unittest.skipIf(np is None, "numpy is not installed")
class StatsTest(unittest.TestCase):
    def setUp(self):
        from agreewise import stats

        self.stats = stats

    def test_identical_systems(self):
        a = [0.1, 0.5, 0.9, 0.3]
        self.assertEqual(self.stats.paired_randomization_test(a, a), 1.0)

    def test_clear_difference_is_significant(self):
        rng = np.random.default_rng(1)
        a = rng.uniform(0, 0.5, size=200)
        b = a + 0.1 + rng.normal(0, 0.02, size=200)
        p = self.stats.paired_randomization_test(a, b)
        self.assertLess(p, 0.001)
        self.assertEqual(p, self.stats.paired_randomization_test(b, a))  # two-sided and symmetric

    def test_noise_is_not_significant(self):
        rng = np.random.default_rng(2)
        a = rng.uniform(0, 1, size=100)
        b = a + rng.normal(0, 0.05, size=100) * rng.choice([-1, 1], size=100)
        self.assertGreater(self.stats.paired_randomization_test(a, b), 0.05)

    def test_reproducible(self):
        a, b = [0.1, 0.2, 0.3], [0.2, 0.1, 0.5]
        self.assertEqual(self.stats.paired_randomization_test(a, b), self.stats.paired_randomization_test(a, b))

    def test_bootstrap_ci(self):
        values = list(np.random.default_rng(3).uniform(0, 1, size=300))
        lo, hi = self.stats.bootstrap_ci(values)
        self.assertLess(lo, float(np.mean(values)))
        self.assertGreater(hi, float(np.mean(values)))
        self.assertLess(hi - lo, 0.15)
        self.assertEqual(self.stats.bootstrap_ci([0.4, 0.4]), (0.4, 0.4))

    def test_holm(self):
        adjusted = self.stats.holm([0.01, 0.04, 0.03])
        for got, expected in zip(adjusted, [0.03, 0.06, 0.06]):
            self.assertAlmostEqual(got, expected)
        self.assertEqual(self.stats.holm([0.5, 0.9]), [1.0, 1.0])

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            self.stats.paired_randomization_test([], [])
        with self.assertRaises(ValueError):
            self.stats.bootstrap_ci([])


if __name__ == "__main__":
    unittest.main()
