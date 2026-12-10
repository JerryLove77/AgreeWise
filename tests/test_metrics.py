"""Check ranking metrics against small, hand-calculated examples."""

import math
import unittest

from agreewise.metrics import ndcg_at_k, recall_at_k, reciprocal_rank


class MetricsTest(unittest.TestCase):
    def test_reciprocal_rank(self):
        self.assertEqual(reciprocal_rank([4, 2, 7, 1], [7, 1]), 1 / 3)
        self.assertEqual(reciprocal_rank([7, 2], {7}), 1.0)
        self.assertEqual(reciprocal_rank([2, 3], [9]), 0.0)

    def test_ndcg(self):
        # relevant at ranks 2 and 3; ideal puts both at ranks 1 and 2
        expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k([4, 2, 7, 1], [2, 7], k=10), expected)
        self.assertAlmostEqual(ndcg_at_k([2, 7, 4], [2, 7], k=10), 1.0)
        # only the top k count, and the ideal is capped at k relevant passages
        self.assertEqual(ndcg_at_k([4, 2, 7], [2, 7], k=1), 0.0)
        self.assertAlmostEqual(ndcg_at_k([1, 2, 3], [1, 2, 3, 4, 5], k=2), 1.0)

    def test_recall(self):
        self.assertEqual(recall_at_k([4, 2, 7, 1, 9, 3], [2, 3], k=5), 0.5)
        self.assertEqual(recall_at_k([2, 3], [2, 3], k=5), 1.0)

    def test_unanswerable_question_is_an_error(self):
        for metric in (reciprocal_rank, ndcg_at_k, recall_at_k):
            with self.subTest(metric=metric.__name__), self.assertRaises(ValueError):
                metric([1, 2, 3], [])


if __name__ == "__main__":
    unittest.main()
