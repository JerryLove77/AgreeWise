"""Check passage construction and the inverted index statistics and postings."""

import unittest

from agreewise.data import Policy
from agreewise.index import InvertedIndex
from agreewise.segment import make_passages, relevant_passage_indices

POLICY = Policy("Demo _1", "com.demo", "train", [f"Sentence {i}." for i in range(7)])


class SegmentTest(unittest.TestCase):
    def test_sentence_passages(self):
        passages = make_passages(POLICY, "sentence")
        self.assertEqual(len(passages), 7)
        self.assertEqual(passages[3].passage_id, "Demo _1#s3")
        self.assertEqual(passages[3].text, "Sentence 3.")
        self.assertEqual(list(passages[3].sentence_indices), [3])

    def test_paragraph_windows(self):
        passages = make_passages(POLICY, "paragraph", paragraph_size=3)
        self.assertEqual([(p.start, p.end) for p in passages], [(0, 3), (3, 6), (6, 7)])
        self.assertEqual(passages[1].passage_id, "Demo _1#p3")
        self.assertEqual(passages[0].text, "Sentence 0. Sentence 1. Sentence 2.")

    def test_relevant_passages(self):
        paragraphs = make_passages(POLICY, "paragraph", paragraph_size=3)
        self.assertEqual(relevant_passage_indices(paragraphs, [1, 2, 6]), [0, 2])
        self.assertEqual(relevant_passage_indices(paragraphs, []), [])
        sentences = make_passages(POLICY, "sentence")
        self.assertEqual(relevant_passage_indices(sentences, [5, 1]), [1, 5])

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            make_passages(POLICY, "page")
        with self.assertRaises(ValueError):
            make_passages(POLICY, "paragraph", paragraph_size=0)


class InvertedIndexTest(unittest.TestCase):
    def setUp(self):
        self.index = InvertedIndex([["share", "data", "share"], ["data", "locat"], []])

    def test_statistics(self):
        self.assertEqual(self.index.num_docs, 3)
        self.assertEqual(len(self.index), 3)
        self.assertEqual(self.index.doc_lengths, [3, 2, 0])
        self.assertAlmostEqual(self.index.avg_doc_length, 5 / 3)
        self.assertEqual(set(self.index.vocabulary), {"share", "data", "locat"})

    def test_postings(self):
        self.assertEqual(dict(self.index.postings("share")), {0: 2})
        self.assertEqual(dict(self.index.postings("data")), {0: 1, 1: 1})
        self.assertEqual(self.index.doc_freq("data"), 2)
        self.assertEqual(self.index.term_freq("share", 0), 2)
        self.assertEqual(self.index.term_freq("share", 1), 0)
        self.assertIn("locat", self.index)

    def test_term_counts(self):
        self.assertEqual(dict(self.index.term_counts(0)), {"share": 2, "data": 1})
        self.assertEqual(dict(self.index.term_counts(2)), {})
        with self.assertRaises(TypeError):
            self.index.term_counts(0)["data"] = 5  # type: ignore[index]

    def test_unknown_term(self):
        self.assertEqual(dict(self.index.postings("cooki")), {})
        self.assertEqual(self.index.doc_freq("cooki"), 0)
        self.assertNotIn("cooki", self.index)

    def test_postings_are_read_only(self):
        with self.assertRaises(TypeError):
            self.index.postings("share")[5] = 1  # type: ignore[index]

    def test_empty_index(self):
        empty = InvertedIndex([])
        self.assertEqual(empty.num_docs, 0)
        self.assertEqual(empty.avg_doc_length, 0.0)


if __name__ == "__main__":
    unittest.main()
