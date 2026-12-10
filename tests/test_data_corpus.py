"""Check loading PrivacyQA through the data facade and saving and loading the corpus."""

import tempfile
import unittest
from pathlib import Path

from agreewise.corpus import Corpus
from agreewise.data import load_privacyqa, load_split

from .fixtures import TEST_DOC, TEST_SENTENCES, TRAIN_DOC, TRAIN_SENTENCES, write_raw_dir


class LoadPrivacyQATest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.raw = write_raw_dir(Path(self._tmp.name) / "raw")
        self.policies, self.questions = load_privacyqa(self.raw)
        self.by_id = {q.query_id: q for q in self.questions}

    def tearDown(self):
        self._tmp.cleanup()

    def test_policies_in_document_order(self):
        train = self.policies[TRAIN_DOC]
        self.assertEqual(train.sentences, TRAIN_SENTENCES)  # rows were out of order, quotes unescaped
        self.assertEqual(train.app_id, "com.demo.app")
        self.assertEqual(train.name, "Demo App")
        self.assertEqual(train.split, "train")
        self.assertEqual(self.policies[TEST_DOC].sentences, TEST_SENTENCES)

    def test_train_labels(self):
        q0 = self.by_id[f"{TRAIN_DOC}_0"]
        self.assertEqual(q0.text, "do you share my location with advertisers?")  # stripped
        self.assertEqual(q0.relevant_sentences("any"), [0, 1])
        self.assertEqual(q0.relevant_sentences("majority"), [0, 1])
        self.assertFalse(self.by_id[f"{TRAIN_DOC}_1"].is_answerable())

    def test_test_relevance_rules(self):
        q = self.by_id[f"{TEST_DOC}_0"]
        self.assertEqual(q.relevant_sentences("any"), [1, 2])
        self.assertEqual(q.relevant_sentences("majority"), [2])
        with self.assertRaises(ValueError):
            q.relevant_sentences("all")

    def test_opp_categories(self):
        self.assertEqual(self.by_id[f"{TRAIN_DOC}_0"].categories, ["first", "third"])
        self.assertEqual(self.by_id[f"{TRAIN_DOC}_1"].categories, ["other"])
        self.assertEqual(self.by_id[f"{TEST_DOC}_0"].categories, [])  # no test OPP file in fixture

    def _rewrite_train(self, transform):
        path = self.raw / "policy_train_data.csv"
        # Bytes, not read_text(): text mode would turn the CRLF line endings into "\n".
        lines = path.read_bytes().decode("utf-8").split("\r\n")
        path.write_bytes("\r\n".join(transform(lines)).encode("utf-8"))
        return path

    def test_rejects_wrong_field_count(self):
        path = self._rewrite_train(lambda lines: lines[:1] + [lines[1] + "\textra"] + lines[2:])
        with self.assertRaisesRegex(ValueError, "wrong number of fields"):
            load_split(path, "train")

    def test_rejects_question_missing_sentences(self):
        path = self._rewrite_train(lambda lines: lines[:2] + lines[3:])  # drop one row of question 0
        with self.assertRaisesRegex(ValueError, "sentence indices are not 0..n-1"):
            load_split(path, "train")

    def test_rejects_wrong_split(self):
        with self.assertRaisesRegex(ValueError, "missing columns"):  # train file read as test
            load_split(self.raw / "policy_train_data.csv", "test")


class CorpusTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.raw = write_raw_dir(tmp / "raw")
        self.processed = tmp / "processed"
        self.corpus = Corpus.from_raw(self.raw, paragraph_size=2)

    def tearDown(self):
        self._tmp.cleanup()

    def test_save_and_load_round_trip(self):
        self.corpus.save(self.processed)
        loaded = Corpus.load(self.processed, paragraph_size=2)
        self.assertEqual(loaded.policies, self.corpus.policies)
        self.assertEqual(loaded.questions, self.corpus.questions)

    def test_load_without_build_fails_clearly(self):
        with self.assertRaises(FileNotFoundError):
            Corpus.load(self.processed)

    def test_splits(self):
        self.assertEqual([p.doc_id for p in self.corpus.policies_in("train")], [TRAIN_DOC])
        self.assertEqual(len(self.corpus.questions_in("train")), 2)
        self.assertEqual(len(self.corpus.questions_in("test")), 1)
        with self.assertRaises(ValueError):
            self.corpus.questions_in("dev")

    def test_passages_index_and_labels_line_up(self):
        q = self.corpus.questions_in("test")[0]
        paragraphs = self.corpus.passages(TEST_DOC, "paragraph")
        self.assertEqual([(p.start, p.end) for p in paragraphs], [(0, 2), (2, 3)])
        self.assertEqual(self.corpus.relevant_passages(q, "paragraph", "any"), [0, 1])
        self.assertEqual(self.corpus.relevant_passages(q, "paragraph", "majority"), [1])
        self.assertEqual(self.corpus.relevant_passages(q, "sentence", "majority"), [2])

        index = self.corpus.index(TEST_DOC, "sentence")
        self.assertEqual(index.num_docs, len(TEST_SENTENCES))
        self.assertEqual(dict(index.postings("delet")), {1: 1, 2: 1})  # "deletion", "delete"
        self.assertIs(self.corpus.index(TEST_DOC, "sentence"), index)  # cached


if __name__ == "__main__":
    unittest.main()
