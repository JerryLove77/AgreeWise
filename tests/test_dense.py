"""Dense retrieval tests. They use a deterministic fake encoder instead of a real model, so
nothing is downloaded; they are skipped when numpy is not installed."""

import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # Phases 1-2 run without numpy
    np = None

from agreewise.corpus import Corpus

from .fixtures import TEST_DOC, write_raw_dir

QUESTION = "can i delete my data?"


class FakeEncoder:
    """Keyword-presence vectors, normalised to unit length."""

    model_key = "multi-qa-MiniLM"
    KEYWORDS = ("delet", "data", "account", "share", "locat", "polic")

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        rows = [[1.0 if k in t.lower() else 0.0 for k in self.KEYWORDS] + [0.1] for t in texts]
        matrix = np.asarray(rows, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


class FailingEncoder(FakeEncoder):
    def encode(self, texts):
        raise AssertionError("the store should have answered without encoding")


@unittest.skipIf(np is None, "numpy is not installed")
class DenseTest(unittest.TestCase):
    def setUp(self):
        from agreewise import dense

        self.dense = dense
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.corpus = Corpus.from_raw(write_raw_dir(self.root / "raw"))

    def tearDown(self):
        self._tmp.cleanup()

    def test_ranks_by_cosine_similarity(self):
        retriever = self.dense.DenseRetriever(self.corpus, "sentence", encoder=FakeEncoder())
        scores = retriever.score(TEST_DOC, QUESTION)
        # sentence 1 has exactly the question's keywords; 2 shares "delet"; 0 shares nothing
        self.assertEqual(retriever.rank(TEST_DOC, QUESTION), [1, 2, 0])
        self.assertAlmostEqual(scores[1], 1.0, places=5)
        self.assertTrue(all(-1.0 <= s <= 1.0 + 1e-6 for s in scores))

    def test_store_round_trip_needs_no_encoder(self):
        store = self.dense.EmbeddingStore.build(self.corpus, FakeEncoder())
        store.save(self.root / "emb", self.corpus)
        loaded = self.dense.EmbeddingStore.load(self.root / "emb", self.corpus)
        self.assertEqual(loaded.model, "multi-qa-MiniLM")
        for g in ("sentence", "paragraph"):
            np.testing.assert_allclose(loaded.passage_vectors(TEST_DOC, g), store.passage_vectors(TEST_DOC, g))
        retriever = self.dense.DenseRetriever(self.corpus, "sentence", loaded, encoder=FailingEncoder())
        self.assertEqual(retriever.rank(TEST_DOC, QUESTION), [1, 2, 0])

    def test_new_questions_are_encoded_once(self):
        store = self.dense.EmbeddingStore.build(self.corpus, FakeEncoder())
        encoder = FakeEncoder()
        retriever = self.dense.DenseRetriever(self.corpus, "sentence", store, encoder=encoder)
        retriever.score(TEST_DOC, "is my location shared?")
        retriever.score(TEST_DOC, "is my location shared?")
        self.assertEqual(encoder.calls, 1)

    def test_stale_store_is_rejected(self):
        self.dense.EmbeddingStore.build(self.corpus, FakeEncoder()).save(self.root / "emb", self.corpus)
        other = Corpus(self.corpus.policies, self.corpus.questions, paragraph_size=2)
        with self.assertRaisesRegex(ValueError, "paragraph passages changed"):
            self.dense.EmbeddingStore.load(self.root / "emb", other)

    def test_pipeline_dense_and_hybrid(self):
        from agreewise.lexical import BM25Params, PRFParams, save_lexical_params
        from agreewise.pipeline import AgreeWise, save_phase3_params

        self.corpus.save(self.root / "data" / "processed")
        self.dense.EmbeddingStore.build(self.corpus, FakeEncoder()).save(
            self.root / "data" / "embeddings" / "multi-qa-MiniLM", self.corpus)
        save_lexical_params(self.root / "results" / "lexical_params.json",
                            {g: (BM25Params(), PRFParams()) for g in ("sentence", "paragraph")})
        phase3 = {"dense_model": "multi-qa-MiniLM", "hybrid": {"lexical": "bm25", "k": 60},
                  "thresholds": {"bm25": 0.5, "prf": 0.5, "dense": 0.5, "hybrid": 0.5}}
        save_phase3_params(self.root / "results" / "phase3_params.json", {"sentence": phase3, "paragraph": phase3})

        system = AgreeWise(self.root)
        self.assertTrue(system.tuned)
        dense_answer = system.ask(TEST_DOC, QUESTION, "dense", top=3)
        self.assertEqual([h.passage.start for h in dense_answer.hits], [1, 2, 0])
        self.assertFalse(dense_answer.not_found)  # top cosine 1.0 >= 0.5

        hybrid_answer = system.ask(TEST_DOC, QUESTION, "hybrid", top=3)
        self.assertEqual(hybrid_answer.hits[0].passage.start, 1)
        self.assertAlmostEqual(hybrid_answer.signal, dense_answer.signal)  # decided by the dense part
        self.assertFalse(dense_answer.borderline)  # 1.0 is far from 0.5

        # Close calls: a cosine signal near the threshold is flagged, a BM25 signal never is.
        bm25_signal = system.ask(TEST_DOC, QUESTION, "bm25").signal
        system.phase3["thresholds"].update({"dense": 1.02, "hybrid": 1.02, "bm25": bm25_signal})
        near = system.ask(TEST_DOC, QUESTION, "dense")
        self.assertTrue(near.not_found and near.borderline)
        self.assertTrue(system.ask(TEST_DOC, QUESTION, "hybrid").borderline)
        self.assertFalse(system.ask(TEST_DOC, QUESTION, "bm25").borderline)

    def test_pipeline_without_stored_embeddings_uses_tuned_model(self):
        from agreewise.pipeline import AgreeWise, save_phase3_params

        self.corpus.save(self.root / "data" / "processed")  # no data/embeddings/ at all
        phase3 = {"dense_model": "all-MiniLM", "hybrid": {"lexical": "bm25", "k": 60}, "thresholds": {}}
        save_phase3_params(self.root / "results" / "phase3_params.json", {"sentence": phase3, "paragraph": phase3})
        system = AgreeWise(self.root)
        self.assertIsNone(system.retriever("dense").store)
        self.assertEqual(system.retriever("dense").encoder.model_key, "all-MiniLM")  # not dense.DEFAULT_MODEL

    def test_mismatched_model_gives_clear_error(self):
        class OtherEncoder(FakeEncoder):
            def encode(self, texts):
                return np.ones((len(texts), 3), dtype=np.float32) / np.sqrt(3)

        store = self.dense.EmbeddingStore.build(self.corpus, FakeEncoder())
        retriever = self.dense.DenseRetriever(self.corpus, "sentence", store, encoder=OtherEncoder())
        with self.assertRaisesRegex(ValueError, "different model"):
            retriever.score(TEST_DOC, "a question that is not in the store")


if __name__ == "__main__":
    unittest.main()
