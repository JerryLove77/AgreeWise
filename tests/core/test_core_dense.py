"""Tests for dense retrieval, RRF fusion and the hybrid retriever."""

import numpy as np
import pytest

from agreewise.core.bm25 import BM25
from agreewise.core.encoder import Encoder
from agreewise.core.index import build_index
from agreewise.core.loader import Policy
from agreewise.core.passages import build_passages
from agreewise.core.retriever import DenseRetriever, HybridRetriever, rrf_fuse

VOCAB = ("location", "advertisers", "share", "delete", "account", "cookies", "children")


class FakeModel:
    """Bag-of-words vectors over VOCAB; counts how many texts it encodes."""

    def __init__(self):
        self.encoded = 0

    def encode(self, texts, **kwargs):
        self.encoded += len(texts)
        return np.array(
            [[text.lower().split().count(w) + 0.01 for w in VOCAB] for text in texts]
        )


def make_encoder(tmp_path=None):
    return Encoder("fake", model=FakeModel(), cache_dir=tmp_path)


def passages_of(sentences):
    return build_passages(Policy("p", "P", "train", tuple(sentences)), "sentence")


SENTENCES = [
    "we share location with advertisers",
    "you can delete your account",
    "we use cookies",
    "location location",
]


def test_embeddings_are_normalized_and_scores_are_cosines():
    encoder = make_encoder()
    retriever = DenseRetriever(passages_of(SENTENCES), encoder)
    assert np.allclose(np.linalg.norm(retriever.embeddings, axis=1), 1.0)
    scores = retriever.scores("delete account")
    assert scores.shape == (4,)
    assert np.all(scores <= 1.0 + 1e-6)
    assert int(np.argmax(scores)) == 1


def test_search_ranks_every_passage_and_top_k():
    retriever = DenseRetriever(passages_of(SENTENCES), make_encoder())
    ranked = retriever.search("location advertisers")
    assert [pid for pid, _ in ranked][0] == 0
    assert sorted(pid for pid, _ in ranked) == [0, 1, 2, 3]
    assert [s for _, s in ranked] == sorted((s for _, s in ranked), reverse=True)
    assert len(retriever.search("cookies", top_k=2)) == 2
    assert retriever.top_score("cookies") == pytest.approx(retriever.search("cookies")[0][1])


def test_ties_break_by_document_order():
    retriever = DenseRetriever(passages_of(["cookies", "account", "cookies"]), make_encoder())
    assert [pid for pid, _ in retriever.search("cookies")][:2] == [0, 2]


def test_passage_embeddings_are_cached_on_disk(tmp_path):
    first = make_encoder(tmp_path)
    first.encode_passages(SENTENCES)
    assert first._model.encoded == 4
    assert len(list(tmp_path.glob("*.npy"))) == 1

    second = make_encoder(tmp_path)  # new process, same cache directory
    matrix = second.encode_passages(SENTENCES)
    assert second._model.encoded == 0
    assert np.allclose(matrix, first.encode_passages(SENTENCES))
    # Different texts get a different cache entry.
    second.encode_passages(SENTENCES[:2])
    assert second._model.encoded == 2


def test_query_embeddings_are_cached_in_memory():
    encoder = make_encoder()
    encoder.encode_queries(["cookies", "account", "cookies"])
    assert encoder._model.encoded == 2
    encoder.encode_query("cookies")
    assert encoder._model.encoded == 2


def test_rrf_fuse():
    fused = dict(rrf_fuse([[1, 2, 3], [3, 1]], k=10))
    assert fused[1] == pytest.approx(1 / 11 + 1 / 12)
    assert fused[2] == pytest.approx(1 / 12)
    assert fused[3] == pytest.approx(1 / 13 + 1 / 11)
    assert [pid for pid, _ in rrf_fuse([[1, 2, 3], [3, 1]], k=10)] == [1, 3, 2]
    # ties break by passage id
    assert [pid for pid, _ in rrf_fuse([[5], [4]], k=0)] == [4, 5]
    with pytest.raises(ValueError):
        rrf_fuse([[1]], k=-1)


def test_hybrid_covers_all_passages_and_fuses_both():
    passages = passages_of(SENTENCES)
    bm25 = BM25(build_index(passages))
    dense = DenseRetriever(passages, make_encoder())
    hybrid = HybridRetriever(bm25, dense, k=60)
    ranked = hybrid.search("location advertisers")
    assert sorted(pid for pid, _ in ranked) == [0, 1, 2, 3]
    assert ranked[0][0] == 0  # first in both rankings
    assert len(hybrid.search("location", top_k=2)) == 2


def test_dense_rejects_bad_passage_ids():
    passages = passages_of(SENTENCES)[1:]
    with pytest.raises(ValueError):
        DenseRetriever(passages, make_encoder())
