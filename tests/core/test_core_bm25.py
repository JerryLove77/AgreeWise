"""Check the core BM25 scorer against hand-computed scores, idf, length normalization and ties."""

import math

import pytest

from agreewise.core.bm25 import BM25
from agreewise.core.index import build_index
from agreewise.core.loader import Policy
from agreewise.core.passages import build_passages


def make_bm25(sentences, **kwargs):
    passages = build_passages(Policy("p", "P", "train", tuple(sentences)), "sentence")
    return BM25(build_index(passages), **kwargs)


def test_score_matches_formula_by_hand():
    # Stopword-free, stem-stable words so lengths are easy to count.
    bm25 = make_bm25(["cat cat dog", "dog bird fish zebra", "bird"], k1=1.5, b=0.5)
    # "cat": df=1, N=3; passage 0 has tf=2, length 3; avgdl = 8/3
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    norm = 1 - 0.5 + 0.5 * 3 / (8 / 3)
    expected = idf * 2 * (1.5 + 1) / (2 + 1.5 * norm)
    assert bm25.search("cat") == [(0, pytest.approx(expected))]


def test_ranking_prefers_rarer_and_more_frequent_terms():
    bm25 = make_bm25(["cat dog", "dog dog dog", "dog bird", "fish"])
    assert [pid for pid, _ in bm25.search("cat dog")][0] == 0
    assert [pid for pid, _ in bm25.search("dog")][0] == 1


def test_idf_is_never_negative():
    bm25 = make_bm25(["dog", "dog", "dog cat"])
    assert bm25.idf("dog") > 0
    assert all(score > 0 for _, score in bm25.search("dog"))


def test_b_zero_disables_length_normalization():
    sentences = ["dog", "dog cat bird fish zebra"]
    normalized = dict(make_bm25(sentences, b=0.75).search("dog"))
    flat = dict(make_bm25(sentences, b=0).search("dog"))
    assert normalized[0] > normalized[1]
    assert flat[0] == pytest.approx(flat[1])


def test_ties_break_by_document_order_and_top_k():
    bm25 = make_bm25(["dog", "cat", "dog", "dog"])
    assert [pid for pid, _ in bm25.search("dog")] == [0, 2, 3]
    assert [pid for pid, _ in bm25.search("dog", top_k=2)] == [0, 2]


def test_no_match_and_repeated_query_terms():
    bm25 = make_bm25(["dog cat", "bird"])
    assert bm25.search("zebra") == []
    assert bm25.search("the of") == []
    once, twice = bm25.search("dog")[0][1], bm25.search("dog dog")[0][1]
    assert twice == pytest.approx(2 * once)


def test_rejects_bad_parameters():
    with pytest.raises(ValueError):
        make_bm25(["dog"], b=1.5)
    with pytest.raises(ValueError):
        make_bm25(["dog"], k1=-1)
