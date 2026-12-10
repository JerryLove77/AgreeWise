"""Phase 3: hybrid retrieval with Reciprocal Rank Fusion (Cormack, Clarke and Buettcher, 2009).

    RRF(d) = sum over component rankings r of 1 / (k + rank_r(d))

where rank_r(d) is d's 1-based position in ranking r. RRF only uses ranks, so BM25 scores and
cosine similarities never have to be put on the same scale. A larger k flattens the
difference between the top ranks; k is tuned on the training split.
"""

from __future__ import annotations

from typing import Sequence

from .core.retriever import rrf_fuse
from .lexical import rank

DEFAULT_RRF_K = 60


def rrf_scores(rankings: Sequence[Sequence[int]], k: float = DEFAULT_RRF_K) -> list[float]:
    """Fuse full rankings of the same documents into one RRF score per document
    (core.retriever.rrf_fuse)."""
    if not rankings:
        raise ValueError("need at least one ranking")
    n = len(rankings[0])
    if any(len(r) != n for r in rankings):
        raise ValueError("all rankings must cover the same documents")
    scores = [0.0] * n
    for doc, score in rrf_fuse(rankings, k=k):
        scores[doc] = score
    return scores


class HybridRetriever:
    """RRF over several retrievers (here BM25 or BM25+PRF, plus dense) on the same passages.

    `answerability_source` is the component whose top score decides "not found": the RRF score
    itself carries no such information, because the top passage always scores about 2 / (k + 1).
    """

    name = "Hybrid"

    def __init__(self, retrievers: Sequence, k: float = DEFAULT_RRF_K, answerability_source=None):
        if not retrievers:
            raise ValueError("need at least one retriever")
        granularities = {r.granularity for r in retrievers}
        if len(granularities) != 1:
            raise ValueError(f"retrievers use different granularities: {sorted(granularities)}")
        self.retrievers = list(retrievers)
        self.granularity = granularities.pop()
        self.k = k
        self.answerability_source = answerability_source if answerability_source is not None else self.retrievers[-1]

    def score(self, doc_id: str, question: str) -> list[float]:
        return rrf_scores([r.rank(doc_id, question) for r in self.retrievers], self.k)

    def rank(self, doc_id: str, question: str) -> list[int]:
        return rank(self.score(doc_id, question))
