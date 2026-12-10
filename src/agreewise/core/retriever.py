"""Dense retrieval over one policy's passages, and the BM25 + dense RRF hybrid."""

import numpy as np

from . import config


class DenseRetriever:
    def __init__(self, passages, encoder):
        for expected_id, passage in enumerate(passages):
            if passage.passage_id != expected_id:
                raise ValueError("passage_ids must be consecutive, starting at 0")
        self.encoder = encoder
        self.embeddings = encoder.encode_passages([p.text for p in passages])

    def scores(self, query):
        """Cosine similarity of the query to every passage, by passage_id."""
        if len(self.embeddings) == 0:
            return np.zeros(0, dtype=np.float32)
        return self.embeddings @ self.encoder.encode_query(query)

    def search(self, query, top_k=None):
        """Rank all passages: [(passage_id, cosine)], best first.

        Unlike BM25, every passage gets a score. Ties break by document order.
        """
        scores = self.scores(query)
        # Stable sort on -score keeps document order among ties.
        order = np.argsort(-scores, kind="stable")
        ranked = [(int(pid), float(scores[pid])) for pid in order]
        return ranked if top_k is None else ranked[:top_k]

    def top_score(self, query):
        """Highest similarity in the policy; low values suggest "not found"."""
        scores = self.scores(query)
        return float(scores.max()) if len(scores) else float("-inf")


def rrf_fuse(rankings, k=config.RRF_K):
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank).

    Each ranking is a list of passage ids, best first; a passage missing from
    a ranking gets nothing from it. Returns [(passage_id, score)], best first,
    ties broken by passage id.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    scores = {}
    for ranking in rankings:
        for rank, pid in enumerate(ranking, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    """Fuse a lexical and a dense retriever with RRF.

    BM25 only ranks passages that share a term with the query; the dense
    ranking covers every passage, so the fused ranking does too.
    """

    def __init__(self, lexical, dense, k=config.RRF_K):
        self.lexical = lexical
        self.dense = dense
        self.k = k

    def search(self, query, top_k=None):
        fused = rrf_fuse(
            [
                [pid for pid, _ in self.lexical.search(query)],
                [pid for pid, _ in self.dense.search(query)],
            ],
            k=self.k,
        )
        return fused if top_k is None else fused[:top_k]
