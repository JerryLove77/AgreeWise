"""Phase 2: lexical retrieval with BM25 and BM25 + pseudo-relevance feedback (PRF).

BM25 scores passage d for a weighted query q as

    score(d) = sum over t of q(t) * idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))

with idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5)), the non-negative variant used by
Lucene. N, df and avgdl come from the policy's own index, because retrieval is scoped to a
single policy. A plain question has q(t) = number of times t occurs in it.

PRF is Rocchio-style feedback on top of BM25:
  1. run BM25 and treat the top `fb_docs` passages with a positive score as relevant;
  2. weight every term t in those passages by
         w(t) = idf(t) * mean over feedback passages of tf(t,d) / |d|
     and keep the `fb_terms` terms with the highest weight;
  3. mix them into the original query, each part scaled to a maximum of 1:
         q'(t) = (1 - weight) * q(t) / max q  +  weight * w(t) / max w
  4. run BM25 again with q'.
weight = 0 gives back plain BM25. If no passage matches the question at all, there is no
feedback to use, and the original scores are returned.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

from .core.bm25 import BM25
from .corpus import Corpus
from .index import InvertedIndex


@dataclass(frozen=True)
class BM25Params:
    """BM25 parameters: k1 controls how fast term frequency saturates, b how strongly scores are
    normalized by passage length (0 = not at all). Tuned values: results/lexical_params.json."""

    k1: float = 1.2
    b: float = 0.75

    def __post_init__(self):
        if self.k1 < 0 or not 0 <= self.b <= 1:
            raise ValueError(f"need k1 >= 0 and 0 <= b <= 1, got k1={self.k1}, b={self.b}")


@dataclass(frozen=True)
class PRFParams:
    """Parameters of Rocchio-style pseudo-relevance feedback (see expand_query)."""

    fb_docs: int = 3  # number of top passages used as feedback
    fb_terms: int = 10  # number of feedback terms added to the query
    weight: float = 0.3  # share of the feedback terms in the expanded query (0..1)


def idf(index: InvertedIndex, term: str) -> float:
    """BM25 idf, log(1 + (N - df + 0.5) / (df + 0.5)): always positive, even for very common terms
    (core.bm25.BM25.idf)."""
    return BM25(index.core).idf(term)


def query_weights(tokens: Sequence[str]) -> dict[str, float]:
    """Weight of each query term: how often it occurs in the tokenized question."""
    return {term: float(count) for term, count in Counter(tokens).items()}


def bm25_scores(index: InvertedIndex, query: Mapping[str, float], params: BM25Params = BM25Params()) -> list[float]:
    """One BM25 score per document of the index (0.0 for documents with no query term),
    computed by core.bm25.BM25.score_terms."""
    scores = [0.0] * index.num_docs
    for doc, score in BM25(index.core, k1=params.k1, b=params.b).score_terms(query).items():
        scores[doc] = score
    return scores


def rank(scores: Sequence[float]) -> list[int]:
    """Document ids sorted by score, best first; ties keep document order."""
    return sorted(range(len(scores)), key=lambda d: (-scores[d], d))


def rank_matched(scores: Sequence[float]) -> list[int]:
    """Like rank(), but only documents with a positive score.

    A BM25 score of zero means the passage shares no term with the question. rank() still lists
    such passages, last and in document order; this ranking leaves them out, so it holds only
    what a lexical method actually retrieved.
    """
    return [d for d in rank(scores) if scores[d] > 0]


def expand_query(
    index: InvertedIndex,
    query: Mapping[str, float],
    scores: Sequence[float],
    params: PRFParams = PRFParams(),
) -> dict[str, float]:
    """Add feedback terms from the top-scored documents to the query (see module docstring)."""
    if params.weight <= 0 or not query:
        return dict(query)
    feedback = [d for d in rank(scores)[: params.fb_docs] if scores[d] > 0]
    if not feedback:
        return dict(query)

    term_weight: dict[str, float] = defaultdict(float)
    for doc in feedback:
        length = index.doc_lengths[doc]
        for term, tf in index.term_counts(doc).items():
            term_weight[term] += tf / length
    for term in term_weight:
        term_weight[term] *= idf(index, term) / len(feedback)
    selected = sorted(term_weight, key=lambda t: (-term_weight[t], t))[: params.fb_terms]

    max_q = max(query.values())
    max_w = term_weight[selected[0]]
    expanded = {term: (1 - params.weight) * w / max_q for term, w in query.items()}
    for term in selected:
        expanded[term] = expanded.get(term, 0.0) + params.weight * term_weight[term] / max_w
    return expanded


class LexicalRetriever:
    """BM25 (prf=None) or BM25 + PRF over the passages of one policy at a time."""

    def __init__(
        self,
        corpus: Corpus,
        granularity: str = "sentence",
        bm25: BM25Params = BM25Params(),
        prf: Optional[PRFParams] = None,
    ):
        self.corpus = corpus
        self.granularity = granularity
        self.bm25 = bm25
        self.prf = prf

    @property
    def name(self) -> str:
        return "BM25+PRF" if self.prf is not None else "BM25"

    def score(self, doc_id: str, question: str) -> list[float]:
        """One score per passage of corpus.passages(doc_id, granularity)."""
        index = self.corpus.index(doc_id, self.granularity)
        query = query_weights(self.corpus.tokenizer(question))
        scores = bm25_scores(index, query, self.bm25)
        if self.prf is not None:
            scores = bm25_scores(index, expand_query(index, query, scores, self.prf), self.bm25)
        return scores

    def rank(self, doc_id: str, question: str) -> list[int]:
        return rank(self.score(doc_id, question))

    def rank_matched(self, doc_id: str, question: str) -> list[int]:
        """The ranking without passages that share no term with the question (see rank_matched)."""
        return rank_matched(self.score(doc_id, question))


# -- tuned parameters, written by scripts/tune_lexical.py ------------------------------


def save_lexical_params(path: Path, params: Mapping[str, tuple[BM25Params, PRFParams]]) -> None:
    """Write the tuned BM25 and PRF parameters of each granularity (results/lexical_params.json)."""
    data = {g: {"bm25": asdict(b), "prf": asdict(p)} for g, (b, p) in params.items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_lexical_params(path: Path) -> dict[str, tuple[BM25Params, PRFParams]]:
    """Read the parameters written by save_lexical_params, keyed by granularity."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {g: (BM25Params(**v["bm25"]), PRFParams(**v["prf"])) for g, v in data.items()}
