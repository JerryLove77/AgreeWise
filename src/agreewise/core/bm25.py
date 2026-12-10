"""Okapi BM25 over an InvertedIndex."""

import math
from collections import Counter

from ..text import tokenize  # the team's shared tokenizer (agreewise.text)

DEFAULT_K1 = 1.2
DEFAULT_B = 0.75


class BM25:
    def __init__(self, index, k1=DEFAULT_K1, b=DEFAULT_B, tokenizer=tokenize):
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError(f"need k1 >= 0 and 0 <= b <= 1, got k1={k1}, b={b}")
        self.index = index
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer

    def idf(self, term):
        """Non-negative IDF: ln(1 + (N - df + 0.5) / (df + 0.5)).

        The +1 matters here: a policy has few passages, so common terms would
        otherwise get a negative weight and push matching passages down.
        """
        df = self.index.doc_freq(term)
        return math.log(1 + (self.index.n_docs - df + 0.5) / (df + 0.5))

    def score_terms(self, term_weights):
        """Score passages for weighted query terms; returns {passage_id: score}.

        Taking weights (not just a term list) lets query expansion reuse this.
        """
        index, k1, b = self.index, self.k1, self.b
        avgdl = index.avg_doc_length
        scores = {}
        for term, weight in term_weights.items():
            postings = index.postings.get(term)
            if not postings or weight == 0:
                continue
            idf = self.idf(term)
            for pid, tf in postings:
                norm = 1 - b + b * index.doc_lengths[pid] / avgdl
                scores[pid] = scores.get(pid, 0.0) + weight * idf * tf * (k1 + 1) / (
                    tf + k1 * norm
                )
        return scores

    def search(self, query, top_k=None):
        """Rank passages for a text query: [(passage_id, score)], best first.

        Only passages sharing at least one term with the query are returned.
        Ties are broken by document order so results are deterministic.
        """
        scores = self.score_terms(Counter(self.tokenizer(query)))
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked if top_k is None else ranked[:top_k]
