"""Inverted index over the passages of one policy.

Retrieval in AgreeWise is scoped to a single app's policy (as in PrivacyQA), so we
build one small index per (policy, granularity). For every term the index stores the
passages that contain it and the term frequency in each, plus every passage's length:
everything BM25 needs (tf, df, document length, average document length). It also keeps
each passage's term counts (a forward index), which pseudo-relevance feedback uses to
read the terms of the top-ranked passages.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import KeysView, Mapping, NamedTuple, Sequence

from .core.index import build_index

_EMPTY: Mapping[int, int] = MappingProxyType({})


class InvertedIndex:
    """Postings, document lengths and a forward index for the passages of one policy.

    The postings and lengths are built by core.index.build_index; `core` is that index, which
    core.bm25 scores. This class adds read-only views and the forward index used by PRF.
    Document ids are positions in the list of passages the index was built from.
    """

    def __init__(self, documents: Sequence[Sequence[str]]):
        """Build the index from tokenized documents; document ids are list positions."""
        docs = [_Tokens(i, list(tokens)) for i, tokens in enumerate(documents)]
        self.core = build_index(docs, tokenizer=list)  # documents are already tokenized
        self._postings: dict[str, dict[int, int]] = {t: dict(p) for t, p in self.core.postings.items()}
        self._doc_terms: list[dict[str, int]] = [{} for _ in docs]  # forward index, for PRF
        for term, postings in self.core.postings.items():
            for doc, tf in postings:
                self._doc_terms[doc][term] = tf
        self.doc_lengths: list[int] = self.core.doc_lengths
        self.num_docs = self.core.n_docs
        self.avg_doc_length = self.core.avg_doc_length

    def postings(self, term: str) -> Mapping[int, int]:
        """Read-only {document id: term frequency} for every document containing term."""
        postings = self._postings.get(term)
        return MappingProxyType(postings) if postings is not None else _EMPTY

    def term_counts(self, doc: int) -> Mapping[str, int]:
        """Read-only {term: frequency} for one document (the forward index)."""
        return MappingProxyType(self._doc_terms[doc])

    def doc_freq(self, term: str) -> int:
        """Number of documents that contain term."""
        return self.core.doc_freq(term)

    def term_freq(self, term: str, doc: int) -> int:
        """How often term occurs in doc (0 if it does not)."""
        return self._postings.get(term, {}).get(doc, 0)

    @property
    def vocabulary(self) -> KeysView[str]:
        """Every indexed term."""
        return self._postings.keys()

    def __contains__(self, term: object) -> bool:
        return term in self._postings

    def __len__(self) -> int:
        return self.num_docs


class _Tokens(NamedTuple):
    """A pre-tokenized document in the shape core.index.build_index expects."""

    passage_id: int
    text: list[str]
