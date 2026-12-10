"""Inverted index over the passages of one policy at one granularity."""

from collections import Counter
from dataclasses import dataclass, field

from ..text import tokenize  # the team's shared tokenizer (agreewise.text)


@dataclass
class InvertedIndex:
    # term -> [(passage_id, term frequency)], in passage order
    postings: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    doc_lengths: list[int] = field(default_factory=list)  # in terms, by passage_id

    @property
    def n_docs(self):
        return len(self.doc_lengths)

    @property
    def avg_doc_length(self):
        return sum(self.doc_lengths) / self.n_docs if self.doc_lengths else 0.0

    def doc_freq(self, term):
        return len(self.postings.get(term, ()))


def build_index(passages, tokenizer=tokenize):
    """Index passages; passage_ids must be 0..n-1 in order."""
    index = InvertedIndex()
    for expected_id, passage in enumerate(passages):
        if passage.passage_id != expected_id:
            raise ValueError("passage_ids must be consecutive, starting at 0")
        terms = tokenizer(passage.text)
        index.doc_lengths.append(len(terms))
        for term, tf in Counter(terms).items():
            index.postings.setdefault(term, []).append((passage.passage_id, tf))
    return index
