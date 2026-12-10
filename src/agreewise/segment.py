"""Split a policy into retrieval units (passages) and map sentence labels onto them.

Two granularities, as in the proposal:
- "sentence": each PrivacyQA sentence is one passage.
- "paragraph": PrivacyQA does not keep the original paragraph breaks, so a paragraph
  is approximated by a window of consecutive sentences (default 3, non-overlapping;
  the last window of a policy may be shorter). We checked heading-based splitting
  instead: only about 3% of sentences look like section headings, and many of those
  are list items, so it is not reliable enough to define paragraphs.

A passage is relevant to a question if it contains at least one relevant sentence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .core import passages as _core_passages
from .data import Policy

GRANULARITIES = ("sentence", "paragraph")
DEFAULT_PARAGRAPH_SIZE = 3


@dataclass(frozen=True)
class Passage:
    """A unit of retrieval: one sentence of a policy, or a window of consecutive sentences."""

    passage_id: str  # "<doc_id>#s<start>" (sentence) or "<doc_id>#p<start>" (paragraph)
    doc_id: str
    start: int  # index of the first sentence in the policy
    end: int  # one past the index of the last sentence
    text: str

    @property
    def sentence_indices(self) -> range:
        """Indices (from 0) of the policy sentences in this passage."""
        return range(self.start, self.end)


def make_passages(
    policy: Policy,
    granularity: str = "sentence",
    paragraph_size: int = DEFAULT_PARAGRAPH_SIZE,
) -> list[Passage]:
    """Cut a policy into passages, in document order (core.passages.build_passages)."""
    tag = {"sentence": "s", "paragraph": "p"}.get(granularity)
    if tag is None:
        raise ValueError(f"granularity must be one of {GRANULARITIES}, got {granularity!r}")
    if granularity == "paragraph" and paragraph_size < 1:
        raise ValueError("paragraph_size must be at least 1")
    passages = []
    for p in _core_passages.build_passages(policy, granularity, window=paragraph_size):
        start, end = p.sentence_ids[0], p.sentence_ids[-1] + 1
        passages.append(Passage(f"{policy.doc_id}#{tag}{start}", policy.doc_id, start, end, p.text))
    return passages


def relevant_passage_indices(passages: Sequence[Passage], relevant_sentences: Iterable[int]) -> list[int]:
    """Positions in `passages` of the passages that contain a relevant sentence
    (core.passages.relevant_passage_ids)."""
    core = [_core_passages.Passage(i, p.text, tuple(p.sentence_indices)) for i, p in enumerate(passages)]
    return sorted(_core_passages.relevant_passage_ids(core, frozenset(relevant_sentences)))
