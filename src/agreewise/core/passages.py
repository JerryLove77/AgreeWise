"""Split a policy into retrieval passages at sentence or paragraph granularity."""

from dataclasses import dataclass

from . import config

GRANULARITIES = ("sentence", "paragraph")


@dataclass(frozen=True)
class Passage:
    passage_id: int  # position within the policy at this granularity
    text: str
    sentence_ids: tuple[int, ...]


def build_passages(policy, granularity, window=config.PARAGRAPH_WINDOW):
    """Return the policy's passages in document order.

    "paragraph" passages are non-overlapping windows of `window` consecutive
    sentences (PrivacyQA has no paragraph breaks); the last one may be shorter.
    """
    if granularity == "sentence":
        size = 1
    elif granularity == "paragraph":
        if window < 1:
            raise ValueError(f"window must be at least 1, got {window}")
        size = window
    else:
        raise ValueError(f"granularity must be one of {GRANULARITIES}, got {granularity!r}")

    sentences = policy.sentences
    return [
        Passage(
            passage_id=pid,
            text=" ".join(sentences[start : start + size]),
            sentence_ids=tuple(range(start, min(start + size, len(sentences)))),
        )
        for pid, start in enumerate(range(0, len(sentences), size))
    ]


def relevant_passage_ids(passages, relevant_sentences):
    """A passage is relevant if it contains at least one relevant sentence."""
    return frozenset(
        p.passage_id for p in passages if relevant_sentences.intersection(p.sentence_ids)
    )
