"""Phase 4: group questions for error analysis.

- Lexical overlap: how many distinct question terms (after tokenizing and stemming) occur in
  at least one relevant passage. With 0 shared terms BM25 cannot score any relevant passage
  above zero, so this measures the vocabulary gap our proposal is about.
- Question length: the number of content terms after stopword removal; very short questions
  are a rough proxy for vague ones.
- OPP-115 categories from PrivacyQA's meta-annotations (a question can have several, or none).
- Policy size: a policy with at most 10 passages fits entirely in a top-10 list, so nDCG@10 and
  Recall@5 on its questions are high whatever the retriever does. short_policies() finds them so
  that results can also be reported without them.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping

from .corpus import Corpus
from .data import Question


def shared_terms(corpus: Corpus, question: Question, granularity: str = "sentence", rule: str = "majority") -> int:
    """Number of distinct question terms that occur in at least one relevant passage."""
    terms = set(corpus.tokenizer(question.text))
    index = corpus.index(question.doc_id, granularity)
    present: set[str] = set()
    for doc in corpus.relevant_passages(question, granularity, rule):
        present |= terms & index.term_counts(doc).keys()
    return len(present)


def overlap_group(n_shared: int) -> str:
    """Group label for the number of terms a question shares with its relevant passages."""
    return "0 shared terms" if n_shared == 0 else "1 shared term" if n_shared == 1 else "2+ shared terms"


def length_group(n_terms: int) -> str:
    """Group label for a question's number of content terms (after stopword removal)."""
    return "0-2 terms" if n_terms <= 2 else "3-4 terms" if n_terms <= 4 else "5+ terms"


def short_policies(corpus: Corpus, split: str, granularity: str = "paragraph", max_passages: int = 10) -> list[str]:
    """Doc ids of the split's policies that have at most max_passages passages."""
    return [p.doc_id for p in corpus.policies_in(split) if len(corpus.passages(p.doc_id, granularity)) <= max_passages]


def category_groups(question: Question) -> list[str]:
    """The question's OPP-115 categories, or "(none)"."""
    return list(question.categories) or ["(none)"]


def group_means(
    per_question: Mapping[str, Mapping[str, float]],
    groups: Mapping[str, Iterable[str]],
    metric: str,
) -> dict[str, tuple[int, float]]:
    """{group: (number of questions, mean metric)} over the questions present in per_question."""
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for query_id, scores in per_question.items():
        for group in groups[query_id]:
            sums[group] += scores[metric]
            counts[group] += 1
    return {g: (counts[g], sums[g] / counts[g]) for g in sorted(counts)}
