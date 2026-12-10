"""Evaluate a retriever on PrivacyQA.

Ranking metrics (MRR, nDCG@10, Recall@5) are averaged over the answerable questions only
(questions with at least one relevant passage under the chosen relevance rule). The "not
found" decision is evaluated over all questions, with unanswerable questions as the
positive class.
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional, Protocol

from .corpus import Corpus
from .data import Question
from .metrics import ndcg_at_k, precision_recall_f1, recall_at_k, reciprocal_rank

RANKING_METRICS = ("MRR", "nDCG@10", "Recall@5")


class Retriever(Protocol):
    """What the evaluation needs from a retriever: its granularity, and a ranking of the
    policy's passages (positions in Corpus.passages), best first."""

    granularity: str

    def rank(self, doc_id: str, question: str) -> list[int]: ...


def per_question_ranking(
    corpus: Corpus,
    retriever: Retriever,
    split: str = "test",
    rule: str = "majority",
    questions: Optional[Iterable[Question]] = None,
    matched_only: bool = False,
) -> dict[str, dict[str, float]]:
    """MRR, nDCG@10 and Recall@5 of every answerable question, keyed by query_id (file order).

    By default every passage of the policy is ranked. For a lexical retriever that includes
    passages that share no term with the question: they score zero and fill the end of the
    ranking in document order, and some of them are relevant. With matched_only=True such
    passages are left out (the retriever must have rank_matched), which is what the app and
    scripts/search.py show for BM25 and BM25+PRF.
    """
    if questions is None:
        questions = corpus.questions_in(split)
    out: dict[str, dict[str, float]] = {}
    for q in questions:
        gold = corpus.relevant_passages(q, retriever.granularity, rule)
        if not gold:
            continue
        ranking = retriever.rank_matched(q.doc_id, q.text) if matched_only else retriever.rank(q.doc_id, q.text)
        out[q.query_id] = {
            "MRR": reciprocal_rank(ranking, gold),
            "nDCG@10": ndcg_at_k(ranking, gold, 10),
            "Recall@5": recall_at_k(ranking, gold, 5),
        }
    return out


def evaluate_ranking(
    corpus: Corpus,
    retriever: Retriever,
    split: str = "test",
    rule: str = "majority",
    questions: Optional[Iterable[Question]] = None,
    matched_only: bool = False,
) -> dict[str, float]:
    """Mean MRR, nDCG@10 and Recall@5 over answerable questions, plus their count."""
    scores = per_question_ranking(corpus, retriever, split, rule, questions, matched_only)
    if not scores:
        raise ValueError("no answerable questions to evaluate")
    result = {m: sum(s[m] for s in scores.values()) / len(scores) for m in RANKING_METRICS}
    result["questions"] = len(scores)
    return result


def evaluate_answerability(
    corpus: Corpus,
    signal: Callable[[Question], float],
    threshold: float,
    split: str = "test",
    rule: str = "majority",
    questions: Optional[Iterable[Question]] = None,
) -> dict[str, float]:
    """Metrics of predicting "not found" when signal(question) < threshold.

    precision, recall and F1 are for the "not found" class; macro_F1 averages the F1 of the
    "not found" and the "found" decisions.
    """
    if questions is None:
        questions = corpus.questions_in(split)
    questions = list(questions)
    actual = [not q.is_answerable(rule) for q in questions]
    predicted = [signal(q) < threshold for q in questions]
    precision, recall, f1 = precision_recall_f1(predicted, actual)
    _, _, f1_found = precision_recall_f1([not p for p in predicted], [not a for a in actual])
    correct = sum(p == a for p, a in zip(predicted, actual))
    return {
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "macro_F1": (f1 + f1_found) / 2,
        "accuracy": correct / len(questions),
        "predicted_not_found": sum(predicted),
        "unanswerable": sum(actual),
        "questions": len(questions),
    }
