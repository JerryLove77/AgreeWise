"""The "No relevant clause found" decision: a threshold on a per-question score.

A question is predicted "not found" when its score (e.g. the top dense
similarity in the policy) is below the threshold. "Not found" is the
positive class for precision, recall and F1; macro-F1 is the mean of the
F1 of the "not found" and the "found" decisions.
"""

from dataclasses import dataclass

import numpy as np

from . import config
from .passages import build_passages, relevant_passage_ids

CRITERIA = ("f1", "macro_f1")


@dataclass(frozen=True)
class QuestionScore:
    query_id: str
    score: float
    unanswerable: bool


def _f1(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def answerability_metrics(predicted_not_found, unanswerable):
    """Metrics of the "not found" decision from two parallel boolean sequences."""
    pred = np.asarray(predicted_not_found, dtype=bool)
    true = np.asarray(unanswerable, dtype=bool)
    if pred.shape != true.shape:
        raise ValueError("predictions and labels must have the same length")
    tp = int(np.sum(pred & true))
    fp = int(np.sum(pred & ~true))
    fn = int(np.sum(~pred & true))
    tn = int(np.sum(~pred & ~true))
    precision, recall, f1 = _f1(tp, fp, fn)
    _, _, f1_found = _f1(tn, fn, fp)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": (f1 + f1_found) / 2,
        "flagged_rate": float(pred.mean()) if len(pred) else 0.0,
        "answerable_flagged": fp,  # answerable questions wrongly told "not found"
        "unanswerable_answered": fn,  # unanswerable questions that still get an answer
    }


def predict_not_found(scores, threshold):
    return np.asarray(scores, dtype=float) < threshold


def tune_threshold(scores, unanswerable, criterion="macro_f1"):
    """Return (threshold, metrics) maximizing `criterion` on the given data.

    Candidates are midpoints between consecutive distinct scores, plus one
    below and one above all scores; ties keep the lowest threshold, i.e. the
    one that flags the fewest questions.
    """
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}, got {criterion!r}")
    scores = np.asarray(scores, dtype=float)
    if not len(scores):
        raise ValueError("need at least one score")
    distinct = np.unique(scores)
    candidates = np.concatenate(
        [[distinct[0] - 1.0], (distinct[:-1] + distinct[1:]) / 2, [distinct[-1] + 1.0]]
    )
    best = None
    for threshold in candidates:
        metrics = answerability_metrics(predict_not_found(scores, threshold), unanswerable)
        if best is None or metrics[criterion] > best[1][criterion]:
            best = (float(threshold), metrics)
    return best


def collect_scores(
    dataset,
    make_scorer,
    granularity,
    relevance=config.RELEVANCE_DEFINITION,
    policy_ids=None,
    window=config.PARAGRAPH_WINDOW,
):
    """Score every question (answerable or not) of `dataset`.

    make_scorer(passages) is called once per policy and must return a
    function mapping a question string to one float.
    """
    selected = set(dataset.policies) if policy_ids is None else set(policy_ids)
    unknown = selected - set(dataset.policies)
    if unknown:
        raise ValueError(f"unknown policy ids: {sorted(unknown)}")
    passages = {
        pid: build_passages(dataset.policies[pid], granularity, window) for pid in selected
    }
    scorers = {pid: make_scorer(passages[pid]) for pid in selected}
    results = []
    for question in dataset.questions:
        if question.policy_id not in selected:
            continue
        relevant = relevant_passage_ids(
            passages[question.policy_id], question.relevant[relevance]
        )
        results.append(
            QuestionScore(
                question.query_id,
                float(scorers[question.policy_id](question.text)),
                unanswerable=not relevant,
            )
        )
    if not results:
        raise ValueError("no questions to score")
    return results
