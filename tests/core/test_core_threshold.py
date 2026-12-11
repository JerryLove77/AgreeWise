"""Tests for answerability threshold tuning and metrics."""

import pytest

from agreewise.core.loader import Dataset, Policy, Question
from agreewise.core.threshold import (
    answerability_metrics,
    collect_scores,
    predict_not_found,
    tune_threshold,
)


def test_answerability_metrics_by_hand():
    # not found is the positive class
    pred = [True, True, False, False, True]
    true = [True, False, True, False, True]
    m = answerability_metrics(pred, true)
    # tp=2 fp=1 fn=1 tn=1
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    # "found" class: tp=1 (tn), fp=1 (fn), fn=1 (fp) -> F1 0.5
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.5) / 2)
    assert m["flagged_rate"] == pytest.approx(3 / 5)
    assert (m["answerable_flagged"], m["unanswerable_answered"]) == (1, 1)


def test_always_not_found_baseline():
    m = answerability_metrics([True] * 4, [True, False, False, False])
    assert m["precision"] == 0.25 and m["recall"] == 1.0
    assert m["f1"] == pytest.approx(0.4)
    assert m["macro_f1"] == pytest.approx(0.2)  # "found" F1 is 0


def test_metrics_reject_mismatched_lengths():
    with pytest.raises(ValueError):
        answerability_metrics([True], [True, False])


def test_predict_not_found_is_strictly_below_threshold():
    assert predict_not_found([0.1, 0.5, 0.9], 0.5).tolist() == [True, False, False]


def test_tune_threshold_separates_perfectly_separable_scores():
    scores = [0.1, 0.2, 0.3, 0.7, 0.8]
    unanswerable = [True, True, True, False, False]
    for criterion in ("f1", "macro_f1"):
        threshold, m = tune_threshold(scores, unanswerable, criterion)
        assert 0.3 < threshold < 0.7
        assert m[criterion] == pytest.approx(1.0)


def test_tune_threshold_criteria_can_differ():
    # F1 of "not found" alone favours flagging everything here; macro-F1 does not.
    # By hand: F1 peaks (2/3) when the lowest 6 are flagged, macro-F1 (2/3)
    # when only the lowest one is.
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    unanswerable = [True, False, False, True, False, True, False, False]
    t_f1, m_f1 = tune_threshold(scores, unanswerable, "f1")
    t_macro, m_macro = tune_threshold(scores, unanswerable, "macro_f1")
    assert m_f1["flagged_rate"] == pytest.approx(6 / 8)
    assert m_macro["flagged_rate"] == pytest.approx(1 / 8)
    assert m_f1["f1"] == pytest.approx(2 / 3)
    assert m_macro["macro_f1"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        tune_threshold(scores, unanswerable, "accuracy")


def test_collect_scores_includes_unanswerable_questions():
    policies = {"a": Policy("a", "A", "test", tuple(f"s{i}" for i in range(4)))}
    questions = (
        Question("q1", "a", "hi", {"majority": frozenset({1}), "any": frozenset({1})}, 3),
        Question("q2", "a", "hello", {"majority": frozenset(), "any": frozenset({2})}, 3),
    )
    dataset = Dataset("test", policies, questions)

    def make_scorer(passages):
        return lambda query: len(query) / len(passages)

    scores = collect_scores(dataset, make_scorer, "sentence", "majority")
    assert [(s.query_id, s.score, s.unanswerable) for s in scores] == [
        ("q1", 0.5, False),
        ("q2", 1.25, True),
    ]
    assert not any(s.unanswerable for s in collect_scores(dataset, make_scorer, "sentence", "any"))
    with pytest.raises(ValueError, match="unknown policy"):
        collect_scores(dataset, make_scorer, "sentence", policy_ids=["zzz"])
