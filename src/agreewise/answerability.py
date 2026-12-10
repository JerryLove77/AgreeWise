"""Phase 3: decide when a policy does not answer a question ("No relevant clause found").

The signal is the retriever's best passage score for the question: the top BM25 score, or the
top cosine similarity for dense retrieval. The system says "not found" when the signal is
below a threshold. The threshold is tuned on the training split (see tune_threshold for the
objectives; scripts/tune_hybrid.py uses macro-F1 by default), with unanswerable questions as the
positive class.

A hybrid retriever has no meaningful score of its own (see hybrid.py), so its signal comes
from its `answerability_source` component, by default the dense retriever.
"""

from __future__ import annotations

import math
from typing import Sequence

from .core import threshold as _core_threshold


def top_score(retriever, doc_id: str, question: str) -> float:
    """The answerability signal: the best passage score of the retriever (0.0 if no passages)."""
    source = getattr(retriever, "answerability_source", retriever)
    return max(source.score(doc_id, question), default=0.0)


def predict_not_found(signal: float, threshold: float) -> bool:
    """True means "No relevant clause found": the signal is below the threshold."""
    return signal < threshold


# A decision whose signal lies within this fraction of the threshold is shown as a "close call" by
# the app and scripts/search.py. The width is a display choice, checked on the training split
# only: with the dense (cosine) signal and the tuned macro-F1 thresholds, 13-16% of the train
# questions fall within 5% of the threshold, and their decisions are right 59-61% of the time,
# against 68-71% for the others. The BM25 signals showed no such drop, so pipeline.py flags close
# calls for the dense and hybrid methods only.
BORDERLINE_MARGIN = 0.05


def is_borderline(signal: float, threshold: float, margin: float = BORDERLINE_MARGIN) -> bool:
    """True when the signal is within `margin` (a fraction of the threshold) of the threshold."""
    return abs(signal - threshold) <= margin * abs(threshold)


def format_signal_and_threshold(signal: float, threshold: float) -> tuple[str, str]:
    """Both numbers with 3 decimals, or up to 6 if needed so that different values do not look
    equal (a signal of 0.47591 against a threshold of 0.47592 would otherwise show as
    "0.476 < 0.476")."""
    for decimals in range(3, 7):
        shown = f"{signal:.{decimals}f}", f"{threshold:.{decimals}f}"
        if shown[0] != shown[1]:
            break
    return shown


OBJECTIVES = ("f1", "macro_f1", "accuracy")


def _objective(name: str, tp: int, fp: int, fn: int, tn: int) -> float:
    f1_not_found = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    if name == "f1":
        return f1_not_found
    if name == "macro_f1":
        f1_found = 2 * tn / (2 * tn + fn + fp) if tn + fn + fp else 0.0
        return (f1_not_found + f1_found) / 2
    if name == "accuracy":
        return (tp + tn) / (tp + fp + fn + tn)
    raise ValueError(f"objective must be one of {OBJECTIVES}, got {name!r}")


def tune_threshold(signals: Sequence[float], unanswerable: Sequence[bool], objective: str = "f1") -> float:
    """Threshold for predicting "unanswerable" when signal < threshold, chosen to maximise:

    - "f1": F1 of the "not found" decision (the metric in our proposal);
    - "macro_f1": the mean of the F1 of the "not found" and of the "found" decisions;
    - "accuracy": the share of correct decisions.

    Every cut between two distinct signal values is tried (plus "never" and "always" not
    found); the returned threshold is the midpoint of the best cut. Ties keep the lowest
    threshold, that is, the fewest "not found" answers.
    """
    if len(signals) != len(unanswerable) or not signals:
        raise ValueError("need one label per signal, and at least one example")
    positives = sum(unanswerable)
    if positives == 0:
        raise ValueError("no unanswerable examples to tune on")
    if objective in _core_threshold.CRITERIA:  # "f1" and "macro_f1": core.threshold.tune_threshold
        threshold, _ = _core_threshold.tune_threshold(list(signals), list(unanswerable), criterion=objective)
        return threshold
    negatives = len(signals) - positives

    pairs = sorted(zip(signals, unanswerable))
    best_value = _objective(objective, 0, 0, positives, negatives)  # cut 0: predict nothing
    best_threshold = math.nextafter(pairs[0][0], -math.inf)
    tp = fp = 0
    for i, (signal, label) in enumerate(pairs):
        tp += label
        fp += not label
        nxt = pairs[i + 1][0] if i + 1 < len(pairs) else None
        if nxt is not None and nxt == signal:
            continue  # cannot cut between equal signals
        value = _objective(objective, tp, fp, positives - tp, negatives - fp)
        if value > best_value:
            best_value = value
            best_threshold = (signal + nxt) / 2 if nxt is not None else math.nextafter(signal, math.inf)
    return best_threshold
