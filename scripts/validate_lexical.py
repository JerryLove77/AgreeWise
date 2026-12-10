"""Phase 2 checks: held-out validation of the tuned parameters, and the ranking convention.

1. Held-out validation. scripts/tune_lexical.py chooses the BM25 and PRF parameters on all 27
   train policies and measures the gain on the same questions. Here the train policies are split
   by policy into 22 for tuning and 5 for validation (src/agreewise/splits.py), the same grids
   are searched on the 22, and default BM25, tuned BM25 and tuned BM25+PRF are compared on the 5
   policies that were held out. This is repeated for several random splits.
2. Ranking convention. The results tables rank every passage of a policy, so passages that share
   no term with the question fill the end of a BM25 ranking in document order. This reports the
   test metrics of the lexical systems of results/lexical_params.json both ways: with every
   passage ranked, and with only the matching passages (what the app shows).

The test split is not used for any choice. Needs results/lexical_params.json
(scripts/tune_lexical.py). Writes results/lexical_validation.json and prints a summary.

Usage:
    python scripts/validate_lexical.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from agreewise.corpus import Corpus  # noqa: E402
from agreewise.data import RELEVANCE_RULES  # noqa: E402
from agreewise.evaluation import RANKING_METRICS, evaluate_ranking, per_question_ranking  # noqa: E402
from agreewise.lexical import BM25Params, LexicalRetriever, PRFParams, load_lexical_params  # noqa: E402
from agreewise.segment import GRANULARITIES  # noqa: E402
from agreewise.splits import SEED, VALIDATION_POLICIES, split_train_policies  # noqa: E402
from tune_lexical import (  # noqa: E402
    B_GRID, FB_DOCS_GRID, FB_TERMS_GRID, K1_GRID, OBJECTIVE, TUNE_RULE, WEIGHT_GRID,
)

N_SPLITS = 10  # seeds SEED, SEED + 1, ...
SYSTEMS = ("BM25 (default)", "BM25 (tuned)", "BM25+PRF (tuned)")


class QuestionScores:
    """Per-question metrics of lexical configurations on the train questions, computed once per
    configuration: a split then only changes which questions are averaged."""

    def __init__(self, corpus: Corpus, granularity: str):
        self.corpus = corpus
        self.granularity = granularity
        self.questions = corpus.questions_in("train")
        self._cache: dict[tuple, dict[str, dict[str, float]]] = {}

    def of(self, bm25: BM25Params, prf: PRFParams | None = None) -> dict[str, dict[str, float]]:
        key = (bm25, prf)
        if key not in self._cache:
            retriever = LexicalRetriever(self.corpus, self.granularity, bm25, prf)
            self._cache[key] = per_question_ranking(self.corpus, retriever, rule=TUNE_RULE, questions=self.questions)
        return self._cache[key]

    def mean(self, query_ids: list[str], bm25: BM25Params, prf: PRFParams | None = None) -> dict[str, float]:
        scores = self.of(bm25, prf)
        return {m: sum(scores[q][m] for q in query_ids) / len(query_ids) for m in RANKING_METRICS}

    def best(self, query_ids: list[str], configs: list[tuple]) -> tuple:
        """The configuration with the highest mean objective; the first in grid order on ties."""
        return max(configs, key=lambda c: self.mean(query_ids, *c)[OBJECTIVE])


def held_out_validation(corpus: Corpus, granularity: str, committed: tuple[BM25Params, PRFParams]) -> dict:
    scores = QuestionScores(corpus, granularity)
    answerable = scores.of(BM25Params())  # query ids of the answerable train questions
    policy_of = {q.query_id: q.doc_id for q in scores.questions if q.query_id in answerable}
    policies = [p.doc_id for p in corpus.policies_in("train")]
    bm25_grid = [(BM25Params(k1, b), None) for k1, b in itertools.product(K1_GRID, B_GRID)]

    splits = []
    for seed in range(SEED, SEED + N_SPLITS):
        _, validation = split_train_policies(policies, VALIDATION_POLICIES, seed)
        held_out = [q for q, doc in policy_of.items() if doc in validation]
        tuning = [q for q, doc in policy_of.items() if doc not in validation]
        bm25, _ = scores.best(tuning, bm25_grid)
        _, prf = scores.best(tuning, [
            (bm25, PRFParams(d, t, w)) for d, t, w in itertools.product(FB_DOCS_GRID, FB_TERMS_GRID, WEIGHT_GRID)
        ])
        splits.append({
            "seed": seed,
            "validation_policies": validation,
            "tuning_questions": len(tuning),
            "validation_questions": len(held_out),
            "bm25": asdict(bm25),
            "prf": asdict(prf),
            "validation": {
                "BM25 (default)": scores.mean(held_out, BM25Params()),
                "BM25 (tuned)": scores.mean(held_out, bm25),
                "BM25+PRF (tuned)": scores.mean(held_out, bm25, prf),
                # Tuned on all 27 policies, the held-out ones included: for reference only.
                "BM25 (results/lexical_params.json)": scores.mean(held_out, committed[0]),
            },
        })

    def mean_of(system: str, metric: str) -> float:
        return sum(s["validation"][system][metric] for s in splits) / len(splits)

    def wins(better: str, worse: str) -> int:
        return sum(s["validation"][better][OBJECTIVE] > s["validation"][worse][OBJECTIVE] for s in splits)

    return {
        "splits": splits,
        "mean_validation": {name: {m: mean_of(name, m) for m in RANKING_METRICS} for name in splits[0]["validation"]},
        "splits_where_tuned_bm25_beats_default": wins("BM25 (tuned)", "BM25 (default)"),
        "splits_where_prf_beats_tuned_bm25": wins("BM25+PRF (tuned)", "BM25 (tuned)"),
        "splits_choosing_b_0": sum(s["bm25"]["b"] == 0 for s in splits),
        "splits_choosing_the_committed_bm25": sum(s["bm25"] == asdict(committed[0]) for s in splits),
    }


def ranking_conventions(corpus: Corpus, granularity: str, committed: tuple[BM25Params, PRFParams]) -> dict:
    bm25, prf = committed
    systems = {
        "BM25 (default)": LexicalRetriever(corpus, granularity),
        "BM25 (tuned)": LexicalRetriever(corpus, granularity, bm25),
        "BM25+PRF (tuned)": LexicalRetriever(corpus, granularity, bm25, prf),
    }
    return {
        name: {
            rule: {
                "all_passages": evaluate_ranking(corpus, retriever, "test", rule),
                "matched_only": evaluate_ranking(corpus, retriever, "test", rule, matched_only=True),
            }
            for rule in RELEVANCE_RULES
        }
        for name, retriever in systems.items()
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args(argv)

    corpus = Corpus.load(args.processed)
    params = load_lexical_params(args.results / "lexical_params.json")
    report = {
        "objective": OBJECTIVE,
        "validation_policies": VALIDATION_POLICIES,
        "seeds": list(range(SEED, SEED + N_SPLITS)),
        "granularities": {},
    }
    for g in GRANULARITIES:
        validation = held_out_validation(corpus, g, params[g])
        conventions = ranking_conventions(corpus, g, params[g])
        report["granularities"][g] = {"held_out_validation": validation, "ranking_convention": conventions}

        print(f"\n== {g} passages")
        print(f"  Held-out validation: {N_SPLITS} splits, {VALIDATION_POLICIES} of "
              f"{len(corpus.policies_in('train'))} train policies held out; mean over splits")
        print(f"  {'system':36s} " + "  ".join(f"{m:>8s}" for m in RANKING_METRICS))
        for name, means in validation["mean_validation"].items():
            print(f"  {name:36s} " + "  ".join(f"{means[m]:8.3f}" for m in RANKING_METRICS))
        print(f"  tuned BM25 beats default BM25 on {validation['splits_where_tuned_bm25_beats_default']} of "
              f"{N_SPLITS} splits ({OBJECTIVE}); PRF beats tuned BM25 on "
              f"{validation['splits_where_prf_beats_tuned_bm25']}; b = 0 is chosen on "
              f"{validation['splits_choosing_b_0']}")
        print("  chosen (k1, b): " + ", ".join(f"({s['bm25']['k1']}, {s['bm25']['b']})" for s in validation["splits"]))

        print(f"\n  Test {OBJECTIVE}: every passage ranked -> only matching passages ranked")
        print(f"  {'system':36s} " + "  ".join(f"{rule:>16s}" for rule in RELEVANCE_RULES))
        for name, by_rule in conventions.items():
            cells = [f"{by_rule[r]['all_passages'][OBJECTIVE]:.3f} -> {by_rule[r]['matched_only'][OBJECTIVE]:.3f}"
                     for r in RELEVANCE_RULES]
            print(f"  {name:36s} " + "  ".join(f"{c:>16s}" for c in cells))

    out = args.results / "lexical_validation.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FileNotFoundError as error:  # a setup step was skipped; the message says which one
        sys.exit(f"error: {error}")
