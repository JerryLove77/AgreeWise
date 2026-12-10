"""Phase 2: tune BM25 and BM25 + PRF on the training split, then evaluate on test.

For each granularity (sentence, paragraph):
  1. grid-search BM25 k1 and b on train;
  2. with the best BM25 parameters, grid-search PRF fb_docs, fb_terms and weight on train;
  3. evaluate default BM25, tuned BM25 and tuned BM25 + PRF on test, under both relevance
     rules. The test split is never used for choosing parameters.
The tuning objective is mean nDCG@10 over answerable train questions. Train has a single
annotator, so the "any" and "majority" rules give the same train labels.

Writes results/lexical_params.json (the tuned parameters, read by later phases and by
scripts/search.py) and results/lexical_results.json, and prints a summary table.

Usage:
    python scripts/tune_lexical.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agreewise.corpus import Corpus  # noqa: E402
from agreewise.data import RELEVANCE_RULES  # noqa: E402
from agreewise.evaluation import RANKING_METRICS, evaluate_ranking  # noqa: E402
from agreewise.lexical import BM25Params, LexicalRetriever, PRFParams, save_lexical_params  # noqa: E402
from agreewise.segment import GRANULARITIES  # noqa: E402

# Grids were widened after a first run picked values on their edges (k1 = 0.6 for
# sentences, k1 = 2.0 for paragraphs, fb_terms = 5). b = 0 is the natural lower bound.
K1_GRID = (0.2, 0.4, 0.6, 0.9, 1.2, 1.5, 2.0, 3.0, 4.0)
B_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
FB_DOCS_GRID = (1, 2, 3, 5, 10)
FB_TERMS_GRID = (1, 2, 5, 10, 20)
WEIGHT_GRID = (0.05, 0.1, 0.2, 0.3, 0.5)
OBJECTIVE = "nDCG@10"
TUNE_RULE = "majority"


def _grid(corpus, questions, granularity, configs):
    """Evaluate (bm25, prf) configs on questions; best first, grid order on ties."""
    results = []
    for bm25, prf in configs:
        metrics = evaluate_ranking(corpus, LexicalRetriever(corpus, granularity, bm25, prf),
                                   rule=TUNE_RULE, questions=questions)
        results.append({"bm25": bm25, "prf": prf, "metrics": metrics})
    results.sort(key=lambda r: -r["metrics"][OBJECTIVE])
    return results


def _row(name: str, train: dict, test: dict) -> str:
    cells = [f"{train[OBJECTIVE]:.3f}"]
    for rule in RELEVANCE_RULES:
        cells += [f"{test[rule][m]:.3f}" for m in RANKING_METRICS]
    return f"  {name:18s} " + "  ".join(f"{c:>8s}" for c in cells)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args(argv)

    corpus = Corpus.load(args.processed)
    train = corpus.questions_in("train")
    tuned = {}
    report = {"objective": OBJECTIVE, "tune_rule": TUNE_RULE, "grids": {
        "k1": K1_GRID, "b": B_GRID, "fb_docs": FB_DOCS_GRID, "fb_terms": FB_TERMS_GRID, "weight": WEIGHT_GRID,
    }, "granularities": {}}

    for g in GRANULARITIES:
        start = time.time()
        bm25_grid = _grid(corpus, train, g, [(BM25Params(k1, b), None) for k1, b in itertools.product(K1_GRID, B_GRID)])
        best_bm25 = bm25_grid[0]["bm25"]
        prf_grid = _grid(corpus, train, g, [
            (best_bm25, PRFParams(d, t, w))
            for d, t, w in itertools.product(FB_DOCS_GRID, FB_TERMS_GRID, WEIGHT_GRID)
        ])
        best_prf = prf_grid[0]["prf"]
        tuned[g] = (best_bm25, best_prf)

        systems = {
            "BM25 (default)": LexicalRetriever(corpus, g),
            "BM25 (tuned)": LexicalRetriever(corpus, g, best_bm25),
            "BM25+PRF (tuned)": LexicalRetriever(corpus, g, best_bm25, best_prf),
        }
        results = {}
        for name, retriever in systems.items():
            results[name] = {
                "train": evaluate_ranking(corpus, retriever, rule=TUNE_RULE, questions=train),
                "test": {rule: evaluate_ranking(corpus, retriever, "test", rule) for rule in RELEVANCE_RULES},
            }

        report["granularities"][g] = {
            "bm25": asdict(best_bm25),
            "prf": asdict(best_prf),
            "bm25_grid_top5": [{**asdict(r["bm25"]), **r["metrics"]} for r in bm25_grid[:5]],
            "prf_grid_top5": [{**asdict(r["prf"]), **r["metrics"]} for r in prf_grid[:5]],
            "results": results,
        }

        print(f"\n== {g} passages: BM25 {asdict(best_bm25)}, PRF {asdict(best_prf)} "
              f"({len(bm25_grid) + len(prf_grid)} configurations, {time.time() - start:.0f}s)")
        header = [f"train {OBJECTIVE}"] + [f"{rule[:3]} {m}" for rule in RELEVANCE_RULES for m in RANKING_METRICS]
        print(f"  {'system':18s} " + "  ".join(f"{h[:8]:>8s}" for h in header))
        for name, r in results.items():
            print(_row(name, r["train"], r["test"]))
        n_test = {rule: results["BM25 (tuned)"]["test"][rule]["questions"] for rule in RELEVANCE_RULES}
        print(f"  (train: {results['BM25 (tuned)']['train']['questions']} answerable questions; "
              f"test: {n_test['any']} answerable under 'any', {n_test['majority']} under 'majority')")

    save_lexical_params(args.out / "lexical_params.json", tuned)
    (args.out / "lexical_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out}/lexical_params.json and {args.out}/lexical_results.json")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FileNotFoundError as error:  # a setup step was skipped; the message says which one
        sys.exit(f"error: {error}")
