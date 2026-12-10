"""Phase 3: tune dense and hybrid retrieval and the "not found" thresholds on train; evaluate on test.

For each granularity (sentence, paragraph), using only the training split for every choice:
  1. evaluate both sentence-embedding models and keep the better one (by nDCG@10);
  2. grid-search the hybrid: lexical component (tuned BM25 or BM25+PRF) x RRF k;
  3. tune a "not found" threshold for every method (BM25, BM25+PRF, Dense, Hybrid), by default
     by macro-F1 over the "found" and "not found" decisions (--threshold-objective; chosen in
     Phase 4, see results/evaluation.md; "f1" reproduces the Phase 3 thresholds); Hybrid uses
     the dense component's top score as its signal.
Then evaluate everything once on test under both relevance rules, next to the trivial
baseline that answers "not found" for every question.

Needs results/lexical_params.json (scripts/tune_lexical.py) and data/embeddings/
(scripts/embed_corpus.py). Writes results/phase3_params.json (read by the pipeline, the
search tool and the app) and results/phase3_results.json.

Usage:
    python scripts/tune_hybrid.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agreewise.answerability import OBJECTIVES, top_score, tune_threshold  # noqa: E402
from agreewise.corpus import Corpus  # noqa: E402
from agreewise.data import RELEVANCE_RULES  # noqa: E402
from agreewise.dense import MODELS, DenseRetriever, EmbeddingStore  # noqa: E402
from agreewise.evaluation import RANKING_METRICS, evaluate_answerability, evaluate_ranking  # noqa: E402
from agreewise.hybrid import HybridRetriever  # noqa: E402
from agreewise.lexical import LexicalRetriever, load_lexical_params  # noqa: E402
from agreewise.pipeline import save_phase3_params  # noqa: E402
from agreewise.segment import GRANULARITIES  # noqa: E402

RRF_K_GRID = (5, 10, 20, 40, 60, 100)
OBJECTIVE = "nDCG@10"
TUNE_RULE = "majority"  # identical to "any" on train (one annotator)


def _ranking_table(rows: dict) -> None:
    header = [f"train {OBJECTIVE}"] + [f"{r[:3]} {m}" for r in RELEVANCE_RULES for m in RANKING_METRICS]
    print(f"  {'ranking':30s} " + "  ".join(f"{h[:8]:>8s}" for h in header))
    for name, r in rows.items():
        cells = [r["train"][OBJECTIVE]] + [r["test"][rule][m] for rule in RELEVANCE_RULES for m in RANKING_METRICS]
        print(f"  {name:30s} " + "  ".join(f"{c:8.3f}" for c in cells))


def _answerability_table(rows: dict) -> None:
    header = ["threshold", "train F1"] + [f"{r[:3]} {m}" for r in RELEVANCE_RULES for m in ("P", "R", "F1")]
    print(f"  {'not found':30s} " + "  ".join(f"{h:>9s}" for h in header))
    for name, r in rows.items():
        cells = [r.get("threshold"), r["train"]["F1"] if "train" in r else None]
        cells += [r["test"][rule][m] for rule in RELEVANCE_RULES for m in ("precision", "recall", "F1")]
        print(f"  {name:30s} " + "  ".join(f"{c:9.3f}" if c is not None else f"{'-':>9s}" for c in cells))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--embeddings", type=Path, default=PROJECT_ROOT / "data" / "embeddings")
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--threshold-objective", choices=OBJECTIVES, default="macro_f1",
                        help='what the "not found" thresholds maximise on train (default %(default)s; '
                             "see scripts/evaluate.py for a comparison)")
    args = parser.parse_args(argv)

    corpus = Corpus.load(args.processed)
    lexical_params = load_lexical_params(args.results / "lexical_params.json")
    stores = {key: EmbeddingStore.load(args.embeddings / key, corpus) for key in MODELS}
    train = corpus.questions_in("train")
    params: dict = {}
    report: dict = {"objective": OBJECTIVE, "tune_rule": TUNE_RULE, "rrf_k_grid": RRF_K_GRID, "granularities": {}}

    for g in GRANULARITIES:
        start = time.time()
        bm25, prf = lexical_params[g]
        lexical = {"bm25": LexicalRetriever(corpus, g, bm25), "prf": LexicalRetriever(corpus, g, bm25, prf)}
        dense = {key: DenseRetriever(corpus, g, store) for key, store in stores.items()}

        # 1. dense model
        dense_train = {key: evaluate_ranking(corpus, r, rule=TUNE_RULE, questions=train) for key, r in dense.items()}
        model = max(dense_train, key=lambda key: dense_train[key][OBJECTIVE])

        # 2. hybrid
        grid = []
        for lex_key, k in itertools.product(("bm25", "prf"), RRF_K_GRID):
            hybrid = HybridRetriever([lexical[lex_key], dense[model]], k)
            grid.append({"lexical": lex_key, "k": k,
                         **evaluate_ranking(corpus, hybrid, rule=TUNE_RULE, questions=train)})
        grid.sort(key=lambda r: -r[OBJECTIVE])
        best = grid[0]
        hybrid = HybridRetriever([lexical[best["lexical"]], dense[model]], best["k"], answerability_source=dense[model])

        hybrid_name = f"Hybrid ({best['lexical']}+dense, k={best['k']})"
        ranking_systems = {
            "BM25 (tuned)": lexical["bm25"],
            "BM25+PRF (tuned)": lexical["prf"],
            **{f"Dense ({m})": dense[m] for m in MODELS},
            hybrid_name: hybrid,
        }
        ranking_rows = {
            name: {
                "train": evaluate_ranking(corpus, r, rule=TUNE_RULE, questions=train),
                "test": {rule: evaluate_ranking(corpus, r, "test", rule) for rule in RELEVANCE_RULES},
            }
            for name, r in ranking_systems.items()
        }

        # 3. "not found" thresholds
        systems = {"bm25": lexical["bm25"], "prf": lexical["prf"], "dense": dense[model], "hybrid": hybrid}
        names = {"bm25": "BM25 (tuned)", "prf": "BM25+PRF (tuned)", "dense": f"Dense ({model})",
                 "hybrid": hybrid_name}
        train_unanswerable = [not q.is_answerable(TUNE_RULE) for q in train]
        thresholds, answer_rows = {}, {}
        for method, r in systems.items():
            def signal(q, r=r):
                return top_score(r, q.doc_id, q.text)

            threshold = tune_threshold([signal(q) for q in train], train_unanswerable, args.threshold_objective)
            thresholds[method] = threshold
            answer_rows[names[method]] = {
                "threshold": threshold,
                "train": evaluate_answerability(corpus, signal, threshold, rule=TUNE_RULE, questions=train),
                "test": {rule: evaluate_answerability(corpus, signal, threshold, "test", rule)
                         for rule in RELEVANCE_RULES},
            }
        answer_rows["Always 'not found' (baseline)"] = {
            "test": {rule: evaluate_answerability(corpus, lambda q: 0.0, 1.0, "test", rule) for rule in RELEVANCE_RULES},
        }

        params[g] = {"dense_model": model, "hybrid": {"lexical": best["lexical"], "k": best["k"]},
                     "threshold_objective": args.threshold_objective, "thresholds": thresholds}
        report["granularities"][g] = {
            "dense_model": model, "dense_models_train": dense_train, "hybrid_grid": grid,
            "ranking": ranking_rows, "not_found": answer_rows,
        }

        print(f"\n== {g} passages: dense model {model}; hybrid = {best['lexical']} + dense, RRF k = {best['k']} "
              f"({time.time() - start:.0f}s)")
        _ranking_table(ranking_rows)
        print()
        _answerability_table(answer_rows)

    save_phase3_params(args.results / "phase3_params.json", params)
    (args.results / "phase3_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.results}/phase3_params.json and {args.results}/phase3_results.json")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FileNotFoundError as error:  # a setup step was skipped; the message says which one
        sys.exit(f"error: {error}")
