"""Phase 4: final evaluation on the test split, with significance tests and error analysis.

Uses the parameters tuned in Phases 2-3 (results/lexical_params.json, results/phase3_params.json)
and never changes them. For both granularities and both relevance rules, on the test split:
  1. per-question MRR, nDCG@10 and Recall@5 of every system, with 95% bootstrap confidence
     intervals of the means;
  2. paired randomization tests between systems, Holm-corrected within each family
     (one granularity, rule and metric);
  3. the "not found" decision with thresholds tuned on train under three objectives
     (F1 of "not found", macro-F1 over both decisions, accuracy);
  4. error analysis of sentence-level results under the majority rule: by lexical overlap
     between the question and its relevant sentences (also on train, in-sample), by question
     length, by OPP-115 category;
  5. a fixed random sample of failure cases for manual review;
  6. steps 1-2 again without the policies that have at most 10 passages (at paragraph level,
     the shortest test policy fits entirely in a top-10 list).
Writes results/evaluation.json, results/evaluation.md and results/failure_cases.md.

Usage:
    python scripts/evaluate.py
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import textwrap
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agreewise.analysis import (  # noqa: E402
    category_groups, group_means, length_group, overlap_group, shared_terms, short_policies,
)
from agreewise.answerability import OBJECTIVES, top_score, tune_threshold  # noqa: E402
from agreewise.corpus import Corpus  # noqa: E402
from agreewise.data import RELEVANCE_RULES  # noqa: E402
from agreewise.dense import MODELS, DenseRetriever, EmbeddingStore  # noqa: E402
from agreewise.evaluation import RANKING_METRICS, evaluate_answerability, per_question_ranking  # noqa: E402
from agreewise.hybrid import HybridRetriever  # noqa: E402
from agreewise.lexical import LexicalRetriever, load_lexical_params  # noqa: E402
from agreewise.pipeline import load_phase3_params  # noqa: E402
from agreewise.segment import GRANULARITIES  # noqa: E402
from agreewise.stats import bootstrap_ci, holm, paired_randomization_test  # noqa: E402

TUNE_RULE = "majority"  # train labels are the same under both rules
ANALYSIS_RULE = "majority"
N_FAILURES = 10
N_NOT_FOUND_EXAMPLES = 4
SHORT_POLICY_MAX_PASSAGES = 10  # fits entirely in the top 10 used by nDCG@10
SEED = 0


# -- building the tuned systems ------------------------------------------------------------


def build_systems(corpus: Corpus, results: Path, stores: dict, g: str):
    bm25_params, prf_params = load_lexical_params(results / "lexical_params.json")[g]
    phase3 = load_phase3_params(results / "phase3_params.json")[g]
    bm25 = LexicalRetriever(corpus, g, bm25_params)
    prf = LexicalRetriever(corpus, g, bm25_params, prf_params)
    dense = {m: DenseRetriever(corpus, g, stores[m]) for m in MODELS}
    chosen = phase3["dense_model"]
    lexical = bm25 if phase3["hybrid"]["lexical"] == "bm25" else prf
    hybrid = HybridRetriever([lexical, dense[chosen]], phase3["hybrid"]["k"], answerability_source=dense[chosen])
    systems = {"BM25": bm25, "BM25+PRF": prf, **{f"Dense ({m})": dense[m] for m in MODELS}, "Hybrid": hybrid}
    return systems, f"Dense ({chosen})", phase3


def comparison_pairs(dense_name: str) -> list[tuple[str, str]]:
    other = next(f"Dense ({m})" for m in MODELS if f"Dense ({m})" != dense_name)
    return [("BM25", "BM25+PRF"), ("BM25", dense_name), (other, dense_name), (dense_name, "Hybrid"), ("BM25", "Hybrid")]


# -- the evaluation steps ------------------------------------------------------------------


def summarize_ranking(per_q_rule: dict, qids: list, pairs: list) -> tuple[dict, dict]:
    """Means with bootstrap CIs, and Holm-corrected paired tests, over the given questions."""
    values = {name: {m: [scores[q][m] for q in qids] for m in RANKING_METRICS} for name, scores in per_q_rule.items()}
    summary = {"questions": len(qids), "systems": {
        name: {m: {"mean": statistics.mean(v[m]), "ci95": bootstrap_ci(v[m], seed=SEED)} for m in RANKING_METRICS}
        for name, v in values.items()
    }}
    tests = {}
    for m in RANKING_METRICS:
        rows = [{"a": a, "b": b,
                 "difference": statistics.mean(values[b][m]) - statistics.mean(values[a][m]),
                 "p": paired_randomization_test(values[a][m], values[b][m], seed=SEED)} for a, b in pairs]
        for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
            row["p_holm"] = adjusted
        tests[m] = rows
    return summary, tests


def evaluate_ranking_with_tests(corpus: Corpus, systems: dict, pairs: list) -> tuple[dict, dict, dict]:
    per_q, summary, tests = {}, {}, {}
    for rule in RELEVANCE_RULES:
        per_q[rule] = {name: per_question_ranking(corpus, r, "test", rule) for name, r in systems.items()}
        summary[rule], tests[rule] = summarize_ranking(per_q[rule], list(per_q[rule]["BM25"]), pairs)
    return per_q, summary, tests


def without_short_policies(corpus: Corpus, per_q: dict, pairs: list, granularity: str) -> dict | None:
    """Ranking results without the test policies that fit in a top-10 list (None if there are none)."""
    excluded = short_policies(corpus, "test", granularity, SHORT_POLICY_MAX_PASSAGES)
    if not excluded:
        return None
    doc_of = {q.query_id: q.doc_id for q in corpus.questions_in("test")}
    out: dict = {
        "max_passages": SHORT_POLICY_MAX_PASSAGES,
        "excluded_policies": {corpus.policies[d].name: len(corpus.passages(d, granularity)) for d in excluded},
        "ranking": {},
        "significance": {},
    }
    for rule in RELEVANCE_RULES:
        qids = [q for q in per_q[rule]["BM25"] if doc_of[q] not in excluded]
        out["ranking"][rule], out["significance"][rule] = summarize_ranking(per_q[rule], qids, pairs)
    return out


def evaluate_not_found(corpus: Corpus, systems: dict) -> dict:
    train, test = corpus.questions_in("train"), corpus.questions_in("test")
    train_labels = [not q.is_answerable(TUNE_RULE) for q in train]
    methods = {"BM25": systems["BM25"], "BM25+PRF": systems["BM25+PRF"], "Dense / Hybrid": systems["Hybrid"]}
    out: dict = {}
    for name, retriever in methods.items():
        signals = {q.query_id: top_score(retriever, q.doc_id, q.text) for q in train + test}

        def signal(q, signals=signals):
            return signals[q.query_id]

        out[name] = {}
        for objective in OBJECTIVES:
            threshold = tune_threshold([signal(q) for q in train], train_labels, objective)
            out[name][objective] = {
                "threshold": threshold,
                "train": evaluate_answerability(corpus, signal, threshold, rule=TUNE_RULE, questions=train),
                "test": {rule: evaluate_answerability(corpus, signal, threshold, "test", rule)
                         for rule in RELEVANCE_RULES},
            }
    out["Always 'not found'"] = {"-": {"threshold": None, "test": {
        rule: evaluate_answerability(corpus, lambda q: 0.0, 1.0, "test", rule) for rule in RELEVANCE_RULES}}}
    return out


def error_analysis(corpus: Corpus, per_q: dict, per_q_train: dict, systems_focus: list) -> dict:
    """Test-split groups, plus the shared-terms groups on train (in-sample, for designing extensions)."""
    def overlap(questions):
        return {q.query_id: [overlap_group(shared_terms(corpus, q, "sentence", ANALYSIS_RULE))] for q in questions}

    answerable = [q for q in corpus.questions_in("test") if q.is_answerable(ANALYSIS_RULE)]
    train_answerable = [q for q in corpus.questions_in("train") if q.is_answerable(ANALYSIS_RULE)]
    groupings = [
        ("Shared terms between question and relevant sentences", per_q, overlap(answerable)),
        ("Shared terms, training split (in-sample: parameters were tuned on it)", per_q_train,
         overlap(train_answerable)),
        ("Question length (content terms)", per_q,
         {q.query_id: [length_group(len(corpus.tokenizer(q.text)))] for q in answerable}),
        ("OPP-115 category", per_q, {q.query_id: category_groups(q) for q in answerable}),
    ]
    return {title: {name: group_means(scores[ANALYSIS_RULE][name], groups, "nDCG@10") for name in systems_focus}
            for title, scores, groups in groupings}


# -- failure cases -------------------------------------------------------------------------


def _clip(text: str, width: int = 220) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def failure_cases(corpus: Corpus, systems: dict, per_q: dict, phase3: dict) -> str:
    hybrid = systems["Hybrid"]
    rng = random.Random(SEED)
    test = corpus.questions_in("test")
    answerable = [q for q in test if q.is_answerable(ANALYSIS_RULE)]
    scores = per_q[ANALYSIS_RULE]["Hybrid"]
    misses = [q for q in answerable if scores[q.query_id]["Recall@5"] == 0]
    sample = sorted(rng.sample(misses, min(N_FAILURES, len(misses))), key=test.index)

    lines = [
        "# AgreeWise failure cases (Phase 4)",
        "",
        "Generated by `scripts/evaluate.py` for manual review. Sentence passages, test split, "
        f"`{ANALYSIS_RULE}` relevance rule, the tuned hybrid retriever. Sentence numbers (s1, s2, …) count "
        "from 1, as in the app and `scripts/search.py`.",
        "",
        f"## Ranking failures: no relevant sentence in the top 5 ({len(misses)} of {len(answerable)} "
        f"answerable questions; random sample of {len(sample)}, seed {SEED})",
        "",
    ]
    for n, q in enumerate(sample, start=1):
        policy = corpus.policies[q.doc_id]
        gold = set(q.relevant_sentences(ANALYSIS_RULE))
        ranking = hybrid.rank(q.doc_id, q.text)
        first_hit = next(i for i, d in enumerate(ranking, start=1) if d in gold)
        lines += [
            f"### {n}. [{policy.name}] {q.text}",
            "",
            f"OPP-115: {', '.join(q.categories) or '(none)'}; terms shared with relevant sentences: "
            f"{shared_terms(corpus, q, 'sentence', ANALYSIS_RULE)}; first relevant sentence at rank {first_hit}.",
            "",
            "Top 3 retrieved:",
        ]
        lines += [f"{i}. (s{d + 1}) {_clip(policy.sentences[d])}" for i, d in enumerate(ranking[:3], start=1)]
        lines += ["", "Relevant (up to 3):"]
        lines += [f"- (s{d + 1}) {_clip(policy.sentences[d])}" for d in sorted(gold)[:3]]
        lines += ["", "Notes from review: ", ""]

    threshold = phase3["thresholds"]["hybrid"]
    objective = phase3.get("threshold_objective", "f1")
    dense = hybrid.answerability_source
    false_nf, missed = [], []
    for q in test:
        signal = top_score(hybrid, q.doc_id, q.text)
        if q.is_answerable(ANALYSIS_RULE) and signal < threshold:
            false_nf.append((q, signal))
        elif not q.is_answerable(ANALYSIS_RULE) and signal >= threshold:
            missed.append((q, signal))
    lines += [f"## \"Not found\" errors (hybrid threshold {threshold:.3f}, objective `{objective}`)", ""]
    for title, items in [(f"Answerable but answered \"not found\" ({len(false_nf)} of {len(test)})", false_nf),
                         (f"Unanswerable but answered ({len(missed)} of {len(test)})", missed)]:
        lines += [f"### {title}", ""]
        for q, signal in sorted(rng.sample(items, min(N_NOT_FOUND_EXAMPLES, len(items))), key=lambda x: test.index(x[0])):
            policy = corpus.policies[q.doc_id]
            top = dense.rank(q.doc_id, q.text)[0]
            lines += [f"- [{policy.name}] {q.text} (signal {signal:.3f})",
                      f"  - closest sentence (s{top + 1}): {_clip(policy.sentences[top])}"]
        lines.append("")
    return "\n".join(lines)


# -- the markdown report -------------------------------------------------------------------


def _p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _mean_ci(cell: dict) -> str:
    lo, hi = cell["ci95"]
    return f"{cell['mean']:.3f} ({lo:.3f}–{hi:.3f})"


def _ranking_table(title: str, s: dict) -> list[str]:
    out = [f"**{title} ({s['questions']} answerable questions)**", "",
           "| System | nDCG@10 | MRR | Recall@5 |", "|---|---|---|---|"]
    for name, cells in s["systems"].items():
        out.append(f"| {name} | " + " | ".join(_mean_ci(cells[m]) for m in ("nDCG@10", "MRR", "Recall@5")) + " |")
    return out + [""]


def _significance_table(title: str, tests: dict) -> list[str]:
    out = [f"**{title}**", "", "| A → B | Δ nDCG@10 (p) | Δ MRR (p) | Δ Recall@5 (p) |", "|---|---|---|---|"]
    for i, row in enumerate(tests["nDCG@10"]):
        cells = []
        for m in ("nDCG@10", "MRR", "Recall@5"):
            r = tests[m][i]
            star = "*" if r["p_holm"] < 0.05 else ""
            cells.append(f"{r['difference']:+.3f}{star} ({_p(r['p_holm'])})")
        out.append(f"| {row['a']} → {row['b']} | " + " | ".join(cells) + " |")
    return out + [""]


SIGNIFICANCE_NOTE = ("Paired randomization test (10,000 sign flips), two-sided, Holm-corrected over the five "
                     "comparisons of each table. Δ = mean(B) − mean(A); * marks p < 0.05 after correction.")


def markdown_report(report: dict) -> str:
    out = [
        "# AgreeWise evaluation (Phase 4)",
        "",
        "Generated by `scripts/evaluate.py`. All numbers are on the PrivacyQA test split (400 questions, "
        "8 policies). Every parameter was tuned on the training split in Phases 2–3. Ranking metrics are "
        "averaged over answerable questions; brackets give 95% bootstrap confidence intervals.",
        "",
        "## 1. Ranking quality",
        "",
    ]
    for g, gr in report["granularities"].items():
        for rule in RELEVANCE_RULES:
            out += _ranking_table(f"{g.capitalize()} passages, `{rule}` rule", gr["ranking"][rule])

    out += ["## 2. Significance of the differences", "", SIGNIFICANCE_NOTE, ""]
    for g, gr in report["granularities"].items():
        for rule in RELEVANCE_RULES:
            out += _significance_table(f"{g.capitalize()} passages, `{rule}` rule", gr["significance"][rule])

    out += ["## 3. The \"not found\" decision", "",
            "Unanswerable questions are the positive class (128 of 400 under `majority`, 34 under `any`). "
            "Thresholds are tuned on train with each objective; \"train NF\" is the share of training questions "
            "answered \"not found\" (31.5% are truly unanswerable).", ""]
    for g, gr in report["granularities"].items():
        out += [f"**{g.capitalize()} passages**", "",
                "| Signal | Objective | Threshold | Train NF | P | R | F1 | Macro-F1 | Accuracy | F1 (`any`) |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for method, by_objective in gr["not_found"].items():
            for objective, row in by_objective.items():
                t = row["test"][TUNE_RULE]
                nf = f"{row['train']['predicted_not_found'] / row['train']['questions']:.0%}" if "train" in row else "–"
                thr = f"{row['threshold']:.3f}" if row["threshold"] is not None else "–"
                out.append(f"| {method} | {objective} | {thr} | {nf} | {t['precision']:.3f} | {t['recall']:.3f} | "
                           f"{t['F1']:.3f} | {t['macro_F1']:.3f} | {t['accuracy']:.3f} | {row['test']['any']['F1']:.3f} |")
        out.append("")

    out += ["## 4. Error analysis", "",
            f"Sentence passages, `{ANALYSIS_RULE}` rule, mean nDCG@10 per group (n = number of questions).", ""]
    for title, by_system in report["error_analysis"].items():
        systems = list(by_system)
        groups = sorted({grp for v in by_system.values() for grp in v})
        out += [f"**{title}**", "", "| Group | n | " + " | ".join(systems) + " |",
                "|---|---|" + "---|" * len(systems)]
        for grp in groups:
            n = by_system[systems[0]][grp][0]
            out.append(f"| {grp} | {n} | " + " | ".join(f"{by_system[s][grp][1]:.3f}" for s in systems) + " |")
        out.append("")
    out += ["## 5. Failure cases", "", "See `failure_cases.md` for a sample to review by hand.", ""]

    short = {g: gr["without_short_policies"] for g, gr in report["granularities"].items()
             if gr.get("without_short_policies")}
    out += ["## 6. Without short policies", "",
            f"A policy with at most {SHORT_POLICY_MAX_PASSAGES} passages fits entirely in a top-10 list, so "
            "nDCG@10 and Recall@5 on its questions are high whatever the system does. These tables repeat "
            "sections 1 and 2 without the questions on such policies. " + SIGNIFICANCE_NOTE, ""]
    if not short:
        out += ["No test policy is that short at either granularity.", ""]
    for g, r in short.items():
        left_out = ", ".join(f"{name} ({n} passages)" for name, n in r["excluded_policies"].items())
        out += [f"{g.capitalize()} passages, left out: {left_out}.", ""]
        for rule in RELEVANCE_RULES:
            out += _ranking_table(f"{g.capitalize()} passages, `{rule}` rule, without short policies",
                                  r["ranking"][rule])
            out += _significance_table(f"Significance, {g} passages, `{rule}` rule, without short policies",
                                       r["significance"][rule])
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--embeddings", type=Path, default=PROJECT_ROOT / "data" / "embeddings")
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args(argv)

    start = time.time()
    corpus = Corpus.load(args.processed)
    stores = {m: EmbeddingStore.load(args.embeddings / m, corpus) for m in MODELS}
    report: dict = {"seed": SEED, "granularities": {}}
    for g in GRANULARITIES:
        systems, dense_name, phase3 = build_systems(corpus, args.results, stores, g)
        pairs = comparison_pairs(dense_name)
        per_q, summary, tests = evaluate_ranking_with_tests(corpus, systems, pairs)
        report["granularities"][g] = {
            "ranking": summary,
            "significance": tests,
            "not_found": evaluate_not_found(corpus, systems),
            "without_short_policies": without_short_policies(corpus, per_q, pairs, g),
        }
        if g == "sentence":
            focus = ["BM25", dense_name, "Hybrid"]
            per_q_train = {ANALYSIS_RULE: {name: per_question_ranking(corpus, systems[name], "train", ANALYSIS_RULE)
                                           for name in focus}}
            report["error_analysis"] = error_analysis(corpus, per_q, per_q_train, focus)
            failures = failure_cases(corpus, systems, per_q, phase3)

    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown = markdown_report(report)
    (args.results / "evaluation.md").write_text(markdown, encoding="utf-8")
    (args.results / "failure_cases.md").write_text(failures, encoding="utf-8")
    print(markdown)
    print(textwrap.dedent(f"""
        Wrote {args.results}/evaluation.json, evaluation.md and failure_cases.md ({time.time() - start:.0f}s)"""))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FileNotFoundError as error:  # a setup step was skipped; the message says which one
        sys.exit(f"error: {error}")
