"""Phase 1: build the processed corpus and the inverted indexes from raw PrivacyQA.

Reads data/raw/privacyqa/ (see download_privacyqa.py), validates the files, writes
data/processed/ (policies.jsonl, questions.jsonl, meta.json, stats.json), builds the
inverted index of every policy at both granularities, and prints dataset statistics.

Usage:
    python scripts/build_corpus.py
    python scripts/build_corpus.py --paragraph-size 4
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agreewise.corpus import Corpus  # noqa: E402
from agreewise.data import RELEVANCE_RULES, SPLITS  # noqa: E402
from agreewise.segment import DEFAULT_PARAGRAPH_SIZE, GRANULARITIES  # noqa: E402


def _summary(values: list[float]) -> dict:
    return {"min": min(values), "mean": round(statistics.mean(values), 1), "max": max(values)}


def compute_stats(corpus: Corpus) -> dict:
    stats: dict = {"paragraph_size": corpus.paragraph_size}
    for split in SPLITS:
        policies = corpus.policies_in(split)
        questions = corpus.questions_in(split)
        s: dict = {
            "policies": len(policies),
            "questions": len(questions),
            "sentences_per_policy": _summary([len(p.sentences) for p in policies]),
        }
        for g in GRANULARITIES:
            indexes = [corpus.index(p.doc_id, g) for p in policies]
            s[f"{g}_index"] = {
                "passages_per_policy": _summary([ix.num_docs for ix in indexes]),
                "vocabulary_per_policy": _summary([len(ix.vocabulary) for ix in indexes]),
                "tokens_per_passage_mean": round(
                    sum(sum(ix.doc_lengths) for ix in indexes) / sum(ix.num_docs for ix in indexes), 1
                ),
                "passages_with_no_tokens": sum(ix.doc_lengths.count(0) for ix in indexes),
            }
        for rule in RELEVANCE_RULES:
            answerable = [q for q in questions if q.is_answerable(rule)]
            unanswerable = len(questions) - len(answerable)
            s[f"rule_{rule}"] = {
                "unanswerable_questions": unanswerable,
                "unanswerable_pct": round(100 * unanswerable / len(questions), 1),
                "relevant_sentences_per_answerable_question": round(
                    statistics.mean(len(q.relevant_sentences(rule)) for q in answerable), 2
                ),
                "relevant_paragraphs_per_answerable_question": round(
                    statistics.mean(len(corpus.relevant_passages(q, "paragraph", rule)) for q in answerable), 2
                ),
            }
        categories = Counter(c for q in questions for c in q.categories)
        s["opp115_categories"] = dict(categories.most_common())
        s["questions_without_category"] = sum(1 for q in questions if not q.categories)
        stats[split] = s
    return stats


def print_stats(stats: dict) -> None:
    print(f"\nParagraph = {stats['paragraph_size']} consecutive sentences\n")
    for split in SPLITS:
        s = stats[split]
        sp = s["sentences_per_policy"]
        print(f"[{split}] {s['policies']} policies, {s['questions']} questions; "
              f"sentences per policy min/mean/max = {sp['min']}/{sp['mean']}/{sp['max']}")
        for g in GRANULARITIES:
            ix = s[f"{g}_index"]
            print(f"  {g:9s} index: {ix['passages_per_policy']['mean']} passages/policy, "
                  f"vocabulary {ix['vocabulary_per_policy']['mean']}/policy, "
                  f"{ix['tokens_per_passage_mean']} tokens/passage, "
                  f"{ix['passages_with_no_tokens']} passages with no tokens")
        for rule in RELEVANCE_RULES:
            r = s[f"rule_{rule}"]
            print(f"  relevance={rule:8s}: {r['unanswerable_questions']} unanswerable ({r['unanswerable_pct']}%), "
                  f"{r['relevant_sentences_per_answerable_question']} relevant sentences and "
                  f"{r['relevant_paragraphs_per_answerable_question']} relevant paragraphs per answerable question")
        print(f"  OPP-115 categories: {s['opp115_categories']} "
              f"({s['questions_without_category']} questions without a category)\n")


def print_example(corpus: Corpus) -> None:
    q = next(q for q in corpus.questions_in("test") if q.is_answerable("majority"))
    policy = corpus.policies[q.doc_id]
    print(f"Example (test): [{policy.name}] {q.text!r}")
    for i in q.relevant_sentences("majority")[:3]:
        print(f"  relevant sentence {i}: {policy.sentences[i][:150]}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=PROJECT_ROOT / "data" / "raw" / "privacyqa")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--paragraph-size", type=int, default=DEFAULT_PARAGRAPH_SIZE,
                        help="sentences per paragraph-level passage (default %(default)s)")
    args = parser.parse_args(argv)

    if not (args.raw / "policy_train_data.csv").exists():
        print(f"No PrivacyQA files in {args.raw}. Run: python scripts/download_privacyqa.py", file=sys.stderr)
        return 1

    corpus = Corpus.from_raw(args.raw, paragraph_size=args.paragraph_size)
    corpus.save(args.out)
    stats = compute_stats(corpus)  # also builds every index
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print_stats(stats)
    print_example(corpus)
    print(f"Wrote {args.out}/: policies.jsonl, questions.jsonl, meta.json, stats.json")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FileNotFoundError as error:  # a setup step was skipped; the message says which one
        sys.exit(f"error: {error}")
