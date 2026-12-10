"""Search one privacy policy from the command line.

Usage:
    python scripts/search.py --list
    python scripts/search.py --policy fiverr "who can read my chats?"
    python scripts/search.py --policy groupon --method bm25 --granularity paragraph --top 3 "do you sell my data"

--policy matches any part of the app name, PrivacyQA DocID or package name (case-insensitive).
--method is one of bm25, prf, dense, hybrid (default hybrid). dense and hybrid need the
packages in requirements.txt and, for speed, the vectors from scripts/embed_corpus.py.
Tuned parameters and "not found" thresholds are read from results/ when present.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agreewise.answerability import BORDERLINE_MARGIN, format_signal_and_threshold  # noqa: E402
from agreewise.corpus import Corpus  # noqa: E402
from agreewise.pipeline import METHOD_NAMES, METHODS, AgreeWise  # noqa: E402
from agreewise.segment import GRANULARITIES  # noqa: E402


def list_policies(corpus: Corpus) -> None:
    counts = {doc_id: 0 for doc_id in corpus.policies}
    for q in corpus.questions:
        counts[q.doc_id] += 1
    print(f"{'app':45s} {'split':5s} {'sentences':>9s} {'questions':>9s}  package")
    for p in sorted(corpus.policies.values(), key=lambda p: (p.split, p.name.lower())):
        print(f"{p.name[:45]:45s} {p.split:5s} {len(p.sentences):9d} {counts[p.doc_id]:9d}  {p.app_id}")


def find_policy(corpus: Corpus, query: str):
    needle = query.lower()
    matches = [p for p in corpus.policies.values()
               if needle in p.name.lower() or needle in p.doc_id.lower() or needle in p.app_id.lower()]
    exact = [p for p in matches if p.name.lower() == needle]
    return exact if len(exact) == 1 else matches


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="the question to ask")
    parser.add_argument("--policy", help="which app's policy to search")
    parser.add_argument("--method", choices=METHODS, default="hybrid")
    parser.add_argument("--granularity", choices=GRANULARITIES, default="sentence")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--list", action="store_true", help="list the available policies")
    args = parser.parse_args(argv)

    system = AgreeWise(PROJECT_ROOT, args.granularity)
    if args.list:
        list_policies(system.corpus)
        return 0
    if not args.policy or not args.question or not args.question.strip():
        parser.error("give --policy and a question, or use --list")
    if args.top < 1:
        parser.error("--top must be at least 1")

    matches = find_policy(system.corpus, args.policy)
    if len(matches) != 1:
        print(f"--policy {args.policy!r} matches {len(matches)} policies"
              + (": " + ", ".join(sorted(p.name for p in matches)) if matches else "; use --list"), file=sys.stderr)
        return 1
    policy = matches[0]

    answer = system.ask(policy.doc_id, args.question, args.method, args.top)
    n = len(system.corpus.passages(policy.doc_id, args.granularity))
    print(f"{policy.name}: {n} {args.granularity} passages; {METHOD_NAMES[args.method]}"
          f" ({'tuned' if system.tuned else 'default'} parameters)")
    if answer.threshold is None:
        print(f"Answerability signal {answer.signal:.3f} (no tuned threshold: run scripts/tune_hybrid.py)\n")
    else:
        close = (f"; close call: within {BORDERLINE_MARGIN:.0%} of the threshold, so less reliable"
                 if answer.borderline else "")
        signal, threshold = format_signal_and_threshold(answer.signal, answer.threshold)
        if answer.not_found:
            print(f"No relevant clause found (signal {signal} < threshold {threshold}{close})."
                  + (" Closest passages anyway:" if answer.hits else "") + "\n")
        else:
            print(f"Relevant clauses found (signal {signal} >= threshold {threshold}{close})\n")

    if not answer.hits:
        print(f"None of the question's words appear in this policy (common words are ignored), so "
              f"{METHOD_NAMES[args.method]} has no passage to rank; try --method hybrid or dense.")
    for hit in answer.hits:
        p = hit.passage
        # Numbered from 1, as in the app (passage.start is a 0-based index).
        where = f"sentence {p.start + 1}" if p.end - p.start == 1 else f"sentences {p.start + 1}-{p.end}"
        print(f"{hit.rank}. score {hit.score:.3f} ({where})")
        print(textwrap.indent(textwrap.fill(p.text, 100), "   "))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FileNotFoundError as error:  # a setup step was skipped; the message says which one
        sys.exit(f"error: {error}")
