"""Phase 3: encode every passage and question with the sentence-embedding models.

Writes data/embeddings/<model>/ (meta.json, passages_sentence.npy, passages_paragraph.npy,
questions.npy) for each model in agreewise.dense.MODELS. Needs the packages in
requirements.txt; the first run downloads each model (about 90 MB) from Hugging Face.

Usage:
    python scripts/embed_corpus.py                      # all models
    python scripts/embed_corpus.py --model all-MiniLM   # one model
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agreewise.corpus import Corpus  # noqa: E402
from agreewise.dense import MODELS, EmbeddingStore, Encoder  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS), action="append",
                        help="model to encode with (repeatable; default: all)")
    parser.add_argument("--processed", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "embeddings")
    args = parser.parse_args(argv)

    corpus = Corpus.load(args.processed)
    for key in args.model or list(MODELS):
        start = time.time()
        store = EmbeddingStore.build(corpus, Encoder(key))
        store.save(args.out / key, corpus)
        n_passages = sum(len(corpus.passages(d, g)) for d in corpus.policies for g in ("sentence", "paragraph"))
        print(f"{key} ({MODELS[key]}): {n_passages} passages and {len({q.text for q in corpus.questions})} "
              f"distinct questions in {time.time() - start:.0f}s -> {args.out / key}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FileNotFoundError as error:  # a setup step was skipped; the message says which one
        sys.exit(f"error: {error}")
