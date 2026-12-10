"""The processed AgreeWise corpus: policies, questions, passages and per-policy indexes.

Build it once from the raw PrivacyQA files with scripts/build_corpus.py, which writes
data/processed/. Every later phase (BM25, dense retrieval, evaluation, the Streamlit
app) then loads it with Corpus.load() instead of re-parsing the 85 MB raw files.

Passages and indexes are not stored on disk: they are cheap to rebuild (milliseconds
per policy) and are created on first use, so changing the tokenizer or paragraph
size never leaves a stale file behind.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Iterable, Iterator

from .data import SPLITS, Policy, Question, load_privacyqa
from .index import InvertedIndex
from .segment import DEFAULT_PARAGRAPH_SIZE, Passage, make_passages, relevant_passage_indices
from .text import tokenize

FORMAT_VERSION = 1


class Corpus:
    """The PrivacyQA policies and questions, with passages and inverted indexes built on demand.

    Passages and indexes are built the first time they are asked for and cached per (policy,
    granularity). from_raw() reads the downloaded CSV files; save() and load() use
    data/processed/, which scripts/build_corpus.py writes.
    """

    def __init__(
        self,
        policies: dict[str, Policy],
        questions: list[Question],
        paragraph_size: int = DEFAULT_PARAGRAPH_SIZE,
        tokenizer: Callable[[str], list[str]] = tokenize,
    ):
        unknown = {q.doc_id for q in questions} - policies.keys()
        if unknown:
            raise ValueError(f"questions refer to unknown policies: {sorted(unknown)}")
        self.policies = policies
        self.questions = questions
        self.paragraph_size = paragraph_size
        self.tokenizer = tokenizer
        self._passages: dict[tuple[str, str], list[Passage]] = {}
        self._indexes: dict[tuple[str, str], InvertedIndex] = {}

    # -- building and persistence ------------------------------------------------

    @classmethod
    def from_raw(cls, raw_dir: Path, **kwargs) -> "Corpus":
        policies, questions = load_privacyqa(Path(raw_dir))
        return cls(policies, questions, **kwargs)

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(out_dir / "policies.jsonl", (asdict(p) for p in self.policies.values()))
        _write_jsonl(out_dir / "questions.jsonl", (asdict(q) for q in self.questions))
        meta = {"format_version": FORMAT_VERSION, "source": "PrivacyQA (Ravichander et al., EMNLP 2019)"}
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, processed_dir: Path, **kwargs) -> "Corpus":
        processed_dir = Path(processed_dir)
        meta_path = processed_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} not found; run scripts/build_corpus.py first")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{processed_dir} was built by another version; rerun scripts/build_corpus.py")
        policies = {d["doc_id"]: Policy(**d) for d in _read_jsonl(processed_dir / "policies.jsonl")}
        questions = [Question(**d) for d in _read_jsonl(processed_dir / "questions.jsonl")]
        return cls(policies, questions, **kwargs)

    # -- access --------------------------------------------------------------------

    def policies_in(self, split: str) -> list[Policy]:
        _check_split(split)
        return [p for p in self.policies.values() if p.split == split]

    def questions_in(self, split: str) -> list[Question]:
        _check_split(split)
        return [q for q in self.questions if q.split == split]

    def passages(self, doc_id: str, granularity: str = "sentence") -> list[Passage]:
        """The policy's passages in document order: sentences, or windows of paragraph_size sentences."""
        key = (doc_id, granularity)
        if key not in self._passages:
            self._passages[key] = make_passages(self.policies[doc_id], granularity, self.paragraph_size)
        return self._passages[key]

    def index(self, doc_id: str, granularity: str = "sentence") -> InvertedIndex:
        """Inverted index whose document ids are positions in passages(doc_id, granularity)."""
        key = (doc_id, granularity)
        if key not in self._indexes:
            passages = self.passages(doc_id, granularity)
            self._indexes[key] = InvertedIndex([self.tokenizer(p.text) for p in passages])
        return self._indexes[key]

    def relevant_passages(self, question: Question, granularity: str = "sentence", rule: str = "any") -> list[int]:
        """Positions in passages(question.doc_id, granularity) that are relevant to question."""
        passages = self.passages(question.doc_id, granularity)
        return relevant_passage_indices(passages, question.relevant_sentences(rule))


def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")


def _write_jsonl(path: Path, records: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
