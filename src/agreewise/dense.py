"""Phase 3: dense retrieval with pretrained sentence embeddings.

A sentence-transformers model maps every passage and every question to a unit-length
vector; a passage's score is its cosine similarity (dot product) with the question.
Retrieval is scoped to one policy, like BM25.

Two pretrained models are compared:
- multi-qa-MiniLM: sentence-transformers/multi-qa-MiniLM-L6-cos-v1, trained on
  question-answer pairs, which matches our question -> answer passage task;
- all-MiniLM: sentence-transformers/all-MiniLM-L6-v2, a general-purpose sentence model.

Encoding all passages takes a few seconds on a laptop CPU, but evaluation and the app would
repeat it, so scripts/embed_corpus.py stores the vectors in data/embeddings/<model>/ and
DenseRetriever loads them. Questions that are not in the store (for example, typed into the
app) are encoded on the fly.

This module needs numpy and sentence-transformers (see requirements.txt). The rest of the
package does not, so Phases 1-2 still run on a plain Python installation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .core.encoder import Encoder as _CoreEncoder
from .corpus import Corpus
from .lexical import rank
from .segment import GRANULARITIES

MODELS = {
    "multi-qa-MiniLM": "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    "all-MiniLM": "sentence-transformers/all-MiniLM-L6-v2",
}
DEFAULT_MODEL = "multi-qa-MiniLM"
FORMAT_VERSION = 1

# Loaded models, shared by every Encoder in the process (loading one takes several seconds).
_LOADED_MODELS: dict[tuple[str, str], object] = {}


class Encoder:
    """Returns unit-length float32 rows for a list of texts.

    The encoding is done by core.encoder.Encoder; this class picks the model by its short
    name, pins it to the CPU, and shares a loaded model across instances.
    """

    def __init__(self, model: str = DEFAULT_MODEL, device: str = "cpu", batch_size: int = 64):
        self.model_key = model
        self.model_name = MODELS.get(model, model)
        self.device = device
        self.batch_size = batch_size
        self._core: Optional[_CoreEncoder] = None

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._core is None:
            key = (self.model_name, self.device)
            if key not in _LOADED_MODELS:
                from sentence_transformers import SentenceTransformer

                _LOADED_MODELS[key] = SentenceTransformer(self.model_name, device=self.device)
            # cache_dir=None: vectors are stored by EmbeddingStore (scripts/embed_corpus.py) instead.
            self._core = _CoreEncoder(self.model_name, model=_LOADED_MODELS[key], cache_dir=None,
                                      batch_size=self.batch_size)
        return np.asarray(self._core.encode_passages(list(texts)), dtype=np.float32)


def _fingerprint(corpus: Corpus, granularity: str) -> str:
    """Hash of every passage text in corpus order, to detect embeddings of an older corpus."""
    h = hashlib.sha256()
    for doc_id in corpus.policies:
        for p in corpus.passages(doc_id, granularity):
            h.update(p.passage_id.encode("utf-8") + b"\x00" + p.text.encode("utf-8") + b"\x01")
    return h.hexdigest()


class EmbeddingStore:
    """Precomputed passage and question vectors of one model."""

    def __init__(self, model: str, passages: dict[tuple[str, str], np.ndarray], questions: dict[str, np.ndarray]):
        self.model = model  # key in MODELS, or a model name
        self._passages = passages
        self._questions = questions

    @classmethod
    def build(cls, corpus: Corpus, encoder: Encoder, granularities: Sequence[str] = GRANULARITIES) -> "EmbeddingStore":
        passages: dict[tuple[str, str], np.ndarray] = {}
        for g in granularities:
            doc_ids = list(corpus.policies)
            texts = [p.text for d in doc_ids for p in corpus.passages(d, g)]
            matrix = encoder.encode(texts)
            start = 0
            for d in doc_ids:
                n = len(corpus.passages(d, g))
                passages[(d, g)] = matrix[start:start + n]
                start += n
        question_texts = sorted({q.text for q in corpus.questions})
        question_matrix = encoder.encode(question_texts)
        return cls(encoder.model_key, passages, dict(zip(question_texts, question_matrix)))

    def save(self, out_dir: Path, corpus: Corpus) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta: dict = {"format_version": FORMAT_VERSION, "model": self.model, "granularities": {}}
        for g in sorted({g for _, g in self._passages}):
            doc_ids = list(corpus.policies)
            np.save(out_dir / f"passages_{g}.npy", np.concatenate([self._passages[(d, g)] for d in doc_ids]))
            meta["granularities"][g] = {
                "doc_ids": doc_ids,
                "counts": [len(self._passages[(d, g)]) for d in doc_ids],
                "fingerprint": _fingerprint(corpus, g),
            }
        texts = list(self._questions)
        np.save(out_dir / "questions.npy", np.stack([self._questions[t] for t in texts]))
        meta["questions"] = texts
        (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, store_dir: Path, corpus: Corpus) -> "EmbeddingStore":
        store_dir = Path(store_dir)
        meta_path = store_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} not found; run scripts/embed_corpus.py first")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{store_dir} was built by another version; rerun scripts/embed_corpus.py")
        passages: dict[tuple[str, str], np.ndarray] = {}
        for g, info in meta["granularities"].items():
            if info["fingerprint"] != _fingerprint(corpus, g):
                raise ValueError(f"{store_dir}: {g} passages changed since embedding; rerun scripts/embed_corpus.py")
            matrix = np.load(store_dir / f"passages_{g}.npy", allow_pickle=False)
            start = 0
            for d, n in zip(info["doc_ids"], info["counts"]):
                passages[(d, g)] = matrix[start:start + n]
                start += n
        question_matrix = np.load(store_dir / "questions.npy", allow_pickle=False)
        return cls(meta["model"], passages, dict(zip(meta["questions"], question_matrix)))

    def passage_vectors(self, doc_id: str, granularity: str) -> Optional[np.ndarray]:
        return self._passages.get((doc_id, granularity))

    def question_vector(self, text: str) -> Optional[np.ndarray]:
        return self._questions.get(text)


class DenseRetriever:
    """Cosine similarity between the question and every passage of one policy."""

    name = "Dense"

    def __init__(
        self,
        corpus: Corpus,
        granularity: str = "sentence",
        store: Optional[EmbeddingStore] = None,
        encoder: Optional[Encoder] = None,
    ):
        self.corpus = corpus
        self.granularity = granularity
        self.store = store
        # Only used for passages or questions missing from the store; loads the model lazily.
        self.encoder = encoder if encoder is not None else Encoder(store.model if store else DEFAULT_MODEL)
        self._passage_cache: dict[str, np.ndarray] = {}
        self._question_cache: dict[str, np.ndarray] = {}

    def passage_vectors(self, doc_id: str) -> np.ndarray:
        if self.store is not None:
            vectors = self.store.passage_vectors(doc_id, self.granularity)
            if vectors is not None:
                return vectors
        if doc_id not in self._passage_cache:
            texts = [p.text for p in self.corpus.passages(doc_id, self.granularity)]
            self._passage_cache[doc_id] = self.encoder.encode(texts)
        return self._passage_cache[doc_id]

    def question_vector(self, question: str) -> np.ndarray:
        if self.store is not None:
            vector = self.store.question_vector(question)
            if vector is not None:
                return vector
        if question not in self._question_cache:
            self._question_cache[question] = self.encoder.encode([question])[0]
        return self._question_cache[question]

    def score(self, doc_id: str, question: str) -> list[float]:
        passages = self.passage_vectors(doc_id)
        if len(passages) == 0:
            return []
        query = self.question_vector(question)
        if query.shape[0] != passages.shape[1]:
            raise ValueError(f"question vector has {query.shape[0]} dimensions but passage vectors have "
                             f"{passages.shape[1]}: the store and the encoder use a different model")
        # numpy with Apple's Accelerate BLAS can raise spurious floating-point warnings in matmul
        # ("divide by zero") although the result is correct; silence them, but check the result.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            scores = passages @ query
        if not np.isfinite(scores).all():
            raise FloatingPointError("non-finite similarity scores")
        return scores.astype(float).tolist()

    def rank(self, doc_id: str, question: str) -> list[int]:
        return rank(self.score(doc_id, question))
