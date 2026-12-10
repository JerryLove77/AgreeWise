"""Sentence-embedding encoder with a disk cache for passages.

Embeddings are L2-normalized, so the dot product of a query and a passage
embedding is their cosine similarity.
"""

import hashlib
from pathlib import Path

import numpy as np

from . import config


def _normalize(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class Encoder:
    """Encode passages and queries with one pretrained model.

    `model` is anything with a sentence-transformers style
    `encode(list_of_texts) -> array`; by default the named model is loaded
    on first use, so creating an Encoder is cheap.
    """

    def __init__(
        self,
        model_name=config.DEFAULT_DENSE_MODEL,
        model=None,
        cache_dir=config.EMBEDDING_CACHE_DIR,
        batch_size=64,
    ):
        self.model_name = model_name
        self._model = model
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.batch_size = batch_size
        self._passage_cache = {}  # key -> matrix, so repeated policies skip the disk
        self._query_cache = {}  # text -> vector

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts):
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return _normalize(
            self.model.encode(list(texts), batch_size=self.batch_size, show_progress_bar=False)
        )

    def _cache_key(self, texts):
        digest = hashlib.sha256(self.model_name.encode())
        for text in texts:
            digest.update(b"\0" + text.encode())
        return digest.hexdigest()

    def encode_passages(self, texts):
        """Return an (n, dim) matrix, cached on disk by model and exact texts."""
        texts = list(texts)
        key = self._cache_key(texts)
        if key in self._passage_cache:
            return self._passage_cache[key]
        path = self.cache_dir / f"{key}.npy" if self.cache_dir is not None else None
        if path is not None and path.exists():
            matrix = np.load(path)
        else:
            matrix = self._encode(texts)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, matrix)
        self._passage_cache[key] = matrix
        return matrix

    def encode_query(self, text):
        if text not in self._query_cache:
            self._query_cache[text] = self._encode([text])[0]
        return self._query_cache[text]

    def encode_queries(self, texts):
        """Batch-encode queries into the in-memory cache (faster than one by one)."""
        new = sorted({t for t in texts if t not in self._query_cache})
        if new:
            for text, vector in zip(new, self._encode(new)):
                self._query_cache[text] = vector
