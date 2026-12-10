"""Assemble the tuned AgreeWise system: retrievers, parameters and the "not found" decision.

Used by scripts/search.py and the Streamlit app (Phase 5):

    system = AgreeWise(project_root, granularity="sentence")
    answer = system.ask(doc_id, "Do you sell my data?", method="hybrid", top=5)
    answer.not_found, [(hit.rank, hit.score, hit.passage.text) for hit in answer.hits]

Parameters come from results/lexical_params.json (scripts/tune_lexical.py) and
results/phase3_params.json (scripts/tune_hybrid.py); defaults are used when a file is
missing, and then there is no "not found" threshold. The PrivacyQA loader uses pandas.
The "dense" and "hybrid" methods also use sentence-transformers to encode passages and queries.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .answerability import is_borderline, predict_not_found, top_score
from .corpus import Corpus
from .lexical import BM25Params, LexicalRetriever, PRFParams, load_lexical_params, rank, rank_matched
from .segment import Passage

METHODS = ("bm25", "prf", "dense", "hybrid")
METHOD_NAMES = {"bm25": "BM25", "prf": "BM25+PRF", "dense": "Dense", "hybrid": "Hybrid (RRF)"}
COSINE_SIGNAL_METHODS = ("dense", "hybrid")  # their "not found" signal is the top cosine similarity
LEXICAL_METHODS = ("bm25", "prf")  # scores are 0 for passages sharing no term with the question


@dataclass
class Hit:
    """One ranked passage of an Answer; rank counts from 1."""

    rank: int
    score: float
    passage: Passage


@dataclass
class Answer:
    """The result of AgreeWise.ask(): the ranked passages and the "not found" decision."""

    method: str
    hits: list[Hit]
    not_found: bool  # True: "No relevant clause found"
    signal: float  # the answerability signal (best passage score of the deciding retriever)
    threshold: Optional[float]  # None when no tuned threshold is available
    borderline: bool = False  # a close call: dense/hybrid signal near the threshold (see answerability.py)


def default_phase3_params() -> dict:
    """Settings used when results/phase3_params.json is missing; they have no "not found" thresholds."""
    return {"dense_model": "multi-qa-MiniLM", "hybrid": {"lexical": "bm25", "k": 60}, "thresholds": {}}


def save_phase3_params(path: Path, params: dict) -> None:
    """Write the Phase 3 settings of each granularity (dense model, fusion, thresholds)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")


def load_phase3_params(path: Path) -> dict:
    """Read the settings written by save_phase3_params (results/phase3_params.json)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


class AgreeWise:
    """The tuned system, as used by the app and scripts/search.py.

    Loads the processed corpus and the tuned parameters in results/, builds each retrieval method
    (bm25, prf, dense, hybrid) the first time it is used, and answers a question about one policy
    with ask().
    """

    def __init__(self, project_root: Path, granularity: str = "sentence", corpus: Optional[Corpus] = None):
        self.root = Path(project_root)
        self.granularity = granularity
        self.corpus = corpus if corpus is not None else Corpus.load(self.root / "data" / "processed")

        lexical_file = self.root / "results" / "lexical_params.json"
        self.bm25_params, self.prf_params = (
            load_lexical_params(lexical_file)[granularity] if lexical_file.exists() else (BM25Params(), PRFParams())
        )
        phase3_file = self.root / "results" / "phase3_params.json"
        self.phase3 = load_phase3_params(phase3_file)[granularity] if phase3_file.exists() else default_phase3_params()
        self.tuned = lexical_file.exists() and phase3_file.exists()
        self._retrievers: dict[str, object] = {}

    def retriever(self, method: str):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if method not in self._retrievers:
            self._retrievers[method] = self._build(method)
        return self._retrievers[method]

    def _build(self, method: str):
        if method == "bm25":
            return LexicalRetriever(self.corpus, self.granularity, self.bm25_params)
        if method == "prf":
            return LexicalRetriever(self.corpus, self.granularity, self.bm25_params, self.prf_params)
        if method == "dense":
            from .dense import DenseRetriever, Encoder, EmbeddingStore

            model = self.phase3["dense_model"]
            store_dir = self.root / "data" / "embeddings" / model
            store = EmbeddingStore.load(store_dir, self.corpus) if (store_dir / "meta.json").exists() else None
            # Name the tuned model explicitly: without stored embeddings (scripts/embed_corpus.py not
            # run), DenseRetriever would otherwise fall back to dense.DEFAULT_MODEL.
            return DenseRetriever(self.corpus, self.granularity, store, encoder=Encoder(model))
        from .hybrid import HybridRetriever

        dense = self.retriever("dense")
        lexical = self.retriever(self.phase3["hybrid"]["lexical"])
        return HybridRetriever([lexical, dense], self.phase3["hybrid"]["k"], answerability_source=dense)

    def ask(self, doc_id: str, question: str, method: str = "hybrid", top: int = 5) -> Answer:
        retriever = self.retriever(method)
        scores = retriever.score(doc_id, question)
        passages = self.corpus.passages(doc_id, self.granularity)
        # A zero BM25 score means the passage shares no term with the question: such passages
        # would only be listed in document order, so they are not returned as hits.
        ranked = rank_matched(scores) if method in LEXICAL_METHODS else rank(scores)
        hits = [Hit(i, scores[d], passages[d]) for i, d in enumerate(ranked[:top], start=1)]
        signal = top_score(retriever, doc_id, question)
        threshold = self.phase3["thresholds"].get(method)
        not_found = threshold is not None and predict_not_found(signal, threshold)
        borderline = threshold is not None and method in COSINE_SIGNAL_METHODS and is_borderline(signal, threshold)
        return Answer(method, hits, not_found, signal, threshold, borderline)
