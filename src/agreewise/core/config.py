"""Settings of the core components (data, BM25, dense retrieval, fusion, threshold).

Merged from the settings files of the Phase 1-2 code (Jianrui Zhang) and the Phase 3 code
(Liwei Liu). Paths are relative to the repository root.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # the repository root
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "privacyqa"  # PrivacyQA files, fetched by scripts/download_privacyqa.py
CACHE_DIR = DATA_DIR / "cache"  # optional on-disk cache of the dense encoder; safe to delete
EMBEDDING_CACHE_DIR = CACHE_DIR / "embeddings"

TRAIN_FILE = RAW_DIR / "policy_train_data.csv"  # tab-separated despite the extension
TEST_FILE = RAW_DIR / "policy_test_data.csv"

# PrivacyQA has no paragraph breaks, so a "paragraph" is a fixed window of
# consecutive sentences.
PARAGRAPH_WINDOW = 3

# How test annotations become relevance labels: "majority" or "any".
# Train questions have a single annotator, so this only affects test.
RELEVANCE_DEFINITION = "majority"

# Phase 3. Pretrained sentence-embedding models; the pipeline chooses which one to use.
DENSE_MODELS = (
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    "sentence-transformers/all-MiniLM-L6-v2",
)
DEFAULT_DENSE_MODEL = DENSE_MODELS[0]
RRF_K = 60  # the usual default; scripts/tune_hybrid.py tunes it on train
