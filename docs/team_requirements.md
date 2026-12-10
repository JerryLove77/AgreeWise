# AgreeWise · How the team assembled this repository

CS410 Fall 2026 course project. Team: Bochun Yuan (bochuny2, coordinator), Jianrui Zhang
(jerry12), Liwei Liu (liweil4). Due **Thu 2026-12-10 23:59 CST**; no late submissions.

**Why this repository.** The course requires the final code in a public repository, and every
member must have made sufficient effort. Our earlier repository had several versions of the same
parts, and whichever version became `main` would have been credited to one person. Here each
member commits the part they own, from their own GitHub account.

**How it was assembled.** One combined build was first verified to run (the integration
branch of the earlier repository). Each member then committed the files §1 assigns to them, from
their own account, to `main` of this repository. The final check in §3 was run on `main`.

## 1. Who owns which file

| Owner | Part | Files |
|---|---|---|
| **Jianrui Zhang** | Phases 1–2: data loading, passages, inverted index, BM25 | `src/agreewise/core/{__init__,config,loader,passages,index,bm25}.py`; `src/agreewise/{data,segment,index,text,lexical,splits}.py`; `scripts/{download_privacyqa,build_corpus,tune_lexical,validate_lexical}.py`; `tests/core/{__init__,test_core_data,test_core_bm25}.py`; `tests/{test_data_corpus,test_segment_index,test_text,test_lexical,test_splits}.py`; `results/lexical_{params,results,validation}.json`; `.gitignore`; this file |
| **Liwei Liu** | Phase 3: dense retrieval, RRF hybrid, "not found" threshold | `src/agreewise/core/{encoder,retriever,threshold}.py`; `src/agreewise/{dense,hybrid,answerability}.py`; `scripts/{embed_corpus,tune_hybrid}.py`; `tests/core/{test_core_dense,test_core_threshold}.py`; `tests/{test_dense,test_hybrid_answerability}.py`; `results/phase3_{params,results}.json` |
| **Bochun Yuan** | Phases 4–5: corpus storage, evaluation, statistics, pipeline, app; documentation | `src/agreewise/{__init__,corpus,evaluation,metrics,stats,analysis,highlight,pipeline}.py`; `app.py`; `.streamlit/config.toml`; `scripts/{evaluate,search}.py`; `tests/{__init__,fixtures,test_metrics,test_phase4,test_app,test_real_data}.py`; `results/{evaluation.json,evaluation.md,failure_cases.md}`; `README.md`; `docs/{proposal,progress_report,tutorial_video_script}.md`; `docs/app_screenshot.jpg`; `requirements.txt`; `requirements-lock.txt`; `pyproject.toml` |

The three parts import each other, so the repository runs only when all three are in. The
parts touch different files, so members can commit in parallel, in any order, without conflicts.

## 2. Requirements

**R1 · Layout.** Everything importable lives under `src/agreewise/`. Each member's core
algorithms are in `src/agreewise/core/`; the rest of the package calls them only through the
facade modules (`data`, `segment`, `index`, `lexical`, `dense`, `hybrid`, `answerability`).

**R2 · Interfaces:**

| Facade (owner) | Provides | Delegates to |
|---|---|---|
| `data.py` (Jianrui) | `Policy(doc_id, app_id, split, sentences)`, `Question(query_id, doc_id, split, text, relevant)`, `load_split(path, split)`, `load_opp_categories(path)`, `load_privacyqa(raw_dir)`; policies and questions in file order | `core.loader.load_split` |
| `segment.py` (Jianrui) | `Passage(passage_id, doc_id, start, end, text)`, `make_passages(policy, granularity, paragraph_size=3)`, `relevant_passage_indices(passages, relevant)` | `core.passages` |
| `index.py` (Jianrui) | `InvertedIndex(tokenized_documents)` with `core`, `postings()`, `term_counts()`, `doc_freq()`, `term_freq()`, `vocabulary`, `num_docs`, `avg_doc_length`, `doc_lengths` | `core.index.build_index` |
| `lexical.py` (Jianrui) | `BM25Params`, `PRFParams`, `idf`, `bm25_scores`, `rank`, `rank_matched`, `expand_query`, `LexicalRetriever`, `save/load_lexical_params` | `core.bm25.BM25` |
| `dense.py` (Liwei) | `MODELS`, `DEFAULT_MODEL = "multi-qa-MiniLM"`, `Encoder(model, device="cpu")` returning unit-length float32 rows, `EmbeddingStore`, `DenseRetriever` | `core.encoder.Encoder` |
| `hybrid.py` (Liwei) | `rrf_scores(rankings, k=60)`, `HybridRetriever` | `core.retriever.rrf_fuse` |
| `answerability.py` (Liwei) | `top_score`, `predict_not_found`, `is_borderline`, `format_signal_and_threshold`, `OBJECTIVES`, `tune_threshold(signals, unanswerable, objective)` | `core.threshold.tune_threshold` for `f1` and `macro_f1` |

**R3 · Shared conventions** (changing any of them changes every result): one tokenizer,
`agreewise.text.tokenize`, everywhere (it keeps "out", "off", "under"); a paragraph is 3
consecutive sentences; BM25 idf = ln(1 + (N − df + 0.5) / (df + 0.5)); relevance rules "any" and
"majority" (strict majority of the annotators who judged); unit-length dense vectors, default
model `multi-qa-MiniLM` on CPU; RRF k and thresholds tuned on train (thresholds by macro-F1); the
test split is never used for tuning.

**R4 · Quality.** Every file has a module docstring; no dead code, debugging prints, absolute
paths (`/Users/...`), secrets or data files (`data/` is git-ignored).

**R5 · Commits.** Commit only your own files, from your own GitHub account, with clear messages
(one or two commits per member is enough). Push to `main` directly. If you use a pull request,
merge it with **"Create a merge commit"**, never "Squash", which credits only the person who merges.

**R6 · Documentation** (Bochun). The README says how to install and run, how it is implemented,
**who wrote which part** (the table in §1), and has an **AI usage** section: which tools were used,
for which parts, and that the team reviewed and ran everything (TA answer, Campuswire #510; no
logs needed). The loader uses pandas, so remove "Phases 1–2 use only the standard library", add
`pandas` and `pytest` to `requirements.txt`, update the clone URL to this repository, and remove
the "Reference implementation and cross-check" section.

## 3. Final check

Run on a fresh clone of `main` on 2026-12-10 (Python 3.11.16, versions in `requirements-lock.txt`):

- `python -m unittest discover -s tests -t .` → 104 tests OK; `python -m pytest tests/core` → 32 passed
- full pipeline (`build_corpus → tune_lexical → validate_lexical → embed_corpus → tune_hybrid → evaluate`,
  about 3 minutes): every file in `results/` came out identical to the committed one
- the tutorial's close-call example: Fiverr, "Will you share my location with advertisers?", Hybrid →
  "No relevant clause found", close call, 0.47591 < 0.47592
- the Streamlit app starts and answers its health check
