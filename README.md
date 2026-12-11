# AgreeWise: Answering Plain-Language Questions over Privacy Policies

CS 410 (Text Information Systems), Fall 2026 course project.
Team: Bochun Yuan (bochuny2, coordinator), Jianrui Zhang (jerry12), Liwei Liu (liweil4).

Users ask questions about privacy policies in everyday language ("Will this app share my
location with advertisers?"), while policies use legal wording ("we may disclose geolocation
data to our marketing partners"). AgreeWise retrieves the policy passages that answer a
question, compares lexical, query-expansion, dense and hybrid retrieval on the PrivacyQA
benchmark, and says "No relevant clause found" when the policy does not answer the question.

![The AgreeWise web app: the question "is my data anonymized?" asked of the 23andMe policy with
Hybrid search. AgreeWise answers "Relevant clauses found" and ranks first a sentence that experts
labeled relevant.](docs/app_screenshot.jpg)

## Contents

- **Using AgreeWise:** [Quick start](#quick-start) · [Using the app](#using-the-app) ·
  [How it works](#how-it-works) · [Using the code as a library](#using-the-code-as-a-library)
- **Implementation:** [Repository layout](#repository-layout) · [Data](#data-privacyqa) ·
  [Phase 1: passages and indexing](#implementation-phase-1) ·
  [Phase 2: BM25 and PRF](#implementation-phase-2-bm25-and-pseudo-relevance-feedback) ·
  [Phase 3: dense, hybrid and "not found"](#implementation-phase-3-dense-retrieval-hybrid-and-not-found) ·
  [Phase 4: evaluation and error analysis](#phase-4-final-evaluation-and-error-analysis)
- **Project:** [Results at a glance](#results-at-a-glance) · [Status](#status) ·
  [Team contributions](#team-contributions) · [AI usage](#ai-usage) · [References](#references)

## Results at a glance

On the 400 PrivacyQA test questions (8 policies that were never used for tuning; a sentence counts
as relevant when more than half of the experts who annotated the question marked it):

| nDCG@10 | BM25 | BM25+PRF | Dense | Hybrid (RRF) |
|---|---|---|---|---|
| Sentence passages | 0.248 | 0.258 | 0.305 | **0.310** |
| Paragraph passages | 0.389 | 0.393 | 0.422 | **0.442** |

- Hybrid ranks significantly better than BM25 in every setting (paired randomization test,
  Holm-corrected, p ≤ 0.003), but never significantly better than dense retrieval alone.
- Hybrid's decision between "Relevant clauses found" and "No relevant clause found" is right for
  73% (sentence passages) and 76% (paragraph passages) of the test questions. On the unanswerable
  questions its F1 is 0.63, against 0.49 for always answering "not found".
- Details, confidence intervals and the other relevance rule: [Phase 4](#phase-4-final-evaluation-and-error-analysis)
  and [`results/evaluation.md`](results/evaluation.md).

## Status

| Phase | Content | Status |
|---|---|---|
| 1 | Data preparation and indexing | **Done** |
| 2 | BM25 baseline and pseudo-relevance feedback, tuned on train | **Done** |
| 3 | Dense retrieval, RRF hybrid, answerability ("not found") threshold | **Done** |
| 4 | Evaluation with significance tests, "not found" objectives, error analysis | **Done** |
| 5 | Streamlit web app, command-line search, documentation | **Done** |

The [tutorial script](docs/tutorial_video_script.md) walks through a search, the ranked passages
and a close call at the answerability threshold.

Project documents: [proposal](docs/proposal.md) (October 2026) and
[progress report](docs/progress_report.md) (November 22, 2026), as written at the time.

## Quick start

The team verified the combined implementation on Python 3.11.16. Use a virtual environment
and install the dependencies for the pandas dataset loader, retrieval models, Streamlit app
and test suites.
Setup takes a few minutes and about 1.7 GB of disk: about 1.4 GB of packages (mostly PyTorch),
110 MB of data, and two 90 MB language models (the app uses one), downloaded from Hugging Face
the first time they are used.

```bash
git clone https://github.com/JerryLove77/AgreeWise.git
cd AgreeWise
python3 -m venv .venv                      # Windows: py -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

On Linux, `pip` installs the GPU build of PyTorch by default, with several GB of CUDA libraries.
The CPU build is enough and much smaller: run
`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu` before installing
the requirements.

Then run the pipeline, in the project folder with the environment activated:

```bash
python scripts/download_privacyqa.py        # ~85 MB into data/raw/privacyqa/, checksums verified
python scripts/build_corpus.py              # validate, write data/processed/, print statistics
python scripts/tune_lexical.py              # Phase 2: tune BM25 / PRF on train, evaluate on test (~30 s)
python scripts/validate_lexical.py          # Phase 2 checks: held-out validation, ranking convention (~1 min)
python scripts/embed_corpus.py              # Phase 3: encode passages and questions (~30 s; downloads 2 x 90 MB models once)
python scripts/tune_hybrid.py               # Phase 3: tune hybrid and "not found" thresholds (macro-F1), evaluate (~5 s)
python scripts/evaluate.py                  # Phase 4: final evaluation, significance tests, error analysis (~2 s)
python -m unittest discover -s tests -t .   # 104 unittest cases with the data available
python -m pytest tests/core                 # 32 pytest cases for the core algorithms
```

The app tests print harmless "missing ScriptRunContext" warnings from Streamlit.

Running the pipeline rewrites the tracked files in `results/`. In the team's verification
run on Python 3.11.16, the three `lexical_*.json` files matched the recorded results exactly.
The dense, hybrid and final evaluation figures agreed within 0.001. To compare your run with
the committed results, use `git diff -- results/`.

`build_corpus.py` options: `--paragraph-size N` (sentences per paragraph-level passage,
default 3), `--raw DIR`, `--out DIR`. After changing the paragraph size, rerun every later step.

Search a policy from the command line (uses the tuned parameters in `results/`):

```bash
python scripts/search.py --list
python scripts/search.py --policy 23andme "Will you share my genetic data with insurance companies?"
python scripts/search.py --policy fiverr --method bm25 --granularity paragraph --top 3 "can I delete my account"
```

`--method` is `hybrid` (default), `dense`, `prf` or `bm25`. Lexical searches use pandas but
do not load an embedding model. The tool prints the "not found" decision (flagging close
calls, as the app does) and the top passages. Loading a model may print a harmless warning about
unauthenticated requests to the Hugging Face Hub (no account or token is needed) and, with the
macOS system Python, a harmless `NotOpenSSLWarning` from urllib3.

Start the web app, from the project folder:

```bash
python -m streamlit run app.py
```

It opens in the browser at <http://localhost:8501> (if that port is busy, Streamlit takes the next
one and prints the address). The first start takes about 10 seconds while the language model
loads, longer the very first time, when the model is downloaded. Stop the app with Ctrl+C in the
terminal.

**Shortest path to a running app** (for example, to test it): `results/` already contains the
tuned parameters, so after installing the requirements you only need

```bash
python scripts/download_privacyqa.py
python scripts/build_corpus.py
python -m streamlit run app.py
```

Without `scripts/embed_corpus.py`, the app encodes each policy's passages the first time it is
searched (under a second per policy), with the same results.

## Using the app

1. **Choose a privacy policy** from the 35 mobile apps in PrivacyQA (for example 23andMe, Fiverr,
   Groupon or Viber).
2. **Ask a question** in plain language, or pick one of the dataset's example questions for that
   app. Press Enter to search.
3. **Read the verdict.** A green box ("Relevant clauses found") or a yellow one ("No relevant
   clause found") tells you whether the policy seems to address the question. "How was this
   decided?" shows the score behind the decision and the threshold it was compared with. With
   Hybrid or Dense search, a "Close call" note appears when the score is within 5% of the
   threshold: on the training questions, such decisions were right about 60% of the time,
   against about 70% for the others.
4. **Read the ranked passages.** Each shows its position in the policy and its score. Words that
   match your question (after stemming, so "sharing" matches "share") are highlighted. Dense and
   hybrid search can also find passages with different wording, which then have no highlights.
   "Surrounding text" shows the sentences before and after; "Read the full policy" shows
   everything.
5. **Check against the experts** (example questions only). With "Show expert annotations" on, the
   app says how many sentences PrivacyQA's experts marked relevant (majority vote), and marks
   retrieved passages that contain one with ⭐.

The sidebar on the left (click `>` at the top left if it is hidden) sets the **retrieval
method** (Hybrid by default, which has the highest nDCG@10 in our evaluation; Dense, BM25+PRF,
BM25), the **passage size** (single sentences by default, or windows of three sentences) and
how many passages to show.

Things to try: on 23andMe, "Will you share my genetic data with insurance companies?" (found;
the second result says it will not share genetic information without consent) and the example
"is my data anonymized?" (the top result says "de-identified … pseudonymized", with no word in
common except "data"). Switch that question to BM25 to see the vocabulary gap: BM25 answers "not
found" and ranks a link to the EU's data-protection authorities first. On Fiverr, "What is your
refund policy for gigs?" is not found (the privacy policy does not cover refunds), and "Will you
share my location with advertisers?" is a close call, right at the threshold.

Limitations: the found / not-found decision is wrong for about a quarter of the test questions
(accuracy 0.73–0.76 with Hybrid; see Phase 4); the policies
are the versions in PrivacyQA (published in 2019), not the apps' current policies; and only
English is supported.

## How it works

```
question ──┬─► tokenizer + Porter stemmer ─► BM25 over the policy's inverted index ─────┐
           │                                                                            ├─► Reciprocal Rank Fusion ─► ranked passages
           └─► sentence-embedding model ──► cosine similarity to stored passage vectors ┘
                                                    │
                                                    └─► best similarity < threshold? ─► "No relevant clause found"
```

Each policy is split into passages (sentences, or windows of three sentences). BM25 ranks them
by shared terms (with pseudo-relevance feedback for sentence passages, which tuning on train
chose); a sentence-embedding model (`all-MiniLM-L6-v2`) ranks them by meaning; the two
rankings are fused with RRF. Separately, the best cosine similarity decides whether the policy
answers the question at all. Every parameter (BM25's k1 and b, RRF's k, the threshold) was tuned
on PrivacyQA's training questions; the test questions were only used for the final evaluation.
The sections below describe each phase in detail.

## Repository layout

```
app.py                    the Streamlit web app (Phase 5)
.streamlit/config.toml    app settings (hides Streamlit's developer toolbar)
docs/
  app_screenshot.jpg      the screenshot at the top of this README
  proposal.md             project proposal
  progress_report.md      progress report (November 22, 2026)
  team_requirements.md    team responsibilities, interfaces and verification criteria
  tutorial_video_script.md  outline and script for the usage tutorial video
scripts/
  download_privacyqa.py   download the dataset at a pinned commit, verify SHA-256 (raw data is git-ignored)
  build_corpus.py         Phase 1 pipeline: raw files -> data/processed/ + statistics
  tune_lexical.py         Phase 2: tune BM25 and PRF on train, evaluate on test -> results/
  validate_lexical.py     Phase 2 checks: held-out validation of the tuned parameters; ranking convention
  embed_corpus.py         Phase 3: sentence embeddings of all passages and questions -> data/embeddings/
  tune_hybrid.py          Phase 3: choose model, tune RRF and "not found" thresholds, evaluate -> results/
  evaluate.py             Phase 4: final test evaluation -> results/evaluation.md, failure_cases.md
  search.py               command-line search of one policy
src/agreewise/
  core/                   dataset loading, passage construction, indexing, BM25, encoding, RRF and threshold algorithms
  data.py                 read and validate PrivacyQA; relevance rules; OPP-115 categories
  segment.py              sentence- and paragraph-level passages; passage relevance labels
  text.py                 tokenizer, stopwords, Porter stemmer
  index.py                inverted index (postings, document frequency, document lengths)
  corpus.py               the processed corpus: save/load, passages and indexes per policy
  lexical.py              BM25, pseudo-relevance feedback, LexicalRetriever
  splits.py               policy-level train/validation split (for validate_lexical.py)
  dense.py                sentence-embedding encoder, embedding store, DenseRetriever
  hybrid.py               Reciprocal Rank Fusion, HybridRetriever
  answerability.py        "not found" signal, threshold tuning, close calls
  pipeline.py             the assembled, tuned system (AgreeWise.ask), used by search.py and the app
  highlight.py            marks the words of a passage that match the question (for the app)
  metrics.py              MRR, nDCG@k, Recall@k; precision/recall/F1
  evaluation.py           evaluate a retriever over a split (ranking and "not found" metrics)
  stats.py                paired randomization test, bootstrap confidence intervals, Holm correction
  analysis.py             question groups for error analysis (lexical overlap, length, OPP-115); short policies
tests/                    unit tests on small synthetic files in the real format; test_real_data.py
                          checks the downloaded files (skipped until they exist)
tests/core/               pytest cases for the core components
results/                  tuned parameters and evaluation results (committed)
data/raw/, data/processed/, data/embeddings/   created by the scripts (git-ignored)
requirements.txt          minimum package versions; requirements-lock.txt pins one tested environment
pyproject.toml            optional `pip install -e .`; pytest settings
```

## Data: PrivacyQA

[PrivacyQA](https://github.com/AbhilashaRavichander/PrivacyQA_EMNLP) (Ravichander et al.,
EMNLP 2019, MIT license) has 1,750 questions about 35 mobile-app privacy policies. Each row of
the tab-separated files pairs one question with one policy sentence and a relevance label, and
every question is paired with every sentence of its policy. We use the official train/test split.

`download_privacyqa.py` fetches the files from a fixed upstream commit and checks each
file's SHA-256 checksum. The script downloads any missing or mismatched files. Pass `--force`
to download all four files again. `tests/test_real_data.py` checks the same checksums and
the statistics below. [Pinned PrivacyQA revision](https://github.com/AbhilashaRavichander/PrivacyQA_EMNLP/tree/5178ff3eaf61cbdaea03d85ff23b676b3fea451f).

Statistics printed by `build_corpus.py` (paragraph = 3 sentences):

| | Train | Test |
|---|---|---|
| Policies / questions | 27 / 1,350 | 8 / 400 |
| Sentences per policy (min / mean / max) | 16 / 137.2 / 427 | 25 / 155.4 / 334 |
| Annotators per question | 1 | 2–6 |
| Unanswerable, rule `any` | 425 (31.5%) | 34 (8.5%) |
| Unanswerable, rule `majority` | 425 (31.5%) | 128 (32.0%) |
| Relevant sentences per answerable question, `any` / `majority` | 7.72 / 7.72 | 16.98 / 4.70 |

## Implementation (Phase 1)

**Loading and validation (`data.py`).** The loader in `core/loader.py` uses pandas to read the
tab-separated train and test files, preserving quoted text and the literal annotation value
`None`. It orders sentences by the number at the end of `SentID` and checks the split, sentence
indices and consistency of the policy text across questions. The `data` module returns the
policies and questions in file order and attaches OPP-115 categories from the annotation files.

**Relevance rules.** Train has one annotator (`Label`). Test has up to six (`Ann1`–`Ann6`, where
`None` means the annotator did not judge that question). Every question stores two label sets:

- `any` counts a sentence as relevant when at least one annotator marked it relevant.
- `majority` counts a sentence as relevant when more than half of the annotators who judged it marked it relevant.

A question with no relevant sentence under a rule is unanswerable under that rule. The choice
matters a lot on test (8.5% vs 32.0% unanswerable). `majority` matches the train labels' rate
(31.5%), which is important because answerability thresholds are tuned on train. We therefore
use `majority` as the main rule (headline results, the "not found" evaluation and the app's
expert annotations) and report `any` alongside it in `results/evaluation.md`.

**Passages (`segment.py`).** Retrieval is scoped to one policy, as in PrivacyQA. `sentence`
passages are single sentences. PrivacyQA does not keep paragraph breaks, so `paragraph` passages
are non-overlapping windows of 3 consecutive sentences; all results use 3, and
`build_corpus.py --paragraph-size` changes it. We checked
heading-based splitting, but only about 3% of sentences look like headings and many of those are
list items. A passage is relevant if it contains a relevant sentence.

**Text processing (`text.py`).** Lowercase; `e-mail` becomes `email`; split on non-alphanumeric
characters; drop one-character tokens and standard English stopwords, except `out`, `off` and
`under`, which matter in questions like "how do I opt out" or "children under 13"; then apply the
Porter (1980) stemmer, implemented in the module and tested against the paper's examples. For
example, `sharing`/`shared` both become `share`, and `cookies`/`cookie` both become `cooki`.

**Inverted index (`index.py`).** One index per (policy, granularity). For each term it stores
`{passage position: term frequency}`, plus every passage's length and the average length:
everything BM25 needs. Policies are small (on average about 450 distinct terms per train policy
and 540 per test policy), so indexes are built in memory on first use rather than stored on disk.

**Corpus (`corpus.py`).** `Corpus.from_raw()` loads and validates the raw files;
`save()` writes `policies.jsonl`, `questions.jsonl` and `meta.json`; `Corpus.load()` reads them
back in about 10 ms. Passages and indexes are cached per (policy, granularity).

## Implementation (Phase 2): BM25 and pseudo-relevance feedback

**BM25 (`lexical.py`).** For a weighted query q, passage d scores
`sum_t q(t) * idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))`, with
`idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))` (Lucene's non-negative variant). N, df and
avgdl come from the policy's own index. Ties are broken by position in the policy.

**Pseudo-relevance feedback (Rocchio-style).** Run BM25; take the top `fb_docs` passages with a
positive score as relevant; weight each of their terms by `idf(t) * mean(tf(t,d) / |d|)`; keep
the best `fb_terms`; and mix them into the query as
`q'(t) = (1 - weight) * q(t) / max q + weight * w(t) / max w`. Then run BM25 again. With
`weight = 0`, or when no passage matches the question, this is plain BM25.

**Tuning (`scripts/tune_lexical.py`).** Grid search on the 925 answerable train questions,
maximising mean nDCG@10: first `k1` × `b` (9 × 5), then, with the best BM25,
`fb_docs` × `fb_terms` × `weight` (5 × 5 × 5). The test split is only used for the final numbers.
The tuned parameters are saved in `results/lexical_params.json`.

**Results on the test split** (ranking metrics over answerable questions: 272 under
`majority`, 366 under `any`):

| Passages | System | Parameters | MRR | nDCG@10 | Recall@5 | MRR (any) | nDCG@10 (any) | Recall@5 (any) |
|---|---|---|---|---|---|---|---|---|
| sentence | BM25, default | k1=1.2, b=0.75 | 0.292 | 0.241 | 0.205 | 0.476 | 0.309 | 0.131 |
| sentence | BM25, tuned | k1=0.2, b=0 | 0.307 | 0.248 | 0.199 | 0.502 | 0.322 | 0.144 |
| sentence | BM25+PRF, tuned | 2 docs, 5 terms, weight 0.05 | 0.311 | 0.258 | 0.212 | 0.491 | 0.320 | 0.143 |
| paragraph | BM25, default | k1=1.2, b=0.75 | 0.409 | 0.377 | 0.359 | 0.573 | 0.438 | 0.294 |
| paragraph | BM25, tuned | k1=2.0, b=0 | 0.422 | 0.389 | 0.366 | 0.596 | 0.449 | 0.306 |
| paragraph | BM25+PRF, tuned | 1 doc, 5 terms, weight 0.2 | 0.421 | 0.393 | 0.377 | 0.586 | 0.454 | 0.307 |

Sentence and paragraph numbers are not directly comparable: paragraphs are fewer and a
paragraph is relevant if any of its three sentences is.

**Checks (`scripts/validate_lexical.py`, results in `results/lexical_validation.json`).**

- *Do the tuned parameters hold up on policies they were not tuned on?* The grid search above
  picks parameters on all 27 train policies and measures the gain on the same questions, and
  the differences are small. So we split the train policies by policy (`splits.py`), 22 for
  tuning and 5 held out, repeated the grid search on the 22, and compared the systems on the 5;
  this was done for 10 random splits. Mean held-out nDCG@10:

  | Passages | BM25, default | BM25, tuned on the 22 | BM25+PRF, tuned on the 22 |
  |---|---|---|---|
  | sentence | 0.221 | 0.235 | 0.231 |
  | paragraph | 0.354 | 0.363 | 0.362 |

  Tuned BM25 beats the default on 9 of 10 splits for sentences and 8 of 10 for paragraphs, and
  `b = 0` is chosen on every split, so the gain from tuning and the finding about length
  normalisation below are not artifacts of tuning and measuring on the same questions. The
  value of `k1` is less stable (0.2 on 8 splits for sentences; 1.5 to 3.0 for paragraphs). PRF
  beats tuned BM25 on only 5 of 10 splits at either granularity: it is not a reliable gain.
- *How much do the BM25 numbers depend on passages that match no question term?* The table
  above ranks every passage of the policy, so passages that share no term with the question
  fill the end of a BM25 ranking in document order, and some of them are relevant. The app and
  `search.py` do not show such passages. Ranking only the matching passages
  (`evaluate_ranking(..., matched_only=True)`) changes test nDCG@10 as follows:

  | Passages | System | `majority` | `any` |
  |---|---|---|---|
  | sentence | BM25, default | 0.241 → 0.238 | 0.309 → 0.284 |
  | sentence | BM25, tuned | 0.248 → 0.245 | 0.322 → 0.298 |
  | sentence | BM25+PRF, tuned | 0.258 → 0.256 | 0.320 → 0.307 |
  | paragraph | BM25, default | 0.377 → 0.364 | 0.438 → 0.384 |
  | paragraph | BM25, tuned | 0.389 → 0.376 | 0.449 → 0.395 |
  | paragraph | BM25+PRF, tuned | 0.393 → 0.387 | 0.454 → 0.422 |

  The effect is small under `majority` and larger under `any`, where a question has many
  relevant passages. PRF loses less because its expanded query matches more passages. Dense
  retrieval scores every passage, so the comparisons with it in Phases 3 and 4 use the
  every-passage convention, which is the more favourable one for BM25.

**Findings.**

- *Length normalisation hurts here; b = 0 is best at both granularities.* With the default
  `b = 0.75`, very short passages that contain one query term get a large boost. On train, the
  top-ranked sentence has at most 4 tokens for 145 of 925 questions, and only 20 of those are
  relevant; these are mostly headings or fragments such as "Location Information". With the
  tuned parameters (`k1 = 0.2, b = 0`) this happens for 17 questions. Relevant and non-relevant sentences have almost the same
  length (mean 13.1 vs 12.5 tokens), so removing the length penalty costs nothing.
- *k1 hardly matters for sentences.* Sentences are short, so term frequencies are almost always
  1; train nDCG@10 changes by less than 0.001 for k1 between 0.2 and 0.9.
- *PRF gives at most small gains.* On train it adds +0.003 (sentences) and +0.002 (paragraphs)
  nDCG@10, and the best settings use little feedback (weight 0.05–0.2, 1–2 feedback passages).
  On test, nDCG@10 under `majority` rises by 0.010 and 0.004, but MRR under `any` falls. With
  only about 140 short candidate passages per policy, the top passages are often not relevant,
  so feedback adds as many wrong terms as useful ones. In the Phase 4 significance
  tests, PRF gives two small significant gains (sentences, `majority`: nDCG@10 +0.010, Recall@5
  +0.013) and one small significant loss (paragraphs, `any`: MRR −0.010); the other differences
  are not significant.
- *The vocabulary gap is real.* For "Will you share my location with advertisers?", the top
  Fiverr sentence mentions "location" and "sharing of portfolio" but not advertising. This is
  the motivation for dense retrieval in Phase 3.

## Implementation (Phase 3): dense retrieval, hybrid, and "not found"

**Dense retrieval (`dense.py`).** The encoder defaults to `multi-qa-MiniLM` on CPU. A pretrained
sentence-transformers model encodes every passage and question as a unit-length 384-dimensional
float32 vector. A passage's score is its cosine similarity
with the question. Two models are compared: `multi-qa-MiniLM-L6-cos-v1`, trained on
question-answer pairs, and the general-purpose `all-MiniLM-L6-v2`. `embed_corpus.py` stores all
vectors (12 MB per model) so the evaluation and the app do not re-encode; each store records a
fingerprint of the passage texts and refuses to load if the corpus has changed. Questions that
are not in the store are encoded on the fly. Everything runs on the CPU.

**Hybrid (`hybrid.py`).** Reciprocal Rank Fusion of a lexical ranking and the dense ranking:
`RRF(d) = sum_r 1 / (k + rank_r(d))`. RRF uses only ranks, so BM25 scores and cosine similarities
never have to be calibrated against each other.

**"Not found" (`answerability.py`).** The signal is the best passage score for the question
(top BM25 score or top cosine similarity). The system answers "No relevant clause found" when the
signal is below a threshold tuned on train. Phase 3 maximised F1 of the "not found" decision (the
results below); Phase 4 switched to macro-F1, which is now the default. The RRF
score carries no such information (the top passage always scores about 2 / (k + 1)), so the
hybrid uses its dense component's top similarity.

**Tuning (`scripts/tune_hybrid.py`), on train only:** pick the embedding model with the better
nDCG@10; grid-search the hybrid's lexical component (tuned BM25 or BM25+PRF) and
k ∈ {5, 10, 20, 40, 60, 100}; tune a threshold for every method. Chosen: `all-MiniLM` for both
granularities; sentence hybrid = BM25+PRF + dense with k = 10; paragraph hybrid = BM25 + dense
with k = 20 (saved in `results/phase3_params.json`).

**Ranking results on the test split** (`majority` rule; `any` in the last three columns):

| Passages | System | MRR | nDCG@10 | Recall@5 | MRR (any) | nDCG@10 (any) | Recall@5 (any) |
|---|---|---|---|---|---|---|---|
| sentence | BM25, tuned | 0.307 | 0.248 | 0.199 | 0.502 | 0.322 | 0.144 |
| sentence | BM25+PRF, tuned | 0.311 | 0.258 | 0.212 | 0.491 | 0.320 | 0.143 |
| sentence | Dense, multi-qa-MiniLM | 0.375 | 0.296 | 0.266 | 0.553 | 0.346 | 0.165 |
| sentence | Dense, all-MiniLM | **0.382** | 0.305 | 0.258 | **0.560** | 0.363 | **0.178** |
| sentence | Hybrid (BM25+PRF + all-MiniLM, k=10) | 0.375 | **0.310** | **0.277** | 0.559 | **0.373** | 0.176 |
| paragraph | BM25, tuned | 0.422 | 0.389 | 0.366 | 0.596 | 0.449 | 0.306 |
| paragraph | BM25+PRF, tuned | 0.421 | 0.393 | 0.377 | 0.586 | 0.454 | 0.307 |
| paragraph | Dense, multi-qa-MiniLM | 0.448 | 0.409 | 0.412 | 0.634 | 0.478 | 0.317 |
| paragraph | Dense, all-MiniLM | 0.466 | 0.422 | 0.429 | **0.660** | 0.494 | 0.334 |
| paragraph | Hybrid (BM25 + all-MiniLM, k=20) | **0.475** | **0.442** | **0.431** | 0.653 | **0.504** | **0.345** |

**"Not found" results on the test split** with the Phase 3 F1 objective (unanswerable questions
are the positive class: 128 of 400 under `majority`, 34 under `any`):

| Passages | Method (signal) | Threshold | P | R | F1 | P (any) | R (any) | F1 (any) |
|---|---|---|---|---|---|---|---|---|
| sentence | BM25 (top score) | 10.51 | 0.320 | 0.969 | 0.481 | 0.085 | 0.971 | 0.156 |
| sentence | BM25+PRF (top score) | 5.58 | 0.418 | 0.773 | 0.542 | 0.110 | 0.765 | 0.192 |
| sentence | Dense and Hybrid (top cosine) | 0.504 | 0.490 | 0.805 | **0.609** | 0.148 | 0.912 | **0.254** |
| paragraph | BM25 (top score) | 8.69 | 0.328 | 0.969 | 0.490 | 0.087 | 0.971 | 0.160 |
| paragraph | BM25+PRF (top score) | 9.56 | 0.340 | 0.977 | 0.504 | 0.092 | 1.000 | 0.169 |
| paragraph | Dense and Hybrid (top cosine) | 0.443 | 0.552 | 0.742 | **0.633** | 0.163 | 0.824 | **0.272** |
| both | Baseline: always "not found" | – | 0.320 | 1.000 | 0.485 | 0.085 | 1.000 | 0.157 |

**Findings.**

- *Dense retrieval clearly beats BM25.* nDCG@10 under `majority` rises from 0.248 to 0.305 for
  sentences and from 0.389 to 0.422 for paragraphs, and MRR and Recall@5 rise too. Dense
  retrieval bridges the vocabulary gap: for "Will you share my location with advertisers?" the
  hybrid now returns Fiverr sentences about "advertising" and "geo-location information", and
  "Do you sell my data to insurance companies?" finds "We do not sell or rent your personal
  information to third parties…".
- *The general model beats the question-answering model.* `all-MiniLM-L6-v2` is better than
  `multi-qa-MiniLM-L6-cos-v1` on train and on test, at both granularities, although the latter
  was trained for question-to-answer search.
- *The hybrid gives the best nDCG@10 everywhere, but the gain over dense alone is small*
  (+0.005 to +0.020), and MRR is sometimes slightly lower. Whether BM25 or BM25+PRF is fused makes
  almost no difference (train nDCG@10 differs by about 0.001). Phase 4 finds that the
  gain over dense alone is never significant (p ≥ 0.34).
- *The top BM25 score is not a useful "not found" signal.* The F1-optimal threshold makes BM25 say
  "not found" for 96–98% of train questions, so on test it is no better than always answering
  "not found" (F1 0.481 vs 0.485). The top cosine similarity is informative: F1 0.609 (sentences)
  and 0.633 (paragraphs) against the 0.485 baseline.
- *The tuned threshold still says "not found" too often.* Maximising F1 of "not found" rewards
  recall, so the dense threshold flags 54% (sentences) and 47% (paragraphs) of train questions,
  while only 31.5% are unanswerable. For example, the location question above is flagged
  although the sentences it returns (about advertising and geo-location) look relevant.
  `search.py` still shows the closest passages in that case.
  Phase 4 therefore switched the threshold objective to macro-F1 (see below).

## Phase 4: final evaluation and error analysis

`scripts/evaluate.py` uses the tuned parameters from Phases 2–3 without changing them and writes
[`results/evaluation.md`](results/evaluation.md) (all tables, with 95% bootstrap confidence
intervals) and [`results/failure_cases.md`](results/failure_cases.md) (a fixed random sample
of failures, with space for review notes).

**Method.** Differences between systems are tested with a two-sided paired randomization test
(10,000 sign flips of the per-question differences; Smucker et al., 2007). The five comparisons
of each table (one granularity, rule and metric) are Holm-corrected. Thresholds for "not found"
are tuned on train under three objectives: F1 of "not found" (as in the proposal), macro-F1
(the mean F1 of the "found" and "not found" decisions) and accuracy.

**Findings.**

- *The hybrid is significantly better than BM25 everywhere*: all three metrics, both
  granularities, both rules (Holm-corrected p ≤ 0.003; nDCG@10 +0.051 to +0.062). Dense retrieval
  alone is significantly better than BM25 on sentence passages for every metric and rule; on
  paragraph passages only some of its gains are significant.
- *The hybrid is never significantly better than dense retrieval alone* (nDCG@10 +0.005 to
  +0.020, all p > 0.3), so we cannot claim that fusion helps on top of dense retrieval.
- *PRF is not a reliable improvement.* Of 12 comparisons with BM25, two small gains are
  significant (sentence, `majority`: nDCG@10 +0.010, Recall@5 +0.013) and one small loss
  (paragraph, `any`: MRR −0.010).
- *The choice of embedding model matters little:* `all-MiniLM` is significantly better than
  `multi-qa-MiniLM` in 1 of 12 comparisons.
- *Dense retrieval is what closes the vocabulary gap.* 65 of the 272 answerable test questions
  (24%) share no term with any of their relevant sentences. On these, BM25 is nearly useless
  (nDCG@10 0.014) and dense retrieval reaches 0.162; the hybrid only 0.075, because BM25's ranking
  pulls it down. With two or more shared terms the picture reverses: BM25 0.406, dense 0.355,
  hybrid 0.425. The training split shows the same pattern (0 shared terms: BM25 0.041, dense
  0.133, hybrid 0.087; 2+: 0.403, 0.387, 0.435; in-sample, since the parameters were tuned there).
  A fusion that relies more on dense retrieval when the question shares few words with the policy
  could get the best of both, and can be designed and tuned on train alone (not implemented).
- *Short policies inflate paragraph-level scores.* Paragraphs are non-overlapping three-sentence
  windows, so the shortest test policy (TickTick, 25 sentences) has only 9 paragraphs and fits
  entirely in a top-10 list. On its 18 answerable questions (`majority`), the hybrid reaches
  paragraph-level nDCG@10 0.805, against 0.416 on the other 254. Section 6 of `evaluation.md`
  repeats the ranking tables without it: the hybrid's paragraph-level nDCG@10 drops from 0.442 to
  0.416 (BM25 0.389 → 0.369, dense 0.422 → 0.393), and the hybrid is still significantly better
  than BM25 on all three metrics under both rules (Holm-corrected p < 0.03). Sentence-level
  results are unaffected, because every test policy has more than 10 sentences.
- *Hard questions.* Longer questions (5+ content terms) are hardest for every system (nDCG@10
  0.21–0.24). By OPP-115 category, third-party sharing questions are hardest (0.17–0.24), and dense
  retrieval helps most on data-retention questions (0.33 vs 0.19 for BM25) among categories with at
  least 10 questions. Some categories have
  very few questions, so their numbers are unreliable.
- *A better "not found" objective.* Tuned for macro-F1, the dense threshold says "not found" for 44%
  (sentences) and 37% (paragraphs) of train questions instead of 54% and 47%, and on test it is
  about as good on F1 (0.633 vs 0.609 for sentences, 0.629 vs 0.633 for paragraphs) and better on
  macro-F1 (0.710 vs 0.662; 0.723 vs 0.707) and accuracy. Tuning for accuracy says "not found" too
  rarely (recall 0.27–0.40). With macro-F1, even the BM25 signal stops being degenerate, but stays
  below dense. **The system therefore uses macro-F1**: it is the default of `tune_hybrid.py`
  (`--threshold-objective f1` reproduces the Phase 3 thresholds). With sentence passages on test
  (`majority` rule), answerable questions wrongly answered "not found" drop from 107 to 73 of 400, while unanswerable
  questions that still get an answer rise from 25 to 35. The location question from Phase 2 is
  still flagged, but only just: its signal is 0.000005 below the threshold.
- *What the failures look like.* For 129 of the 272 answerable test questions no relevant sentence
  is in the hybrid's top 5. The 10 sampled cases in `failure_cases.md` show five recurring causes:
  1. *Repeated sentences.* A policy repeats the same or nearly the same sentence (Fiverr s13 and
     s172; 23andMe s53 and s147), and the copies take several top slots.
  2. *Extraction artifacts and headings.* Missing spaces such as "Informationmeans" and "fromCookies",
     and headings such as "(c) Device Data", end up among the top results.
  3. *Questions that need inference.* For example, "is my data safe" versus a sentence about an
     "information security program", or "does Viber profit off its users" versus a sentence about
     advertising partners.
  4. *Long sentences with several facts.* One Viber sentence ("we do not read or listen to the
     content of your messages and/or calls … and we do not store those messages") answers 3 of the
     10 sampled questions, but is ranked 7th to 16th for them.
  5. *Incomplete labels.* For "is my DNA information used in any other way besides what is
     specified?", the top 23andMe sentence ("your Genetic Information … may still be used by us
     and shared with our third party service providers …") looks relevant but is not labeled
     relevant under the majority rule. The evaluation therefore somewhat underestimates every
     system.

## Using the code as a library

```python
import sys
sys.path.insert(0, "src")  # Run this example from the project root.
from agreewise.corpus import Corpus
from agreewise.text import tokenize

corpus = Corpus.load("data/processed")
q = corpus.questions_in("train")[0]

passages = corpus.passages(q.doc_id, "sentence")    # Passage(passage_id, doc_id, start, end, text)
index = corpus.index(q.doc_id, "sentence")          # document ids = positions in `passages`
gold = corpus.relevant_passages(q, "sentence", rule="majority")  # [] means unanswerable

for term in tokenize(q.text):
    df = index.doc_freq(term)
    for doc, tf in index.postings(term).items():
        ...  # BM25: combine tf, df, index.doc_lengths[doc], index.avg_doc_length, index.num_docs
```

Each question also has `q.categories`, its OPP-115 categories (e.g. `first`, `third`,
`datasecurity`), used in the error analysis by question type (Phase 4).

The Phase 2 retrievers, with the tuned parameters:

```python
from agreewise.lexical import LexicalRetriever, load_lexical_params
from agreewise.evaluation import evaluate_ranking

bm25, prf = load_lexical_params("results/lexical_params.json")["sentence"]
retriever = LexicalRetriever(corpus, "sentence", bm25, prf)   # prf=None for plain BM25
scores = retriever.score(q.doc_id, q.text)    # one score per passage (for RRF and thresholds)
ranking = retriever.rank(q.doc_id, q.text)    # passage positions, best first
print(evaluate_ranking(corpus, retriever, "test", rule="majority"))
```

Any object with a `granularity` attribute and a `rank(doc_id, question)` method can be passed
to `evaluate_ranking`; the dense and hybrid retrievers are evaluated the same way.

The whole tuned system, as used by the app and `scripts/search.py`:

```python
from agreewise.pipeline import AgreeWise

system = AgreeWise(".", granularity="sentence")       # loads data/processed and results/*.json
answer = system.ask(q.doc_id, "Do you sell my data?", method="hybrid", top=5)
answer.not_found                                       # True -> show "No relevant clause found"
for hit in answer.hits:
    hit.rank, hit.score, hit.passage.text, hit.passage.start   # passage.start = 0-based sentence index (the app and search.py show it + 1)
```

## Team contributions

| Member | Contribution to the submitted implementation |
|---|---|
| Jianrui Zhang (`jerry12`) | Phases 1–2. Implemented data loading, passage construction, tokenization, the inverted index, BM25 and pseudo-relevance feedback. Contributed the dataset and lexical pipeline scripts, validation, tests and results. |
| Liwei Liu (`liweil4`) | Phase 3. Implemented dense retrieval, embedding storage, reciprocal rank fusion and answerability thresholds. Contributed the embedding and tuning scripts, tests and Phase 3 results. |
| Bochun Yuan (`bochuny2`, coordinator) | Phases 4–5. Implemented corpus storage, evaluation metrics, significance tests, error analysis, and the shared pipeline for the command-line search and Streamlit app. Contributed the evaluation results, integration tests, setup files, documentation and tutorial script. |

The app and evaluation scripts use the package interfaces in `src/agreewise/`. The data,
segmentation, index and lexical modules call the corresponding algorithms in `core/`. The dense,
hybrid and answerability modules use the core encoder, RRF and threshold implementations.
The team documents responsibility for individual files in [the file ownership table](docs/team_requirements.md#1-who-owns-which-file).

## AI usage

Bochun used Claude Code to help write the earlier end-to-end implementation, tests and
documentation, including the evaluation and app used here. He used OpenAI Codex to assemble
his Phase 4–5 files for this repository, update the documentation and check the integrated
submission.

Jianrui used Claude Code to integrate the three parts: it wrote the facade code that connects
`src/agreewise/` to the core modules, extended the loader's input checks, ported the team's earlier
tests to `tests/core/`, wrote `docs/team_requirements.md` and test docstrings, and ran the test
suites and the full pipeline to check the results. Jianrui reviewed these changes and the results.

The team reviewed the combined implementation and ran both test suites and the
full pipeline on PrivacyQA. The result tables come from those scripts. The team's
[verification record](docs/team_requirements.md) includes the test counts, numerical checks
and a search example.

## References

Data:

- Abhilasha Ravichander, Alan W Black, Shomir Wilson, Thomas Norton, Norman Sadeh. 2019.
  *Question Answering for Privacy Policies: Combining Computational and Legal Perspectives.*
  EMNLP-IJCNLP 2019, pages 4949–4959. (PrivacyQA)
- Shomir Wilson et al. 2016. *The Creation and Analysis of a Website Privacy Policy Corpus.*
  ACL 2016, pages 1330–1340. (OPP-115, whose categories PrivacyQA's meta-annotations use)

Methods:

- M. F. Porter. 1980. *An algorithm for suffix stripping.* Program, 14(3), 130–137.
- Stephen Robertson and Hugo Zaragoza. 2009. *The Probabilistic Relevance Framework: BM25 and
  Beyond.* Foundations and Trends in Information Retrieval, 3(4), 333–389.
- J. J. Rocchio. 1971. *Relevance feedback in information retrieval.* In G. Salton (ed.), The
  SMART Retrieval System: Experiments in Automatic Document Processing, Prentice-Hall, 313–323.
- Nils Reimers and Iryna Gurevych. 2019. *Sentence-BERT: Sentence Embeddings using Siamese
  BERT-Networks.* EMNLP-IJCNLP 2019, pages 3982–3992. The models we use are
  [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and
  [multi-qa-MiniLM-L6-cos-v1](https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1).
- Gordon V. Cormack, Charles L. A. Clarke, Stefan Büttcher. 2009. *Reciprocal Rank Fusion
  outperforms Condorcet and individual Rank Learning Methods.* SIGIR 2009, pages 758–759.

Evaluation:

- Kalervo Järvelin and Jaana Kekäläinen. 2002. *Cumulated gain-based evaluation of IR
  techniques.* ACM Transactions on Information Systems, 20(4), 422–446. (nDCG)
- Mark D. Smucker, James Allan, Ben Carterette. 2007. *A Comparison of Statistical Significance
  Tests for Information Retrieval Evaluation.* CIKM 2007, pages 623–632.
- Sture Holm. 1979. *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian
  Journal of Statistics, 6(2), 65–70.
