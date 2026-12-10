"""Load PrivacyQA into policies (ordered sentences) and questions (labels).

The raw files hold one row per (question, sentence) pair, so each policy's
text is repeated for every question asked about it. The loader rebuilds each
policy once, in document order, and keeps only the relevant sentence indices
per question.

Policies and questions are returned in the order they first appear in the file, and each
policy keeps its PrivacyQA DocID, so the rest of the package (which keys policies by DocID)
can use this loader directly.
"""

import warnings
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import config

RELEVANCE_DEFINITIONS = ("majority", "any")

_BASE_COLUMNS = ["Folder", "DocID", "QueryID", "SentID", "Split", "Query", "Segment"]
_ANNOTATOR_COLUMNS = [f"Ann{i}" for i in range(1, 7)]
_FILES = {"train": config.TRAIN_FILE, "test": config.TEST_FILE}


@dataclass(frozen=True)
class Policy:
    policy_id: str  # app package name, e.g. "com.fiverr.fiverr"
    name: str  # display name, e.g. "Fiverr"
    split: str
    sentences: tuple[str, ...]
    doc_id: str = ""  # PrivacyQA DocID, e.g. "Fiverr _1"


@dataclass(frozen=True)
class Question:
    query_id: str
    policy_id: str
    text: str
    # Relevant sentence indices under each definition in RELEVANCE_DEFINITIONS.
    relevant: dict[str, frozenset[int]]
    n_annotators: int

    def is_answerable(self, definition=config.RELEVANCE_DEFINITION):
        return bool(self.relevant[definition])


@dataclass(frozen=True)
class Dataset:
    split: str
    policies: dict[str, Policy]
    questions: tuple[Question, ...]


def load_split(split, path=None):
    """Load the "train" or "test" split."""
    if split not in _FILES:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    path = Path(path) if path else _FILES[split]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/download_privacyqa.py first")

    # Tab-separated, with CSV-style quoting of fields that contain quotation marks
    # (a field "say ""hi""" is the text: say "hi"). "None" is a real value (annotator absent).
    # A row with too many or too few fields is an error, not silently re-aligned.
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.ParserWarning)
        try:
            df = pd.read_csv(path, sep="\t", keep_default_na=False, dtype=str, index_col=False)
        except (pd.errors.ParserWarning, pd.errors.ParserError) as error:
            raise ValueError(f"{path.name}: wrong number of fields ({error})") from error
    label_columns = ["Label"] if split == "train" else ["Any_Relevant", *_ANNOTATOR_COLUMNS]
    missing = [c for c in _BASE_COLUMNS + label_columns if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")

    bad_split = df["Split"] != split
    if bad_split.any():
        row = int(bad_split.to_numpy().argmax()) + 2  # + header line, 1-based
        raise ValueError(f"{path.name}:{row}: Split is {df['Split'][bad_split].iloc[0]!r}, expected {split!r}")

    df["_row"] = range(len(df))  # file order, kept for the output order
    df["policy_id"] = df["Folder"].str.rsplit("/", n=1).str[-1]
    df["sent_idx"] = df["SentID"].str.rsplit("_", n=1).str[-1].astype(int)
    df = df.sort_values(["policy_id", "QueryID", "sent_idx"], kind="stable")

    if split == "train":
        votes = (df["Label"] == "Relevant").astype(int)
        annotators = pd.Series(1, index=df.index)
    else:
        votes = (df[_ANNOTATOR_COLUMNS] == "Relevant").sum(axis=1)
        annotators = (df[_ANNOTATOR_COLUMNS] != "None").sum(axis=1)
    df["rel_any"] = votes > 0
    # Strict majority of the annotators who judged this question.
    df["rel_majority"] = votes * 2 > annotators
    df["n_annotators"] = annotators

    policies, questions = {}, []
    for policy_id, policy_rows in df.groupby("policy_id", sort=True):
        sentences = None
        for query_id, rows in policy_rows.groupby("QueryID", sort=False):
            segments = tuple(s.strip() for s in rows["Segment"])
            if list(rows["sent_idx"]) != list(range(len(rows))):
                raise ValueError(f"{query_id}: sentence indices are not 0..n-1")
            if sentences is None:
                sentences = segments
            elif segments != sentences:
                raise ValueError(f"{query_id}: policy text differs between questions")
            idx = rows["sent_idx"].to_numpy()
            questions.append(
                Question(
                    query_id=query_id,
                    policy_id=policy_id,
                    text=rows["Query"].iloc[0].strip(),
                    relevant={
                        "majority": frozenset(idx[rows["rel_majority"].to_numpy()].tolist()),
                        "any": frozenset(idx[rows["rel_any"].to_numpy()].tolist()),
                    },
                    n_annotators=int(rows["n_annotators"].max()),
                )
            )
        doc_id = policy_rows["DocID"].iloc[0]
        policies[policy_id] = Policy(
            policy_id=policy_id,
            name=doc_id.rsplit("_", 1)[0].strip(),
            split=split,
            sentences=sentences,
            doc_id=doc_id,
        )

    # Return policies and questions in file order rather than sorted by id.
    first_row = df.groupby("QueryID")["_row"].min()
    questions.sort(key=lambda q: first_row[q.query_id])
    first_policy_row = df.groupby("policy_id")["_row"].min()
    policies = dict(sorted(policies.items(), key=lambda item: first_policy_row[item[0]]))
    return Dataset(split=split, policies=policies, questions=tuple(questions))
