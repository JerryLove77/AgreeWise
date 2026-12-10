"""Load the PrivacyQA dataset into policies and questions.

PrivacyQA (Ravichander et al., EMNLP 2019) ships as two tab-separated files,
policy_train_data.csv and policy_test_data.csv. Every row pairs one question with
one sentence of that question's privacy policy, so a question about a policy with
n sentences spans n rows. The number at the end of SentID is the sentence's
position in the policy, which gives the document order.

Relevance labels:
- train: one "Label" column (Relevant / Irrelevant) from a single annotator.
- test: up to six annotators, Ann1..Ann6 (Relevant / Irrelevant / None, where None
  means that annotator did not judge the question), plus "Any_Relevant".

Two relevance rules are kept so the team can compare them:
- "any": a sentence is relevant if at least one annotator marked it relevant.
- "majority": relevant if more than half of the annotators who judged it did.
On train both rules give the same labels, because there is only one annotator.
A question with no relevant sentence under a rule is unanswerable under that rule.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from .core import loader as _core_loader

SPLITS = ("train", "test")
RELEVANCE_RULES = ("any", "majority")


@dataclass
class Policy:
    """One app's privacy policy as an ordered list of sentences."""

    doc_id: str  # PrivacyQA DocID, e.g. "Fiverr _1"
    app_id: str  # Android package name from the Folder column, e.g. "com.fiverr.fiverr"
    split: str  # "train" or "test"
    sentences: list[str]

    @property
    def name(self) -> str:
        """Readable app name, e.g. "Fiverr" for DocID "Fiverr _1"."""
        return self.doc_id.rsplit("_", 1)[0].strip()


@dataclass
class Question:
    """A user question about one policy, with its relevant sentence indices per rule."""

    query_id: str
    doc_id: str
    split: str
    text: str
    relevant: dict[str, list[int]]  # relevance rule -> sorted sentence indices
    categories: list[str] = field(default_factory=list)  # OPP-115 categories, if available

    def relevant_sentences(self, rule: str = "any") -> list[int]:
        if rule not in self.relevant:
            raise ValueError(f"unknown relevance rule {rule!r}; expected one of {RELEVANCE_RULES}")
        return self.relevant[rule]

    def is_answerable(self, rule: str = "any") -> bool:
        return bool(self.relevant_sentences(rule))


def load_split(path: Path, split: str) -> tuple[dict[str, Policy], list[Question]]:
    """Read one PrivacyQA file and return (policies by doc_id, questions in file order).

    The parsing and label rules are core.loader.load_split; this function converts its
    result to the Policy and Question records used by the rest of the package. Raises
    ValueError if the file does not have the expected structure.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    dataset = _core_loader.load_split(split, path)
    policies: dict[str, Policy] = {}
    doc_of: dict[str, str] = {}
    for policy_id, p in dataset.policies.items():
        policies[p.doc_id] = Policy(p.doc_id, policy_id, split, list(p.sentences))
        doc_of[policy_id] = p.doc_id
    questions = [
        Question(
            q.query_id,
            doc_of[q.policy_id],
            split,
            q.text,
            {rule: sorted(q.relevant[rule]) for rule in RELEVANCE_RULES},
        )
        for q in dataset.questions
    ]
    return policies, questions


def load_opp_categories(path: Path) -> dict[str, list[str]]:
    """Read PrivacyQA's OPP-115 meta-annotations: QueryID -> names of categories marked 1.

    Category columns are everything after "Query": first, third, datasecurity,
    dataretention, user_access, user_choice, other (test adds audiences, unknown).
    """
    out: dict[str, list[str]] = {}
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        col = {name: i for i, name in enumerate(header)}
        if "QueryID" not in col or "Query" not in col:
            raise ValueError(f"{path}: missing QueryID or Query column")
        first = col["Query"] + 1
        names = header[first:]
        for line_no, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{path}:{line_no}: expected {len(header)} fields, found {len(row)}")
            out[row[col["QueryID"]]] = [n for n, v in zip(names, row[first:]) if v.strip() == "1"]
    return out


def load_privacyqa(raw_dir: Path) -> tuple[dict[str, Policy], list[Question]]:
    """Load both splits from raw_dir (as written by scripts/download_privacyqa.py).

    OPP-115 categories are attached to questions when the meta-annotation files exist.
    """
    raw_dir = Path(raw_dir)
    policies: dict[str, Policy] = {}
    questions: list[Question] = []
    for split in SPLITS:
        split_policies, split_questions = load_split(raw_dir / f"policy_{split}_data.csv", split)
        overlap = policies.keys() & split_policies.keys()
        if overlap:
            raise ValueError(f"policies appear in more than one split: {sorted(overlap)}")
        opp_path = raw_dir / f"{split}_opp_annotations.csv"
        if opp_path.exists():
            categories = load_opp_categories(opp_path)
            for q in split_questions:
                q.categories = categories.get(q.query_id, [])
        policies.update(split_policies)
        questions.extend(split_questions)
    return policies, questions
