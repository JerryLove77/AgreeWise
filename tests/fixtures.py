"""Tiny synthetic PrivacyQA files in the real format (tab-separated, CRLF, CSV quoting)."""

from __future__ import annotations

from pathlib import Path

TRAIN_HEADER = ["Folder", "DocID", "QueryID", "SentID", "Split", "Query", "Segment", "Label"]
TEST_HEADER = ["Folder", "DocID", "QueryID", "SentID", "Split", "Query", "Segment", "Any_Relevant"] + [
    f"Ann{i}" for i in range(1, 7)
]

TRAIN_DOC = "Demo App _1"
TRAIN_SENTENCES = [
    "We collect your location data.",
    'We share data with "advertising partners".',
    "You can delete your account at any time.",
    "Contact us at privacy@demo.com.",
]
TEST_DOC = "Other App _2"
TEST_SENTENCES = [
    "This policy explains our practices.",
    "You may request deletion of your data.",
    "We delete inactive accounts after two years.",
]


def _quote(segment: str) -> str:
    """Quote a field the way the PrivacyQA files do when it contains double quotes."""
    return '"' + segment.replace('"', '""') + '"' if '"' in segment else segment


def _write(path: Path, header: list[str], rows: list[list[str]]) -> None:
    lines = ["\t".join(header)] + ["\t".join(r) for r in rows]
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\r\n".join(lines) + "\r\n")


def write_raw_dir(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    folder = "../../Dataset/Train/com.demo.app"
    train_rows = []
    # Question 0 is relevant to sentences 0 and 1; rows are deliberately out of order.
    for idx in (2, 0, 3, 1):
        label = "Relevant" if idx in (0, 1) else "Irrelevant"
        train_rows.append([folder, TRAIN_DOC, f"{TRAIN_DOC}_0", f"{TRAIN_DOC}_0_{idx}", "train",
                           " do you share my location with advertisers? ", _quote(TRAIN_SENTENCES[idx]), label])
    # Question 1 has no relevant sentence (unanswerable).
    for idx, text in enumerate(TRAIN_SENTENCES):
        train_rows.append([folder, TRAIN_DOC, f"{TRAIN_DOC}_1", f"{TRAIN_DOC}_1_{idx}", "train",
                           "what is your refund policy", _quote(text), "Irrelevant"])
    _write(raw_dir / "policy_train_data.csv", TRAIN_HEADER, train_rows)

    folder = "../../Dataset/Test/com.other.app"
    annotations = [
        ["Irrelevant", "Irrelevant", "None", "None", "None", "None"],  # any: no,  majority: no
        ["Relevant", "Irrelevant", "Irrelevant", "None", "None", "None"],  # any: yes, majority: no
        ["Relevant", "Relevant", "Irrelevant", "None", "None", "None"],  # any: yes, majority: yes
    ]
    test_rows = []
    for idx, anns in enumerate(annotations):
        any_relevant = "Relevant" if "Relevant" in anns else "Irrelevant"
        test_rows.append([folder, TEST_DOC, f"{TEST_DOC}_0", f"{TEST_DOC}_0_{idx}", "test",
                          "can i delete my data?", TEST_SENTENCES[idx], any_relevant, *anns])
    _write(raw_dir / "policy_test_data.csv", TEST_HEADER, test_rows)

    opp_header = ["Folder", "DocID", "QueryID", "Split", "Query", "first", "third", "datasecurity",
                  "dataretention", "user_access", "user_choice", "other"]
    _write(raw_dir / "train_opp_annotations.csv", opp_header, [
        ["f", TRAIN_DOC, f"{TRAIN_DOC}_0", "train", "q", "1", "1", "0", "0", "0", "0", "0"],
        ["f", TRAIN_DOC, f"{TRAIN_DOC}_1", "train", "q", "0", "0", "0", "0", "0", "0", "1"],
    ])
    return raw_dir
