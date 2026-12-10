"""Check the core PrivacyQA loader, relevance labels and sentence and paragraph passages."""

import pytest

from agreewise.core import config
from agreewise.core.index import build_index
from agreewise.core.loader import Policy, load_split
from agreewise.core.passages import build_passages, relevant_passage_ids

HEADER_TRAIN = "Folder\tDocID\tQueryID\tSentID\tSplit\tQuery\tSegment\tLabel\n"
HEADER_TEST = (
    "Folder\tDocID\tQueryID\tSentID\tSplit\tQuery\tSegment\tAny_Relevant"
    "\tAnn1\tAnn2\tAnn3\tAnn4\tAnn5\tAnn6\n"
)


def policy(n):
    return Policy("p", "P", "train", tuple(f"sentence {i}" for i in range(n)))


def write_test_file(tmp_path, annotations):
    """One question over len(annotations) sentences; each item is the Ann1..Ann6 votes."""
    rows = []
    for i, votes in enumerate(annotations):
        any_rel = "Relevant" if "Relevant" in votes else "Irrelevant"
        rows.append(
            "\t".join(["../Test/com.app", "App _1", "App _1_0", f"App _1_0_{i}", "test",
                       "a question", f"text {i}", any_rel, *votes])
        )
    path = tmp_path / "test.csv"
    path.write_text(HEADER_TEST + "\n".join(rows) + "\n")
    return path


def test_loader_rebuilds_policy_and_train_labels(tmp_path):
    rows = []
    for q in range(2):
        # Rows out of document order, and a quote character inside a field, which is kept.
        for i in (2, 0, 1):
            label = "Relevant" if (q, i) == (1, 2) else "Irrelevant"
            rows.append(
                f'../Train/com.app\tApp _1\tApp _1_{q}\tApp _1_{q}_{i}\ttrain'
                f'\tquestion {q}\t "text {i}\t{label}'
            )
    path = tmp_path / "train.csv"
    path.write_text(HEADER_TRAIN + "\n".join(rows) + "\n")

    dataset = load_split("train", path)
    loaded = dataset.policies["com.app"]
    assert loaded.name == "App"
    assert loaded.sentences == ('"text 0', '"text 1', '"text 2')
    first, second = dataset.questions
    assert not first.is_answerable("majority")
    assert second.relevant == {"majority": frozenset({2}), "any": frozenset({2})}


def test_loader_unquotes_csv_quoted_fields(tmp_path):
    # PrivacyQA quotes fields that contain quotation marks, doubling the marks inside.
    row = (
        '../Train/com.app\tApp _1\tApp _1_0\tApp _1_0_0\ttrain'
        '\t"is ""tracking"" on?"\t"  We use ""cookies"" here."\tRelevant'
    )
    path = tmp_path / "train.csv"
    path.write_text(HEADER_TRAIN + row + "\n")

    dataset = load_split("train", path)
    assert dataset.policies["com.app"].sentences == ('We use "cookies" here.',)
    assert dataset.questions[0].text == 'is "tracking" on?'


def test_loader_majority_ignores_absent_annotators(tmp_path):
    r, i, n = "Relevant", "Irrelevant", "None"
    path = write_test_file(
        tmp_path,
        [
            [r, r, i, n, n, n],  # 2 of 3: majority
            [r, i, n, n, n, n],  # 1 of 2: a tie is not a majority
            [r, i, i, n, n, n],  # 1 of 3: any only
            [i, i, i, n, n, n],
        ],
    )
    (question,) = load_split("test", path).questions
    assert question.relevant["majority"] == frozenset({0})
    assert question.relevant["any"] == frozenset({0, 1, 2})
    assert question.n_annotators == 3


def test_loader_rejects_missing_columns_and_bad_split(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("Folder\tDocID\n../a\tA _1\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_split("train", path)
    with pytest.raises(ValueError, match="split must be"):
        load_split("dev")


def test_sentence_passages():
    passages = build_passages(policy(3), "sentence")
    assert [p.sentence_ids for p in passages] == [(0,), (1,), (2,)]
    assert passages[1].text == "sentence 1"


def test_paragraph_passages_cover_every_sentence_once():
    passages = build_passages(policy(7), "paragraph", window=3)
    assert [p.sentence_ids for p in passages] == [(0, 1, 2), (3, 4, 5), (6,)]
    assert passages[0].text == "sentence 0 sentence 1 sentence 2"
    assert [p.passage_id for p in passages] == [0, 1, 2]


def test_build_passages_rejects_bad_arguments():
    with pytest.raises(ValueError):
        build_passages(policy(3), "chapter")
    with pytest.raises(ValueError):
        build_passages(policy(3), "paragraph", window=0)


def test_relevant_passage_ids():
    passages = build_passages(policy(7), "paragraph", window=3)
    assert relevant_passage_ids(passages, frozenset({2, 6})) == {0, 2}
    assert relevant_passage_ids(passages, frozenset()) == frozenset()


def test_inverted_index():
    index = build_index(build_passages(
        Policy("p", "P", "train", ("data data sharing", "the location", "share location data")),
        "sentence",
    ))
    assert index.n_docs == 3
    assert index.doc_lengths == [3, 1, 3]
    assert index.avg_doc_length == pytest.approx(7 / 3)
    assert index.postings["data"] == [(0, 2), (2, 1)]
    assert index.postings["share"] == [(0, 1), (2, 1)]
    assert index.doc_freq("locat") == 2
    assert index.doc_freq("absent") == 0


@pytest.mark.skipif(not config.TEST_FILE.exists(), reason="run scripts/download_privacyqa.py first")
def test_real_data_matches_published_statistics():
    train, test = load_split("train"), load_split("test")
    assert (len(train.policies), len(train.questions)) == (27, 1350)
    assert (len(test.policies), len(test.questions)) == (8, 400)
    sizes = [len(p.sentences) for p in {**train.policies, **test.policies}.values()]
    assert (min(sizes), max(sizes)) == (16, 427)
    assert sum(q.is_answerable("majority") for q in test.questions) == 272
    assert sum(q.is_answerable("any") for q in test.questions) == 366
