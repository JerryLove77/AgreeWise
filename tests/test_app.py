"""Tests of the highlighting helper (stdlib) and of the Streamlit app itself (with Streamlit's
headless AppTest; skipped when streamlit or numpy is not installed). The app runs against a
small synthetic project folder, so no real data or model is needed."""

import os
import tempfile
import unittest
from pathlib import Path

from agreewise.highlight import highlight_html, match_spans

from .fixtures import TEST_DOC, TRAIN_DOC, write_raw_dir

try:
    import numpy  # noqa: F401
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None

APP = Path(__file__).resolve().parents[1] / "app.py"


class HighlightTest(unittest.TestCase):
    def test_matches_stemmed_terms(self):
        text = "We may share data; sharing is limited. Shared with partners."
        spans = match_spans(text, "Do you share my data?")
        self.assertEqual([text[a:b] for a, b in spans], ["share", "data", "sharing", "Shared"])

    def test_ignores_stopwords_and_handles_email(self):
        self.assertEqual(match_spans("You and your data", "do you have my data"), [(13, 17)])
        text = "Your e-mail address"
        self.assertEqual([text[a:b] for a, b in match_spans(text, "my email")], ["e-mail"])

    def test_html_is_escaped(self):
        text = "<b>Data</b> & more"
        out = highlight_html(text, match_spans(text, "data"))
        self.assertEqual(out, "&lt;b&gt;<mark>Data</mark>&lt;/b&gt; &amp; more")
        self.assertIn('<mark style="color: red">', highlight_html("data", [(0, 4)], "color: red"))


@unittest.skipIf(AppTest is None, "streamlit or numpy is not installed")
class AppTestCase(unittest.TestCase):
    def setUp(self):
        from agreewise.corpus import Corpus
        from agreewise.dense import EmbeddingStore
        from agreewise.lexical import BM25Params, PRFParams, save_lexical_params
        from agreewise.pipeline import save_phase3_params

        from .test_dense import FakeEncoder

        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        corpus = Corpus.from_raw(write_raw_dir(root / "raw"))
        corpus.save(root / "data" / "processed")
        EmbeddingStore.build(corpus, FakeEncoder()).save(root / "data" / "embeddings" / "multi-qa-MiniLM", corpus)
        save_lexical_params(root / "results" / "lexical_params.json",
                            {g: (BM25Params(), PRFParams()) for g in ("sentence", "paragraph")})
        phase3 = {"dense_model": "multi-qa-MiniLM", "hybrid": {"lexical": "bm25", "k": 60},
                  "threshold_objective": "macro_f1",
                  "thresholds": {"bm25": 0.5, "prf": 0.5, "dense": 0.5, "hybrid": 0.5}}
        save_phase3_params(root / "results" / "phase3_params.json", {"sentence": phase3, "paragraph": phase3})
        os.environ["AGREEWISE_ROOT"] = str(root)
        os.environ["AGREEWISE_PRELOAD_MODEL"] = "0"  # the store is fake; never load a real model
        self.at = AppTest.from_file(str(APP), default_timeout=60)

    def tearDown(self):
        os.environ.pop("AGREEWISE_ROOT", None)
        os.environ.pop("AGREEWISE_PRELOAD_MODEL", None)
        self._tmp.cleanup()

    def _html(self):
        return " ".join(str(getattr(e, "proto", e)) for e in self.at.get("html"))

    def test_starts_without_a_question(self):
        self.at.run()
        self.assertFalse(self.at.exception)
        self.assertEqual(len(self.at.selectbox[0].options), 2)  # two policies
        self.assertIn("Type a question", self.at.info[0].value)

    def test_example_question_with_hybrid(self):
        self.at.run()
        self.at.selectbox[0].select(TEST_DOC).run()
        self.at.selectbox(key=f"example_{TEST_DOC}").select("can i delete my data?").run()
        self.assertFalse(self.at.exception)
        self.assertEqual(self.at.text_input(key="question").value, "can i delete my data?")
        self.assertEqual(len(self.at.success), 1)  # top cosine 1.0 >= threshold 0.5
        self.assertIn("<mark", self._html())
        self.assertTrue(any("experts marked 1 sentence" in c.value for c in self.at.caption))
        self.assertTrue(any("⭐" in m.value for m in self.at.markdown))

    def test_typing_own_question_clears_example(self):
        self.at.run()
        self.at.sidebar.selectbox[0].select("bm25").run()  # a new question would need a real model with dense
        self.at.selectbox[0].select(TEST_DOC).run()
        example = self.at.selectbox(key=f"example_{TEST_DOC}")
        example.select("can i delete my data?").run()
        self.at.text_input(key="question").input("do you sell my data").run()
        self.assertFalse(self.at.exception)
        self.assertEqual(self.at.selectbox(key=f"example_{TEST_DOC}").value, "")
        self.assertEqual(self.at.text_input(key="question").value, "do you sell my data")
        self.assertFalse(any(c.value.startswith("This is a PrivacyQA") for c in self.at.caption))
        # Picking an example again still fills the question box.
        self.at.selectbox(key=f"example_{TEST_DOC}").select("can i delete my data?").run()
        self.assertEqual(self.at.text_input(key="question").value, "can i delete my data?")

    def test_close_call_is_flagged(self):
        from agreewise.pipeline import save_phase3_params

        # The example question's top cosine is 1.0, within 5% of a 1.02 threshold.
        phase3 = {"dense_model": "multi-qa-MiniLM", "hybrid": {"lexical": "bm25", "k": 60},
                  "thresholds": {"bm25": 0.5, "prf": 0.5, "dense": 1.02, "hybrid": 1.02}}
        save_phase3_params(Path(self._tmp.name) / "results" / "phase3_params.json",
                           {"sentence": phase3, "paragraph": phase3})
        self.at.run()
        self.at.selectbox[0].select(TEST_DOC).run()
        self.at.selectbox(key=f"example_{TEST_DOC}").select("can i delete my data?").run()
        self.assertFalse(self.at.exception)
        self.assertEqual(len(self.at.warning), 1)  # 1.0 < 1.02: not found, but a close call
        self.assertTrue(any("Close call" in c.value for c in self.at.caption))

    def test_bm25_unanswerable_question(self):
        self.at.run()
        self.at.sidebar.selectbox[0].select("bm25").run()
        self.at.text_input(key="question").input("what is your refund policy").run()
        self.assertFalse(self.at.exception)
        self.assertEqual(len(self.at.warning), 1)  # no shared terms: signal 0 < 0.5
        self.assertNotIn("shown below anyway", self.at.warning[0].value)
        self.assertTrue(any("None of the question's words" in i.value for i in self.at.info))
        self.assertTrue(any("found unanswerable" in c.value for c in self.at.caption))
        self.assertEqual(self.at.selectbox[0].value, TRAIN_DOC)


if __name__ == "__main__":
    unittest.main()
