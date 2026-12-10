"""Checks on the real PrivacyQA files; skipped until scripts/download_privacyqa.py has run.
(DownloadFailureTest, at the end, runs offline and always.)

The other tests use small synthetic files. These guard against two things they cannot see:
a different copy of the data (the checksums), and a loader change that silently alters the
corpus every reported number is computed on (the published statistics).
"""

import importlib.util
import io
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from agreewise.data import load_privacyqa

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "privacyqa"
HAVE_DATA = all((RAW_DIR / f"policy_{split}_data.csv").exists() for split in ("train", "test"))


def _download_script():
    spec = importlib.util.spec_from_file_location("download_privacyqa", PROJECT_ROOT / "scripts" / "download_privacyqa.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(HAVE_DATA, "run scripts/download_privacyqa.py first")
class RealDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        policies, questions = load_privacyqa(RAW_DIR)
        cls.policies = {s: [p for p in policies.values() if p.split == s] for s in ("train", "test")}
        cls.questions = {s: [q for q in questions if q.split == s] for s in ("train", "test")}

    def test_files_match_pinned_checksums(self):
        download = _download_script()
        for name, (_, expected) in download.FILES.items():
            with self.subTest(file=name):
                self.assertEqual(download.sha256(RAW_DIR / name), expected)

    def test_published_split_sizes(self):
        self.assertEqual({s: len(p) for s, p in self.policies.items()}, {"train": 27, "test": 8})
        self.assertEqual({s: len(q) for s, q in self.questions.items()}, {"train": 1350, "test": 400})
        sizes = [len(p.sentences) for split in self.policies.values() for p in split]
        self.assertEqual((min(sizes), max(sizes)), (16, 427))

    def test_answerable_questions_per_rule(self):
        def answerable(split, rule):
            return sum(q.is_answerable(rule) for q in self.questions[split])

        # Train has one annotator, so both rules agree (425 unanswerable, 31.5%).
        self.assertEqual((answerable("train", "any"), answerable("train", "majority")), (925, 925))
        # Test: 34 unanswerable (8.5%) under "any", 128 (32.0%) under "majority".
        self.assertEqual((answerable("test", "any"), answerable("test", "majority")), (366, 272))

    def test_shortest_test_policy(self):
        # Basis of the short-policy analysis in results/evaluation.md (section 6).
        shortest = min(self.policies["test"], key=lambda p: len(p.sentences))
        self.assertTrue(shortest.name.startswith("TickTick"))
        self.assertEqual(len(shortest.sentences), 25)

    def test_opp_categories_attached(self):
        with_category = {s: sum(bool(q.categories) for q in qs) for s, qs in self.questions.items()}
        self.assertEqual(with_category, {"train": 1101, "test": 325})


class DownloadFailureTest(unittest.TestCase):
    def test_no_connection_gives_a_message_not_a_traceback(self):
        download = _download_script()
        error = urllib.error.URLError("no connection")
        with tempfile.TemporaryDirectory() as out, mock.patch.object(download.urllib.request, "urlretrieve",
                                                                      side_effect=error):
            stderr = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
                code = download.main(["--out", out])
            self.assertEqual(code, 1)
            self.assertIn("could not download it (no connection)", stderr.getvalue())
            self.assertIn("Check the internet connection", stderr.getvalue())
            self.assertEqual(list(Path(out).iterdir()), [])  # no partial files left behind


if __name__ == "__main__":
    unittest.main()
