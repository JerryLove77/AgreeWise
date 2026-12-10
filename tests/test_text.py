"""Check tokenization and the Porter stemmer against the published examples."""

import unittest

from agreewise.text import porter_stem, tokenize

# Examples from Porter (1980), one or more per rule.
PORTER_EXAMPLES = {
    # step 1a
    "caresses": "caress", "ponies": "poni", "ties": "ti", "caress": "caress", "cats": "cat",
    # step 1b
    "feed": "feed", "agreed": "agre", "plastered": "plaster", "bled": "bled", "motoring": "motor",
    "sing": "sing", "conflated": "conflat", "troubled": "troubl", "sized": "size", "hopping": "hop",
    "tanned": "tan", "falling": "fall", "hissing": "hiss", "fizzed": "fizz", "failing": "fail",
    "filing": "file",
    # step 1c
    "happy": "happi", "sky": "sky",
    # steps 2-5 (full stemming of each word)
    "relational": "relat", "conditional": "condit", "rational": "ration", "valenci": "valenc",
    "digitizer": "digit", "operator": "oper", "generalization": "gener", "oscillators": "oscil",
    "electrical": "electr", "hopeful": "hope", "goodness": "good", "adjustment": "adjust",
    "adoption": "adopt", "controlling": "control", "rolling": "roll",
}

# Words from privacy policies whose variants should share a stem.
SAME_STEM = [
    ("share", "shared", "sharing", "shares"),
    ("cookie", "cookies"),
    ("delete", "deleted", "deleting", "deletion"),
    ("advertise", "advertising", "advertisers"),
    ("party", "parties"),
    ("location", "locate", "located"),
    ("address", "addresses"),
]


class PorterStemmerTest(unittest.TestCase):
    def test_published_examples(self):
        for word, expected in PORTER_EXAMPLES.items():
            with self.subTest(word=word):
                self.assertEqual(porter_stem(word), expected)

    def test_privacy_word_variants_share_a_stem(self):
        for group in SAME_STEM:
            with self.subTest(group=group):
                self.assertEqual(len({porter_stem(w) for w in group}), 1, [porter_stem(w) for w in group])

    def test_short_words_unchanged(self):
        self.assertEqual(porter_stem("is"), "is")
        self.assertEqual(porter_stem("us"), "us")


class TokenizeTest(unittest.TestCase):
    def test_default_pipeline(self):
        self.assertEqual(
            tokenize("We may share your e-mail address with Third Parties."),
            ["mai", "share", "email", "address", "third", "parti"],
        )

    def test_keeps_meaningful_function_words(self):
        self.assertEqual(tokenize("How do I opt out?"), ["opt", "out"])
        self.assertIn("under", tokenize("children under 13"))

    def test_options(self):
        self.assertEqual(tokenize("Sharing my data", stem=False), ["sharing", "data"])
        self.assertEqual(tokenize("Sharing my data", remove_stopwords=False), ["share", "my", "data"])

    def test_empty_and_punctuation(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("... !!! a"), [])


if __name__ == "__main__":
    unittest.main()
