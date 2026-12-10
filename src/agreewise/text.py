"""Text normalisation shared by every retrieval method: tokenizer, stopwords, stemmer.

tokenize() lowercases, splits on anything that is not a letter or digit, drops
one-character tokens and stopwords, and applies the Porter stemmer, so that
"sharing", "shared" and "share" all become "share", and "cookies" and "cookie"
both become "cooki".

The Porter stemmer is implemented here (stdlib only) following M. F. Porter,
"An algorithm for suffix stripping", Program 14(3), 1980.
"""

from __future__ import annotations

import re
from functools import lru_cache

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EMAIL_RE = re.compile(r"\be-mail")

# Standard English stopwords (close to NLTK's list), including contraction fragments
# such as "don" and "ll" that the tokenizer produces. Deliberately NOT stopwords,
# because they matter in privacy questions: "out" and "off" ("opt out", "turn off"),
# and "under" ("children under 13").
STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are aren as at be because been
    before being below between both but by can couldn could did didn do does doesn doing
    don down during each few for from further had hadn has hasn have haven having he her
    here hers herself him himself his how i if in into is isn it its itself just ll me
    more most my myself no nor not now of on once only or other our ours ourselves over
    own re same she should shouldn so some such than that the their theirs them
    themselves then there these they this those through to too until up ve very was
    wasn we were weren what when where which while who whom why will with won would
    wouldn you your yours yourself yourselves
    """.split()
)


def tokenize(text: str, stem: bool = True, remove_stopwords: bool = True) -> list[str]:
    """Lowercase, split into letters-and-digits tokens, drop one-character tokens and stopwords,
    and stem: "Do you share my e-mail?" -> ["share", "email"]."""
    text = _EMAIL_RE.sub("email", text.lower())
    tokens = []
    for token in _TOKEN_RE.findall(text):
        if len(token) < 2 or (remove_stopwords and token in STOPWORDS):
            continue
        tokens.append(porter_stem(token) if stem else token)
    return tokens


# ---------------------------------------------------------------------------
# Porter stemmer
# ---------------------------------------------------------------------------


def _is_consonant(word: str, i: int) -> bool:
    ch = word[i]
    if ch in "aeiou":
        return False
    if ch == "y":
        return i == 0 or not _is_consonant(word, i - 1)
    return True


def _measure(stem: str) -> int:
    """Porter's m: the number of vowel-consonant sequences in the form [C](VC)^m[V]."""
    m, i, n = 0, 0, len(stem)
    while i < n and _is_consonant(stem, i):
        i += 1
    while i < n:
        while i < n and not _is_consonant(stem, i):
            i += 1
        if i == n:
            break
        while i < n and _is_consonant(stem, i):
            i += 1
        m += 1
    return m


def _has_vowel(stem: str) -> bool:
    return any(not _is_consonant(stem, i) for i in range(len(stem)))


def _ends_double_consonant(word: str) -> bool:
    return len(word) >= 2 and word[-1] == word[-2] and _is_consonant(word, len(word) - 1)


def _ends_cvc(word: str) -> bool:
    """Porter's *o: ends consonant-vowel-consonant, the last consonant not w, x or y."""
    n = len(word)
    return (
        n >= 3
        and _is_consonant(word, n - 3)
        and not _is_consonant(word, n - 2)
        and _is_consonant(word, n - 1)
        and word[-1] not in "wxy"
    )


_STEP2 = (
    ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
    ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"), ("eli", "e"),
    ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"), ("ator", "ate"),
    ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"), ("ousness", "ous"),
    ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
)
_STEP3 = (
    ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"),
    ("ful", ""), ("ness", ""),
)
_STEP4 = (
    "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent",
    "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
)


def _replace_suffix(word: str, rules) -> str:
    """Steps 2 and 3: the first matching suffix decides; replace it only if m > 0."""
    for suffix, replacement in rules:
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            return stem + replacement if _measure(stem) > 0 else word
    return word


@lru_cache(maxsize=None)
def porter_stem(word: str) -> str:
    """Stem one lowercase word with the original Porter (1980) algorithm."""
    if len(word) <= 2:
        return word
    w = word

    # Step 1a: plurals
    if w.endswith("sses") or w.endswith("ies"):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]

    # Step 1b: -eed, -ed, -ing
    cleanup = False
    if w.endswith("eed"):
        if _measure(w[:-3]) > 0:
            w = w[:-1]
    elif w.endswith("ed") and _has_vowel(w[:-2]):
        w, cleanup = w[:-2], True
    elif w.endswith("ing") and _has_vowel(w[:-3]):
        w, cleanup = w[:-3], True
    if cleanup:
        if w.endswith(("at", "bl", "iz")):
            w += "e"
        elif _ends_double_consonant(w) and w[-1] not in "lsz":
            w = w[:-1]
        elif _measure(w) == 1 and _ends_cvc(w):
            w += "e"

    # Step 1c: y -> i
    if w.endswith("y") and _has_vowel(w[:-1]):
        w = w[:-1] + "i"

    # Steps 2 and 3: map double suffixes to single ones
    w = _replace_suffix(w, _STEP2)
    w = _replace_suffix(w, _STEP3)

    # Step 4: remove suffixes when m > 1
    for suffix in _STEP4:
        if w.endswith(suffix):
            stem = w[: -len(suffix)]
            if _measure(stem) > 1 and (suffix != "ion" or stem.endswith(("s", "t"))):
                w = stem
            break

    # Step 5a: remove a final -e
    if w.endswith("e"):
        stem = w[:-1]
        m = _measure(stem)
        if m > 1 or (m == 1 and not _ends_cvc(stem)):
            w = stem

    # Step 5b: -ll -> -l when m > 1
    if _measure(w) > 1 and _ends_double_consonant(w) and w.endswith("l"):
        w = w[:-1]
    return w
