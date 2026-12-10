"""Phase 5: mark the words of a passage that match the question (used by the app).

A word matches when the tokenizer would turn it into one of the question's terms: lowercased,
not a stopword, Porter-stemmed. So "sharing" in a passage is highlighted for a question that
says "share". Dense retrieval can rank a passage highly without any shared word; such passages
simply have no highlights.
"""

from __future__ import annotations

import html
import re
from typing import Sequence

from .text import STOPWORDS, porter_stem, tokenize

_WORD_RE = re.compile(r"\b[eE]-[mM]ail|[A-Za-z0-9]+")


def match_spans(text: str, question: str) -> list[tuple[int, int]]:
    """Character spans (start, end) of the words in text that match a question term."""
    terms = set(tokenize(question))
    spans = []
    for m in _WORD_RE.finditer(text):
        word = m.group().lower().replace("e-mail", "email")
        if len(word) >= 2 and word not in STOPWORDS and porter_stem(word) in terms:
            spans.append(m.span())
    return spans


def highlight_html(text: str, spans: Sequence[tuple[int, int]], style: str = "") -> str:
    """HTML-escape text and wrap each span (sorted, non-overlapping) in a <mark> element."""
    open_tag = f'<mark style="{html.escape(style)}">' if style else "<mark>"
    parts, position = [], 0
    for start, end in spans:
        parts.append(html.escape(text[position:start]))
        parts.append(open_tag + html.escape(text[start:end]) + "</mark>")
        position = end
    parts.append(html.escape(text[position:]))
    return "".join(parts)
