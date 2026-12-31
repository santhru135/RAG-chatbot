"""Shared tokenisation used by BM25, lexical coverage, snippets and the hashing embedder."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the and or but if then else of to in on at by for with about against between into
    through during before after above below from up down out off over under again further once
    here there when where why how all any both each few more most other some such no nor not only
    own same so than too very can will just should now is are was were be been being have has had
    having do does did doing i me my we our you your he him his she her it its they them their what
    which who whom this that these those am would could may might must shall also please tell give
    show explain describe many much""".split()
)

# \w misses combining vowel signs in Indic scripts (they are category Mn/Mc), which would split
# e.g. Tamil words into fragments. Include combining diacritics and the Indic blocks explicitly.
_WORD = re.compile(r"[\w\u0300-\u036f\u0900-\u0dff]+", re.UNICODE)


def stem(token: str) -> str:
    """Very light English stemmer: plurals and common verb endings. Deterministic and cheap."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("es") and not token.endswith(("ses", "ees")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str, *, drop_stopwords: bool = False) -> list[str]:
    """Lower-case word tokens, stemmed; optionally without stopwords."""
    tokens = [t for t in _WORD.findall(text.lower()) if not (len(t) == 1 and t.isascii() and t.isalpha())]
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t) for t in tokens]
