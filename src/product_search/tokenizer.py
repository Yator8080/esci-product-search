"""A deliberately simple tokenizer: lowercase, split on non-alphanumerics, drop stopwords."""

from __future__ import annotations

import re

# \w is Unicode-aware, so this keeps German umlauts (ä, ö, ü, ß) intact.
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

STOPWORDS = frozenset(
    """a an and are as at be by for from has in is it its of on or that the to was
    were will with""".split()
)


def tokenize(text: str | None) -> list[str]:
    if not text:
        return []
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]
