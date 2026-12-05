"""One reading rule for jdogo.decode(), the HTTP middleware and the CLI.

Text is read as a document (which includes any JSON). The 1.x reader is used only when the
document reader fails *and* the text carries a 1.x marker, so stored 1.x data keeps loading while
malformed input raises an error instead of turning into invented values.
"""
from __future__ import annotations

import re
from typing import Any

from ._v1 import decode as _v1_decode
from ._doc import DEFAULT_MAX_EXPANSION, decode as _doc_decode
from ._errors import LimitError
from ._typed import decode as _typed_decode

_V1_OBJECT = re.compile(r"\{[^{}:\"]*=")  # 1.x object literal: {key=value}, never ':' between key and value


def looks_v1(text: str) -> bool:
    """Whether text carries a marker only the 1.x format writes: a '@' header with '|'-separated
    rows, a {key=value} object, or the special headers '@', '@empty[]' and '@nulls[n]'."""
    s = text.lstrip("﻿ \t\r\n")
    if not s.startswith("@"):
        return False
    first, _, rest = s.partition("\n")
    first = first.rstrip("\r")
    if first == "@" or first.startswith("@empty[]") or first.startswith("@nulls["):
        return True
    return "|" in rest or bool(_V1_OBJECT.search(rest))


def read(text: str, max_depth: int = 64, max_collection: int = 100_000,
         max_expansion: int = DEFAULT_MAX_EXPANSION) -> Any:
    if text.startswith("﻿"):
        text = text[1:]
    if text.lstrip(" \t\r\n").startswith("!JDOGO/2"):
        return _typed_decode(text, max_collection_size=max_collection)
    try:
        return _doc_decode(text, max_depth, max_collection, max_expansion)
    except LimitError:
        raise  # a safety limit is the answer, not a sign of 1.x text
    except (ValueError, IndexError, KeyError, TypeError):
        if looks_v1(text):
            return _v1_decode(text, max_depth=max_depth, max_collection_size=max_collection)
        raise
