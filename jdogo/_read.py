"""One reading rule for jdogo.decode(), the HTTP middleware and the CLI.

Text is read as a document (which includes any JSON). The 1.x reader is used only when the
document reader fails *and* the text carries a 1.x marker, so stored 1.x data keeps loading while
malformed input raises an error instead of turning into invented values.
"""
from __future__ import annotations

import re
from typing import Any

from ._v1 import decode as _v1_decode
from ._doc import decode as _doc_decode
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


def read(text: str) -> Any:
    if text.startswith("﻿"):
        text = text[1:]
    if text.lstrip(" \t\r\n").startswith("!JDOGO/2"):
        return _typed_decode(text)
    try:
        return _doc_decode(text)
    except (ValueError, IndexError, KeyError, TypeError):
        if looks_v1(text):
            return _v1_decode(text)
        raise
