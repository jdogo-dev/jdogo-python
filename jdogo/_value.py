"""The values encode() and optimize() accept: exactly the JSON data model, as json.dumps writes it.

dict (string keys), list, tuple (written as a list, as json.dumps does), str, int, float, bool and None.
NaN and the infinities are written null. Anything else raises EncodeError, naming the type and where it
is, instead of being turned into a string: JDogo promises the value back exactly, and a set, a date or a
Decimal would come back as something else.
"""
from __future__ import annotations

from typing import Any, List, Tuple

from ._errors import EncodeError, LimitError

_SCALARS = (str, int, float, bool, type(None))


def _where(link: Any) -> str:
    keys = []
    while link is not None:
        link, key = link
        keys.append(key)
    out = "$"
    for p in reversed(keys):
        out += f"[{p}]" if isinstance(p, int) else f"[{p!r}]"
    return out


def prepare(obj: Any, max_depth: int) -> Any:
    """Check obj against the JSON data model and the depth limit. Returns obj, or a copy with tuples
    turned into lists when it holds any. The path to a value is kept as a (parent, key) chain and only
    spelled out for an error, so a large table costs one pass and no extra lists."""
    has_tuple = False
    stack: List[Tuple[Any, int, Any]] = [(obj, 1, None)]
    pop, push = stack.pop, stack.append
    while stack:
        v, d, link = pop()
        if isinstance(v, _SCALARS):
            continue
        if isinstance(v, dict):
            if d > max_depth:
                raise LimitError(f"Maximum nesting depth exceeded: {d} > {max_depth}")
            for k, c in v.items():
                if not isinstance(k, str):
                    raise EncodeError(f"object keys must be strings, got {type(k).__name__} {k!r} at {_where(link)}")
                if not isinstance(c, _SCALARS):
                    push((c, d + 1, (link, k)))
        elif isinstance(v, (list, tuple)):
            if d > max_depth:
                raise LimitError(f"Maximum nesting depth exceeded: {d} > {max_depth}")
            if isinstance(v, tuple):
                has_tuple = True
            for i, c in enumerate(v):
                if not isinstance(c, _SCALARS):
                    push((c, d + 1, (link, i)))
        else:
            raise EncodeError(f"{type(v).__name__} at {_where(link)} has no JSON form; convert it first "
                              f"(for example a date to an ISO string, a set to a list, a Decimal to str or float)")
    return _untuple(obj) if has_tuple else obj


def _untuple(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _untuple(c) for k, c in v.items()}
    if isinstance(v, (list, tuple)):
        return [_untuple(c) for c in v]
    return v
