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


def convert(obj: Any, default: Any, max_depth: int) -> Any:
    """A copy of obj in the JSON data model, with every other value replaced by ``default(value)``, as
    ``json.dumps(default=...)`` does. ``default`` returns a JSON value (which may hold more values to convert)
    or raises TypeError for a value it does not handle."""
    def walk(v: Any, d: int, link: Any) -> Any:
        if isinstance(v, _SCALARS):
            return v
        if d > max_depth:
            raise LimitError(f"Maximum nesting depth exceeded: {d} > {max_depth}")
        if isinstance(v, dict):
            out = {}
            for k, c in v.items():
                if not isinstance(k, str):
                    raise EncodeError(f"object keys must be strings, got {type(k).__name__} {k!r} at {_where(link)}")
                out[k] = walk(c, d + 1, (link, k))
            return out
        if isinstance(v, (list, tuple)):
            return [walk(c, d + 1, (link, i)) for i, c in enumerate(v)]
        try:
            replaced = default(v)
        except TypeError as exc:
            raise EncodeError(f"{type(v).__name__} at {_where(link)} has no JSON form and default() "
                              f"did not convert it: {exc}") from None
        if replaced is v:
            raise EncodeError(f"default() returned the same {type(v).__name__} at {_where(link)}")
        return walk(replaced, d + 1, link)
    return walk(obj, 1, None)


def json_default(value: Any) -> Any:
    """A ready ``default`` for ``jdogo.encode`` (and ``json.dumps``) covering the types applications hold:

    dataclasses (their fields), Pydantic models (``model_dump(mode="json")``), Enum (its value),
    datetime, date and time (ISO 8601), Decimal (an int or float when that is exact, else its digits as a
    string), UUID and paths (as strings), set and frozenset (a list, sorted when the items sort), bytes
    (base64). Anything else raises TypeError."""
    import dataclasses
    import datetime
    import decimal
    import enum
    import uuid
    import pathlib
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    dump = getattr(value, "model_dump", None)
    if callable(dump) and not isinstance(value, type):
        return dump(mode="json")
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, decimal.Decimal):
        if not value.is_finite():
            return float(value)
        if value == value.to_integral_value():
            return int(value)
        f = float(value)
        return f if decimal.Decimal(repr(f)) == value else str(value)
    if isinstance(value, (uuid.UUID, pathlib.PurePath)):
        return str(value)
    if isinstance(value, (set, frozenset)):
        try:
            return sorted(value)
        except TypeError:
            return list(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        import base64
        return base64.b64encode(bytes(value)).decode("ascii")
    raise TypeError(f"{type(value).__name__} is not a type json_default converts")
