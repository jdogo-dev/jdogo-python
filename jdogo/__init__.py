"""
JDogo: send your data to a language model in fewer tokens, and get answers you can check.

The stable core (the same five calls in every JDogo SDK):

    encode(data)               data -> JDogo text, lossless
    decode(text)               JDogo text (or JSON) -> data
    optimize(data)             the cheapest lossless text for a prompt, with a receipt
    ask(question, rows, llm)   an answer computed over your rows, with an independent check
    on_receipt(listener)       one listener for every optimize() receipt

Everything else lives in modules with a stability level: ``jdogo.stream``, ``jdogo.dataframe`` and
``jdogo.integrations`` (stable), ``jdogo.compute`` and ``jdogo.prompt`` (beta), ``jdogo.experimental``.
"""

__version__ = "3.0.0"

from typing import IO as _IO, Any as _Any, Callable as _Callable, Optional as _Optional

from ._errors import JDogoError, DecodeError, EncodeError, LimitError
from ._value import prepare as _prepare, convert as _convert, json_default
from ._optimizer import optimize, on_receipt, OptimizeResult, Receipt
from ._ai import ask, AskResult

MAX_DEPTH = 64

_MODES = ("compact", "readable", "typed")


def encode(obj: _Any, *, mode: str = "compact", time_deltas: bool = False,
           default: _Optional[_Callable[[_Any], _Any]] = None) -> str:
    """Write ``obj`` as JDogo text. Every value reads back exactly with ``decode``.

    ``obj`` is a JSON value: dicts with string keys, lists (and tuples, written as lists), strings,
    numbers, booleans and None. Anything else (a set, a date, a Decimal, bytes, a non-string key)
    raises ``EncodeError`` instead of being turned into a string.

    default: called for any other value, as in ``json.dumps``; it returns a JSON value or raises
    TypeError. ``jdogo.json_default`` covers dataclasses, Pydantic models, Enum, dates, Decimal, UUID,
    sets, bytes and paths: ``jdogo.encode(rows, default=jdogo.json_default)``.

    mode: "compact" (default, the smallest text), "readable" (full keys and values, for logs) or
    "typed" (the compact text after a '!JDOGO/2 @doc' line, for readers that want a marker).

    time_deltas (compact only): write columns of UTC timestamps as '+t' differences. Readers
    before spec 2.2 (JDogo 2.3) reject such text.
    """
    m = mode.lower()
    if m not in _MODES:
        raise ValueError(f"unknown mode {mode!r}: use compact, readable or typed")
    if time_deltas and m != "compact":
        raise ValueError("time_deltas works with mode='compact' only")
    obj = _convert(obj, default, MAX_DEPTH) if default is not None else _prepare(obj, MAX_DEPTH)
    if m == "typed":
        from ._typed import encode as typed_encode
        return typed_encode(obj)
    if m == "readable":
        from ._legible import encode_legible_keys
        return encode_legible_keys(obj)
    from ._doc import encode as doc_encode
    return doc_encode(obj, time_deltas=time_deltas)


MAX_COLLECTION = 100_000
MAX_EXPANSION = 50_000_000


def decode(text: str, *, max_depth: int = MAX_DEPTH, max_collection: int = MAX_COLLECTION,
           max_expansion: int = MAX_EXPANSION) -> _Any:
    """Read JDogo text back to Python values: compact, readable and typed text, any JSON, and text
    written by JDogo 1.x. Anything else raises ``DecodeError``; nothing is guessed.

    The limits guard against hostile input and raise ``LimitError``: ``max_depth`` nested lists and
    objects, ``max_collection`` items in one list or rows in one table, and ``max_expansion`` characters
    copied by column constants, dictionaries, prefixes, suffixes and ``^`` cells (spec 2.3.2). Raise them
    for large trusted data."""
    from ._read import read
    try:
        return read(text, max_depth, max_collection, max_expansion)
    except JDogoError:
        raise
    except (ValueError, IndexError, KeyError, TypeError) as exc:
        raise DecodeError(str(exc)) from exc


def dump(obj: _Any, fp: _IO[str], *, mode: str = "compact", time_deltas: bool = False,
         default: _Optional[_Callable[[_Any], _Any]] = None) -> None:
    """``encode`` to a text file."""
    fp.write(encode(obj, mode=mode, time_deltas=time_deltas, default=default))


def load(fp: _IO[str], *, max_depth: int = MAX_DEPTH, max_collection: int = MAX_COLLECTION,
         max_expansion: int = MAX_EXPANSION) -> _Any:
    """``decode`` from a text file."""
    return decode(fp.read(), max_depth=max_depth, max_collection=max_collection, max_expansion=max_expansion)


__all__ = [
    "encode",
    "decode",
    "optimize",
    "ask",
    "on_receipt",
    "dump",
    "load",
    "OptimizeResult",
    "Receipt",
    "AskResult",
    "JDogoError",
    "DecodeError",
    "EncodeError",
    "LimitError",
    "MAX_DEPTH",
    "MAX_COLLECTION",
    "MAX_EXPANSION",
    "json_default",
]
