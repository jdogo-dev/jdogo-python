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

__version__ = "3.0.0.dev0"

from typing import IO as _IO, Any as _Any

from ._errors import JDogoError, DecodeError, LimitError
from ._optimizer import optimize, on_receipt, OptimizeResult, Receipt
from ._ai import ask, AskResult

MAX_DEPTH = 64

_MODES = ("compact", "readable", "typed")


def _check_depth(obj: _Any, max_depth: int = MAX_DEPTH) -> None:
    """Refuse values nested deeper than every JDogo decoder reads, so encode never writes
    text that decode (or Java, or TypeScript) would reject."""
    stack = [(obj, 1)]
    while stack:
        v, d = stack.pop()
        if isinstance(v, dict):
            children = v.values()
        elif isinstance(v, (list, tuple)):
            children = v
        else:
            continue
        if d > max_depth:
            raise LimitError(f"Maximum nesting depth exceeded: {d} > {max_depth}")
        stack.extend((c, d + 1) for c in children)


def encode(obj: _Any, *, mode: str = "compact", time_deltas: bool = False) -> str:
    """Write ``obj`` as JDogo text. Every value reads back exactly with ``decode``.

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
    _check_depth(obj)
    if m == "typed":
        from ._typed import encode as typed_encode
        return typed_encode(obj)
    if m == "readable":
        from ._legible import encode_legible_keys
        return encode_legible_keys(obj)
    from ._doc import encode as doc_encode
    return doc_encode(obj, time_deltas=time_deltas)


def decode(text: str) -> _Any:
    """Read JDogo text back to Python values: compact, readable and typed text, any JSON, and text
    written by JDogo 1.x. Anything else raises ``DecodeError``; nothing is guessed."""
    from ._read import read
    try:
        return read(text)
    except JDogoError:
        raise
    except (ValueError, IndexError, KeyError, TypeError) as exc:
        raise DecodeError(str(exc)) from exc


def dump(obj: _Any, fp: _IO[str], *, mode: str = "compact", time_deltas: bool = False) -> None:
    """``encode`` to a text file."""
    fp.write(encode(obj, mode=mode, time_deltas=time_deltas))


def load(fp: _IO[str]) -> _Any:
    """``decode`` from a text file."""
    return decode(fp.read())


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
    "LimitError",
    "MAX_DEPTH",
]
