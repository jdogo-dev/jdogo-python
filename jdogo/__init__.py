"""
JDogo: Ultra-compact, LLM-optimized serialization format and context management SDK.
"""

__version__ = "2.3.0"

from typing import Any, IO
import io

from .compact import encode as compact_encode, decode as compact_decode
from .typed import encode as typed_encode, decode as typed_decode
from .doc import encode as doc_encode, decode as doc_decode, iter_decode
from .streaming import JDogoStreamReader, JDogoStreamWriter
from . import doc
from . import context
from . import providers
from . import legible
from .legible import encode_legible_keys, encode_legible_keys_dense, instruction_for, format_prompt, is_plain_table
from .optimizer import (
    estimate_tokens, calculate_savings, optimize_prompt, wrap_tool_call,
    JDOGO_LLM_INSTRUCTION, optimize, OptimizationResult, on_receipt
)
from .adapters import (
    JDogoDocumentCompressor, JDogoOutputParser, wrap_tool_function, jdogo_tool,
    from_dataframe, to_dataframe, dataframe_to_schema_card, JDogoAccessor, register_pandas_accessor
)
from .ai import (
    get_system_prompt_header, wrap_tool_output, compress_context,
    STANDARD_JDOGO_SYSTEM_PROMPT, format_query_prompt, parse_grounded_answer,
    is_count_question, ground,
    format_compute_prompt, format_routing_prompt, parse_compute_answer, run_compute,
    COMPUTE_INSTRUCTION, COMPUTE_ROUTING_INSTRUCTION, is_need_rows, is_group_by_query,
    ask, AskResult
)
from .compute import verify_result
from .middleware import jdogo_response, jdogo_flask_response, JDogoFastAPIMiddleware
def cli_main():
    """CLI entrypoint."""
    from .cli import main
    return main()

MAX_DEPTH = 64

def _check_depth(obj: Any, max_depth: int = MAX_DEPTH) -> None:
    """Refuse values nested deeper than every JDogo decoder reads, so dumps never writes
    text that loads (or Java, or TypeScript) would reject."""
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
            raise ValueError(f"Maximum recursion depth exceeded: {d} > {max_depth}")
        stack.extend((c, d + 1) for c in children)

def dumps(obj: Any, mode: str = "compact", time_deltas: bool = False) -> str:
    """Serialize obj to JDogo text.

    mode: "compact" (default, the lossless document format, same as doc_encode and Java's
    DocCodec.encode), "typed" (!JDOGO/2), "readable" (full keys and values) or "v1" (the older
    1.x pipe-delimited format, kept only for systems that still read it; it is not lossless).

    time_deltas (compact mode only, spec 2.2): write columns of canonical UTC timestamps as '+t'
    differences. Readers on spec 2.1 reject such documents; enable it once every reader is on 2.2.
    """
    m = mode.lower()
    if m not in ("v1", "legacy"):
        _check_depth(obj)
    if m == "typed":
        return typed_encode(obj)
    if m == "readable":
        return encode_legible_keys(obj)
    if m in ("v1", "legacy"):
        return compact_encode(obj)
    if m != "compact":
        raise ValueError(f"unknown mode {mode!r}: use compact, typed, readable or v1")
    return doc_encode(obj, time_deltas=time_deltas)

def encode_readable(obj: Any) -> str:
    """Readable JDogo: full key names and full values, with no deltas, hoisted prefixes or ditto marks.
    Larger than doc_encode, but easy to read in logs. Decode it with doc_decode. Same output as the
    Java (DocCodec.encodeLegibleKeys) and TypeScript (encodeReadable) SDKs."""
    return encode_legible_keys(obj)

def loads(s: str, format: str = "auto") -> Any:
    """Deserialize JDogo text to a Python object.

    format "auto" (default) reads typed (!JDOGO/2) and document text (which includes any JSON).
    Text written by 1.x still loads: when it is not a valid document and carries a 1.x marker
    (a '@' header with '|'-separated rows), the 1.x reader is used. Anything else that does not
    parse raises ValueError; it is never turned into made-up values. Pass "v1" to force the 1.x reader, or "doc" to refuse anything but the document format.
    """
    f = format.lower()
    if f in ("v1", "legacy"):
        return compact_decode(s)
    if f == "doc":
        return doc_decode(s[1:] if s.startswith("\ufeff") else s)
    if f != "auto":
        raise ValueError(f"unknown format {format!r}: use auto, doc or v1")
    from ._read import read
    return read(s)

def dump(obj: Any, fp: IO[str], mode: str = "compact") -> None:
    """Serialize obj as a JDogo formatted stream to fp."""
    fp.write(dumps(obj, mode=mode))

def load(fp: IO[str]) -> Any:
    """Deserialize fp to a Python object."""
    return loads(fp.read())

encode = dumps
decode = loads

def to_columnar_dict(text: str) -> dict:
    """Parses JDogo text directly into a columnar dictionary {col_name: [values]}."""
    rows = loads(text)
    if not rows or not isinstance(rows, list) or not isinstance(rows[0], dict):
        return {}
    cols = list(rows[0].keys())
    res = {c: [] for c in cols}
    for r in rows:
        for c in cols:
            res[c].append(r.get(c))
    return res

def to_pandas(text: str):
    """Converts JDogo text directly into a Pandas DataFrame if pandas is installed."""
    import pandas as pd
    return pd.DataFrame(to_columnar_dict(text))

__all__ = [
    "dumps",
    "loads",
    "encode",
    "decode",
    "dump",
    "load",
    "to_columnar_dict",
    "to_pandas",
    "compact_encode",
    "encode_readable",
    "compact_decode",
    "doc_encode",
    "doc_decode",
    "doc",
    "context",
    "providers",
    "typed_encode",
    "typed_decode",
    "estimate_tokens",
    "calculate_savings",
    "optimize_prompt",
    "wrap_tool_call",
    "optimize",
    "on_receipt",
    "OptimizationResult",
    "JDOGO_LLM_INSTRUCTION",
    "JDogoDocumentCompressor",
    "JDogoOutputParser",
    "wrap_tool_function",
    "JDogoStreamReader",
    "JDogoStreamWriter",
    "jdogo_tool",
    "from_dataframe",
    "to_dataframe",
    "get_system_prompt_header",
    "wrap_tool_output",
    "compress_context",
    "STANDARD_JDOGO_SYSTEM_PROMPT",
    "format_query_prompt",
    "parse_grounded_answer",
    "is_count_question",
    "ground",
    "format_compute_prompt",
    "parse_compute_answer",
    "run_compute",
    "verify_result",
    "jdogo_response",
    "jdogo_flask_response",
    "JDogoFastAPIMiddleware",
    "cli_main",
]

