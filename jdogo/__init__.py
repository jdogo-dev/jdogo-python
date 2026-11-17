"""
JDogo: Ultra-compact, LLM-optimized serialization format and context management SDK.
"""

from typing import Any, IO
import io

from .compact import encode as compact_encode, decode as compact_decode
from .typed import encode as typed_encode, decode as typed_decode
from .doc import encode as doc_encode, decode as doc_decode
from .streaming import JDogoStreamReader, JDogoStreamWriter
from . import doc
from .optimizer import estimate_tokens, calculate_savings, optimize_prompt, wrap_tool_call, JDOGO_LLM_INSTRUCTION
from .adapters import JDogoDocumentCompressor, JDogoOutputParser, wrap_tool_function, jdogo_tool, from_dataframe, to_dataframe

__version__ = "2.0.0"

def dumps(obj: Any, mode: str = "compact") -> str:
    """Serialize obj to a JDogo formatted str."""
    if mode.lower() == "typed":
        return typed_encode(obj)
    return compact_encode(obj)

def loads(s: str) -> Any:
    """Deserialize s (a str instance containing a JDogo document) to a Python object."""
    if s.strip().startswith("!JDOGO/2"):
        return typed_decode(s)
    return compact_decode(s)

def dump(obj: Any, fp: IO[str], mode: str = "compact") -> None:
    """Serialize obj as a JDogo formatted stream to fp."""
    fp.write(dumps(obj, mode=mode))

def load(fp: IO[str]) -> Any:
    """Deserialize fp to a Python object."""
    return loads(fp.read())

__all__ = [
    "dumps",
    "loads",
    "dump",
    "load",
    "compact_encode",
    "compact_decode",
    "doc_encode",
    "doc_decode",
    "doc",
    "typed_encode",
    "typed_decode",
    "estimate_tokens",
    "calculate_savings",
    "optimize_prompt",
    "wrap_tool_call",
    "JDOGO_LLM_INSTRUCTION",
    "JDogoDocumentCompressor",
    "JDogoOutputParser",
    "wrap_tool_function",
    "JDogoStreamReader",
    "JDogoStreamWriter",
    "jdogo_tool",
    "from_dataframe",
    "to_dataframe",
]
