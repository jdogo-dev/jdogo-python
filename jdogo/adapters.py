"""
AI Framework Adapters & Analytics Bridge for JDogo Python SDK.
Integrations compatible with LangChain, LlamaIndex, OpenAI tool calling, Pandas, and Polars.
"""

from typing import Any, List, Dict, Union, Optional, Callable
import json
from .compact import encode as compact_encode, decode as compact_decode
from .typed import encode as typed_encode, decode as typed_decode
from .doc import encode as doc_encode, decode as doc_decode
from .optimizer import JDOGO_LLM_INSTRUCTION, estimate_tokens

class JDogoDocumentCompressor:
    """
    Compresses retrieved RAG document lists into an ultra-compact tabular JDogo representation.
    Reduces prompt context overhead by 40-70% compared to raw JSON or text blocks.
    """

    def __init__(self, mode: str = "compact", include_instruction: bool = True):
        self.mode = mode
        self.include_instruction = include_instruction

    def compress_documents(self, documents: List[Union[Dict[str, Any], Any]]) -> str:
        if not documents:
            return ""

        extracted = []
        for doc in documents:
            if isinstance(doc, dict):
                extracted.append(doc)
            elif hasattr(doc, "page_content"):
                item = {"content": getattr(doc, "page_content", "")}
                if hasattr(doc, "metadata") and isinstance(doc.metadata, dict):
                    item.update(doc.metadata)
                extracted.append(item)
            else:
                extracted.append({"value": str(doc)})

        if self.mode == "compact":
            payload = compact_encode(extracted)
        elif self.mode == "typed":
            payload = typed_encode(extracted)
        else:
            payload = doc_encode(extracted)

        if self.include_instruction:
            return f"{JDOGO_LLM_INSTRUCTION}\n\n[Retrieved Context]:\n{payload}"
        return payload

class JDogoOutputParser:
    """
    Instructs LLMs to generate responses in JDogo format and parses them back into native Python dictionaries.
    """

    def __init__(self, fields: Optional[List[str]] = None, mode: str = "compact"):
        self.fields = fields
        self.mode = mode

    def get_format_instructions(self) -> str:
        sep = "|" if self.mode == "compact" else ","
        if self.fields:
            fields_str = ",".join(self.fields)
            return (
                f"{JDOGO_LLM_INSTRUCTION}\n"
                f"Your response MUST start with the header '@{fields_str}' on the first line, "
                f"followed by data rows separated by '{sep}'. Do not include markdown fences or explanation."
            )
        return (
            f"{JDOGO_LLM_INSTRUCTION}\n"
            f"Your response MUST start with '@col1,col2,...' followed by data rows separated by '{sep}'. "
            f"Do not include markdown code fences or conversational prose."
        )

    def parse(self, text: str) -> List[Dict[str, Any]]:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 2 and lines[-1].startswith("```"):
                cleaned = "\n".join(lines[1:-1]).strip()

        try:
            if "|" in cleaned:
                result = compact_decode(cleaned)
            else:
                result = doc_decode(cleaned)
        except Exception:
            result = compact_decode(cleaned)

        if isinstance(result, list):
            return result
        elif isinstance(result, dict):
            return [result]
        return []

def jdogo_tool(fn: Optional[Callable[..., Any]] = None, *, include_instruction: bool = False):
    """
    Decorator for agent tools and database functions. Automatically transforms returned
    lists of dicts, tables, or DataFrames into compact JDogo document format.
    """
    def decorator(func: Callable[..., Any]):
        def wrapper(*args, **kwargs) -> str:
            res = func(*args, **kwargs)
            if hasattr(res, "to_dict"):
                try:
                    res = res.to_dict(orient="records")
                except TypeError:
                    pass
            elif hasattr(res, "to_dicts"):
                res = res.to_dicts()

            if isinstance(res, (list, dict)):
                encoded = doc_encode(res)
                if include_instruction:
                    return f"{JDOGO_LLM_INSTRUCTION}\n{encoded}"
                return encoded
            return str(res)
        wrapper.__name__ = func.__name__
        wrapper.__doc__ = func.__doc__
        wrapper._is_jdogo_tool = True
        return wrapper

    if fn is not None:
        return decorator(fn)
    return decorator

def wrap_tool_function(tool_fn: Optional[Callable[..., Any]] = None, *, mode: str = "compact") -> Any:
    def decorator(func: Callable[..., Any]):
        def wrapper(*args, **kwargs) -> str:
            res = func(*args, **kwargs)
            if hasattr(res, "to_dict"):
                try:
                    res = res.to_dict(orient="records")
                except TypeError:
                    pass
            elif hasattr(res, "to_dicts"):
                res = res.to_dicts()

            if isinstance(res, (list, dict)):
                if mode == "compact":
                    return compact_encode(res)
                elif mode == "typed":
                    return typed_encode(res)
                return doc_encode(res)
            return str(res)
        wrapper.__name__ = func.__name__
        wrapper.__doc__ = func.__doc__
        wrapper._is_jdogo_tool = True
        return wrapper

    if tool_fn is not None:
        return decorator(tool_fn)
    return decorator

def from_dataframe(df: Any) -> str:
    """Serializes a Pandas, Polars, or Arrow DataFrame to compact JDogo text."""
    if hasattr(df, "to_dict"):
        try:
            return doc_encode(df.to_dict(orient="records"))
        except TypeError:
            return doc_encode(df.to_dict())
    if hasattr(df, "to_dicts"):
        return doc_encode(df.to_dicts())
    raise ValueError("Expected a DataFrame with .to_dict() or .to_dicts() method")

def to_dataframe(text: str, library: str = "pandas") -> Any:
    """Deserializes a JDogo document directly into a Pandas or Polars DataFrame."""
    rows = doc_decode(text)
    if not isinstance(rows, list):
        rows = [rows]
    if library.lower() == "polars":
        import polars as pl
        return pl.DataFrame(rows)
    import pandas as pd
    return pd.DataFrame(rows)
