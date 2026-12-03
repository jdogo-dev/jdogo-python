"""
AI Framework Adapters & Analytics Bridge for JDogo Python SDK.
Integrations compatible with LangChain, LlamaIndex, OpenAI tool calling, Pandas, and Polars.
"""

from typing import Any, List, Dict, Union, Optional, Callable
import json
from .compact import encode as compact_encode, decode as compact_decode
from .typed import encode as typed_encode, decode as typed_decode
from .legible import encode_legible_keys, instruction_for
from .doc import encode as doc_encode, decode as doc_decode
from .optimizer import JDOGO_LLM_INSTRUCTION, estimate_tokens
from .compute import generate_schema_card, COMPUTE_ROUTING_INSTRUCTION


# Describes the 2.x document for models that read or write it (the pipe-format text is JDOGO_LLM_INSTRUCTION, for 'v1')
DOC_INSTRUCTION = (
    "Data is in JDogo: the first line, after '@', names the columns; each following line is one row with "
    "comma-separated cells in that order. '~' is null. 'col=V' in the header means every row has value V."
)

class JDogoDocumentCompressor:
    """
    Compresses retrieved RAG document lists into an ultra-compact tabular JDogo representation
    or a hoisted Schema Card. Reduces prompt context overhead by 40-90% compared to raw JSON.
    """

    def __init__(self, mode: str = "auto", include_instruction: bool = True):
        # 'auto' (default): the prompt layout measured in live runs; 'compact': the 2.x document;
        # 'typed'; 'schema_card'; 'v1': the old pipe format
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

        if self.mode == "schema_card":
            card = generate_schema_card(extracted)
            if self.include_instruction:
                return f"{COMPUTE_ROUTING_INSTRUCTION}\n\n[Retrieved Schema Card]:\n{card}"
            return card
        elif self.mode in ("auto", "legible"):
            payload = encode_legible_keys(extracted)
            if self.include_instruction:
                instr = instruction_for(payload)
                return f"{instr}\n\n[Retrieved Context]:\n{payload}" if instr else f"[Retrieved Context]:\n{payload}"
            return payload
        elif self.mode == "v1":
            payload = compact_encode(extracted)
            if self.include_instruction:
                return f"{JDOGO_LLM_INSTRUCTION}\n\n[Retrieved Context]:\n{payload}"
            return payload
        elif self.mode == "typed":
            payload = typed_encode(extracted)
        else:
            payload = doc_encode(extracted)

        if self.include_instruction:
            return f"{DOC_INSTRUCTION}\n\n[Retrieved Context]:\n{payload}"
        return payload

class JDogoOutputParser:
    """
    Instructs LLMs to generate responses in JDogo format and parses them back into native Python dictionaries.
    """

    def __init__(self, fields: Optional[List[str]] = None, mode: str = "compact"):
        self.fields = fields
        self.mode = mode

    def get_format_instructions(self) -> str:
        if self.mode == "v1":
            sep = "|"
            if self.fields:
                return (f"{JDOGO_LLM_INSTRUCTION}\nYour response MUST start with the header '@{','.join(self.fields)}' on the first "
                        f"line, followed by data rows separated by '{sep}'. Do not include markdown fences or explanation.")
            return (f"{JDOGO_LLM_INSTRUCTION}\nYour response MUST start with '@col1,col2,...' followed by data rows separated "
                    f"by '{sep}'. Do not include markdown code fences or conversational prose.")
        # Show the exact first line and the value rules: without them models wrote "not fragile" for false and
        # reasoned longer than for JSON (benchmark run 2, 2026-12-03).
        header = "@" + ",".join(self.fields) if self.fields else "@ followed by the column names, comma-separated"
        return ("Write the answer as a JDogo table and nothing else: no code fences, no prose.\n"
                f"Line 1: {header}\n"
                "Then one line per row: the values in that column order, separated by commas.\n"
                "Values: true or false for yes/no, ~ for a missing or null value, numbers as plain digits. "
                "Put a value in double quotes if it contains a comma or a double quote.")

    def parse(self, text: str) -> List[Dict[str, Any]]:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 2 and lines[-1].startswith("```"):
                cleaned = "\n".join(lines[1:-1]).strip()

        # 2.x first (it also reads JSON); the 1.x reader only if the reply is not a valid document
        try:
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
                    return f"{instruction_for(encoded)}\n{encoded}"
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
                if mode == "v1":
                    return compact_encode(res)
                if mode == "typed":
                    return typed_encode(res)
                if mode in ("auto", "legible"):
                    return encode_legible_keys(res)
                return doc_encode(res)  # 'compact': the lossless 2.x document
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

def dataframe_to_schema_card(df: Any) -> str:
    """Generates a hoisted JDogo Schema Card directly from a Pandas, Polars, or Arrow DataFrame."""
    if hasattr(df, "to_dict"):
        try:
            records = df.to_dict(orient="records")
        except TypeError:
            records = df.to_dict()
    elif hasattr(df, "to_dicts"):
        records = df.to_dicts()
    else:
        raise ValueError("Expected a DataFrame with .to_dict() or .to_dicts() method")
    return generate_schema_card(records)

class JDogoAccessor:
    """Pandas DataFrame extension accessor providing .jdogo namespace."""
    def __init__(self, pandas_obj: Any):
        self._obj = pandas_obj

    def encode(self, mode: str = "doc") -> str:
        """"doc" and "compact": the 2.x document (as jdogo.dumps); "typed"; "v1": the old pipe format."""
        if mode == "v1":
            records = self._obj.to_dict(orient="records")
            return compact_encode(records)
        elif mode == "typed":
            records = self._obj.to_dict(orient="records")
            return typed_encode(records)
        return from_dataframe(self._obj)

    def schema_card(self) -> str:
        return dataframe_to_schema_card(self._obj)

    def ask(self, question: str, llm: Any, **kwargs: Any) -> Any:
        from .ai import ask as compute_ask
        records = self._obj.to_dict(orient="records")
        return compute_ask(question, records, llm, **kwargs)

def register_pandas_accessor() -> bool:
    """Registers the 'jdogo' accessor with pandas if pandas is installed."""
    try:
        import pandas as pd
        if not hasattr(pd.DataFrame, "jdogo"):
            pd.api.extensions.register_dataframe_accessor("jdogo")(JDogoAccessor)
        return True
    except (ImportError, Exception):
        return False

# Attempt automatic registration if pandas is already imported
register_pandas_accessor()

