"""
AI Framework Adapters for JDogo Python SDK.
Zero-dependency integrations compatible with LangChain, LlamaIndex, DSPy, and OpenAI function calling.
"""

from typing import Any, List, Dict, Union, Optional, Callable
import json
from .compact import encode as compact_encode, decode as compact_decode
from .typed import encode as typed_encode, decode as typed_decode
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
        """
        Compresses a list of documents (dictionaries or LangChain Document objects).
        """
        if not documents:
            return ""

        extracted = []
        for doc in documents:
            if isinstance(doc, dict):
                extracted.append(doc)
            elif hasattr(doc, "page_content"):
                # LangChain Document-like object
                item = {"content": getattr(doc, "page_content", "")}
                if hasattr(doc, "metadata") and isinstance(doc.metadata, dict):
                    item.update(doc.metadata)
                extracted.append(item)
            else:
                extracted.append({"value": str(doc)})

        payload = compact_encode(extracted) if self.mode == "compact" else typed_encode(extracted)

        if self.include_instruction:
            return f"{JDOGO_LLM_INSTRUCTION}\n\n[Retrieved Context]:\n{payload}"
        return payload

class JDogoOutputParser:
    """
    Instructs LLMs to generate responses in JDogo format and parses them back into native Python dictionaries.
    """

    def __init__(self, fields: Optional[List[str]] = None):
        self.fields = fields

    def get_format_instructions(self) -> str:
        """Return formatting instructions to be injected into the LLM system prompt."""
        if self.fields:
            fields_str = ",".join(self.fields)
            return (
                f"{JDOGO_LLM_INSTRUCTION}\n"
                f"Your response MUST start with the header '@{fields_str}' on the first line, "
                f"followed by data rows separated by '|'. Do not include markdown fences or explanation."
            )
        return (
            f"{JDOGO_LLM_INSTRUCTION}\n"
            f"Your response MUST start with '@col1,col2,...' followed by data rows separated by '|'. "
            f"Do not include markdown code fences or conversational prose."
        )

    def parse(self, text: str) -> List[Dict[str, Any]]:
        """Parses the LLM output back into a list of dictionaries."""
        cleaned = text.strip()
        # Strip markdown fences if LLM wrapped in ```
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 2 and lines[-1].startswith("```"):
                cleaned = "\n".join(lines[1:-1]).strip()

        result = compact_decode(cleaned)
        if isinstance(result, list):
            return result
        elif isinstance(result, dict):
            return [result]
        return []

def wrap_tool_function(tool_fn: Callable[..., Any], mode: str = "compact") -> Callable[..., str]:
    """
    Decorator/wrapper that transforms any database/API function returning lists or dicts
    into an LLM-optimized compact JDogo string return value.
    """
    def wrapper(*args, **kwargs) -> str:
        res = tool_fn(*args, **kwargs)
        if isinstance(res, (list, dict)):
            encoded = compact_encode(res) if mode == "compact" else typed_encode(res)
            return f"{JDOGO_LLM_INSTRUCTION}\n{encoded}"
        return str(res)
    return wrapper
