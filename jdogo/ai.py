"""
JDogo AI Prompt & Context Integration Module.
Provides zero-shot system prompts, tool call wrappers, and LLM context utilities.
"""

from typing import Any, Dict, List, Optional, Union
import json
from .compact import encode as compact_encode, decode as compact_decode
from .typed import encode as typed_encode, decode as typed_decode
from .doc import encode as doc_encode, decode as doc_decode
from .legible import encode_legible_keys, instruction_for, table_rows
from .optimizer import estimate_tokens, calculate_savings, JDOGO_LLM_INSTRUCTION

STANDARD_JDOGO_SYSTEM_PROMPT = """# FORMAT SPECIFICATION: JDOGO 2.1
To maximize bandwidth and token efficiency, structured data is communicated using the JDogo serialization format.
- Tabular collections begin with an '@' header row naming column keys: `@col1,col2,col3`
- Subsequent data rows provide comma-separated values: `val1,val2,val3`
- Affixes: `col^prefix` or `col$suffix` denote shared text prepended or appended to column values.
- Constants: `col=value` denotes a constant column omitted from individual rows.
- Complex nested objects or lists use bracketed sub-tuples `(a,b)` or `[sub1;sub2]`.
- Null values are represented as `~`.
When responding with structured tabular datasets, emit strictly formatted JDogo without markdown fences unless specifically requested.
"""

def get_system_prompt_header() -> str:
    """
    Returns a standardized zero-shot system prompt instruction informing
    the LLM of the JDogo format specification and parsing conventions.
    """
    return STANDARD_JDOGO_SYSTEM_PROMPT.strip()

def wrap_tool_output(
    data: Any,
    max_tokens: Optional[int] = None,
    mode: str = "compact",
    include_instruction: bool = True
) -> str:
    """
    Compresses arbitrary agent tool output (dicts, lists of dicts, or primitives)
    into an ultra-dense JDogo representation.
    
    If `max_tokens` is specified and the encoded output exceeds the limit,
    the dataset is safely truncated with a schema summary notice.
    When `mode` is 'auto' or 'legible' and `include_instruction` is True,
    the payload is wrapped with the canonical instruction and row count label.
    """
    if data is None:
        return "~"

    # Handle objects with dataframe / dict conversion
    if hasattr(data, "to_dict"):
        try:
            data = data.to_dict(orient="records")
        except TypeError:
            data = data.to_dict()
    elif hasattr(data, "to_dicts"):
        data = data.to_dicts()

    if isinstance(data, (list, dict)):
        if mode in ("legible", "auto"):
            encoded = encode_legible_keys(data)
            if include_instruction:
                instr = instruction_for(encoded)
                rows = table_rows(encoded)
                label = f"Data ({rows} {'row' if rows == 1 else 'rows'}):\n" if rows > 0 else "Data:\n"
                head = f"{instr}\n\n" if instr else ""
                encoded = f"{head}{label}{encoded}"
        elif mode == "typed":
            encoded = typed_encode(data)
        elif mode == "doc":
            encoded = doc_encode(data)
        else:
            encoded = compact_encode(data)
    else:
        encoded = str(data)

    if max_tokens is not None and max_tokens > 0:
        est = estimate_tokens(encoded)
        if est > max_tokens:
            # If list of records, truncate rows
            if isinstance(data, list) and len(data) > 1:
                ratio = max(1, int(len(data) * (max_tokens / est)))
                truncated = data[:ratio]
                if mode in ("auto", "legible"):
                    sub_enc = encode_legible_keys(truncated)
                    if include_instruction:
                        instr = instruction_for(sub_enc)
                        rows = table_rows(sub_enc)
                        label = f"Data ({rows} {'row' if rows == 1 else 'rows'}):\n" if rows > 0 else "Data:\n"
                        head = f"{instr}\n\n" if instr else ""
                        sub_enc = f"{head}{label}{sub_enc}"
                elif mode == "typed":
                    sub_enc = typed_encode(truncated)
                elif mode == "doc":
                    sub_enc = doc_encode(truncated)
                else:
                    sub_enc = compact_encode(truncated)
                return f"{sub_enc}\n# [TRUNCATED: Showing {ratio} of {len(data)} records due to token limit]"
            else:
                char_limit = int(max_tokens * 3.8)
                return encoded[:char_limit] + "\n# [TRUNCATED: Exceeded token limit]"

    return encoded

def compress_context(context_items: List[Union[Dict[str, Any], Any]], mode: str = "compact") -> str:
    """
    Utility for RAG context blocks: aggregates retrieved documents or facts into
    a single JDogo tabular context block with standard instruction header.
    """
    if not context_items:
        return ""
    
    extracted = []
    for item in context_items:
        if isinstance(item, dict):
            extracted.append(item)
        elif hasattr(item, "page_content"):
            d = {"content": getattr(item, "page_content", "")}
            if hasattr(item, "metadata") and isinstance(item.metadata, dict):
                d.update(item.metadata)
            extracted.append(d)
        else:
            extracted.append({"text": str(item)})

    if mode in ("auto", "legible"):
        body = encode_legible_keys(extracted)
        instr = instruction_for(body)
        rows = table_rows(body)
        row_word = "row" if rows == 1 else "rows"
        label = f"Data ({rows} {row_word}):\n" if rows > 0 else "Data:\n"
        head = f"{instr}\n\n" if instr else ""
        return f"{head}{label}{body}"
    elif mode == "typed":
        body = typed_encode(extracted)
    elif mode == "doc":
        body = doc_encode(extracted)
    else:
        body = compact_encode(extracted)

    return f"{get_system_prompt_header()}\n\n[CONTEXT DATA]:\n{body}"
