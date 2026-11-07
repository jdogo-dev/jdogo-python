"""
AI Prompt and Token Optimizer for JDogo Python SDK.
"""

from typing import Any, Union, Optional
import json
from .compact import encode as compact_encode
from .typed import encode as typed_encode

JDOGO_LLM_INSTRUCTION = (
    "You are processing data formatted using JDogo (an ultra-compact tabular data format). "
    "Lines starting with '@' denote field column headers separated by commas. "
    "Subsequent rows contain values separated by '|'. Null values are represented by '~' or 'null'."
)

def estimate_tokens(text: str) -> int:
    """
    Estimate token count for a given text using standard LLM BPE heuristic (~3.8 chars per token).
    """
    if not text:
        return 0
    # Heuristic: count words + punctuation
    length = len(text)
    token_est = int(length / 3.8)
    return max(1, token_est)

def calculate_savings(json_data: Any, mode: str = "compact") -> dict:
    """
    Calculate size and estimated token savings between standard JSON and JDogo format.
    """
    if isinstance(json_data, str):
        json_str = json_data
        obj = json.loads(json_data)
    else:
        json_str = json.dumps(json_data, indent=2)
        obj = json_data

    jdogo_str = compact_encode(obj) if mode == "compact" else typed_encode(obj)
    
    json_bytes = len(json_str.encode("utf-8"))
    jdogo_bytes = len(jdogo_str.encode("utf-8"))
    
    json_tokens = estimate_tokens(json_str)
    jdogo_tokens = estimate_tokens(jdogo_str)
    
    token_savings_pct = round(((json_tokens - jdogo_tokens) / max(1, json_tokens)) * 100, 2)
    byte_savings_pct = round(((json_bytes - jdogo_bytes) / max(1, json_bytes)) * 100, 2)
    
    return {
        "json_bytes": json_bytes,
        "jdogo_bytes": jdogo_bytes,
        "json_tokens": json_tokens,
        "jdogo_tokens": jdogo_tokens,
        "byte_reduction_pct": byte_savings_pct,
        "token_reduction_pct": token_savings_pct,
        "jdogo_payload": jdogo_str
    }

def optimize_prompt(
    prompt: str,
    data: Any,
    placeholder: str = "{{data}}",
    include_instruction: bool = True,
    mode: str = "compact"
) -> str:
    """
    Inject compact JDogo data into a prompt template, optionally appending format instructions.
    """
    jdogo_str = compact_encode(data) if mode == "compact" else typed_encode(data)
    formatted = prompt.replace(placeholder, jdogo_str)
    if include_instruction and JDOGO_LLM_INSTRUCTION not in formatted:
        return f"{JDOGO_LLM_INSTRUCTION}\n\n{formatted}"
    return formatted

def wrap_tool_call(tool_name: str, arguments: Any) -> str:
    """
    Encode tool call arguments in compact JDogo for agent frameworks (LangChain, LlamaIndex, DSPy).
    """
    payload = compact_encode(arguments)
    return f"tool_call:{tool_name}\n{payload}"
