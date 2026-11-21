"""
AI Prompt and Token Optimizer for JDogo Python SDK.
Uses real tiktoken BPE token counting with compact production JSON baselines.
"""

from typing import Any, Union, Optional, Dict
import json
from .compact import encode as compact_encode
from .typed import encode as typed_encode

try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except ImportError:
    tiktoken = None
    _TIKTOKEN_AVAILABLE = False

JDOGO_LLM_INSTRUCTION = (
    "You are processing data formatted using JDogo (an ultra-compact tabular data format). "
    "Lines starting with '@' denote field column headers separated by commas. "
    "Subsequent rows contain values separated by '|'. Null values are represented by '~' or 'null'."
)

_ENCODING_CACHE = {}

def get_bpe_encoding(model_name: str = "gpt-4o"):
    if not _TIKTOKEN_AVAILABLE:
        return None
    model_lower = model_name.lower()
    enc_name = "o200k_base" if any(k in model_lower for k in ("4o", "o1", "o3", "omni")) else "cl100k_base"
    if enc_name not in _ENCODING_CACHE:
        try:
            _ENCODING_CACHE[enc_name] = tiktoken.get_encoding(enc_name)
        except Exception:
            try:
                _ENCODING_CACHE[enc_name] = tiktoken.encoding_for_model(model_name)
            except Exception:
                return None
    return _ENCODING_CACHE.get(enc_name)

def count_tokens(text: str, model_name: str = "gpt-4o") -> int:
    """
    Count tokens using genuine BPE tokenizer (tiktoken) if available,
    falling back to calibrated character heuristic.
    """
    if not text:
        return 0
    enc = get_bpe_encoding(model_name)
    if enc is not None:
        try:
            return len(enc.encode(text))
        except Exception:
            pass
    # Fallback heuristic: ~3.8 chars per token for structured text
    return max(1, int(len(text) / 3.8))

def estimate_tokens(text: str) -> int:
    """Backward compatibility alias for count_tokens."""
    return count_tokens(text, "gpt-4o")

def calculate_savings(
    json_data: Any,
    mode: str = "compact",
    model_name: str = "gpt-4o"
) -> Dict[str, Any]:
    """
    Calculate size and exact token savings between production compact JSON and JDogo format.
    Baseline is production compact JSON: json.dumps(..., separators=(',', ':')).
    """
    if isinstance(json_data, str):
        try:
            obj = json.loads(json_data)
            json_str = json.dumps(obj, separators=(',', ':'), ensure_ascii=False)
        except Exception:
            json_str = json_data
            obj = json_data
    else:
        obj = json_data
        json_str = json.dumps(obj, separators=(',', ':'), ensure_ascii=False)

    jdogo_str = compact_encode(obj) if mode == "compact" else typed_encode(obj)
    
    json_bytes = len(json_str.encode("utf-8"))
    jdogo_bytes = len(jdogo_str.encode("utf-8"))
    
    json_tokens = count_tokens(json_str, model_name)
    jdogo_tokens = count_tokens(jdogo_str, model_name)
    
    token_savings_pct = round(((json_tokens - jdogo_tokens) / max(1, json_tokens)) * 100, 2)
    byte_savings_pct = round(((json_bytes - jdogo_bytes) / max(1, json_bytes)) * 100, 2)
    
    measurement_method = "EXACT_BPE" if _TIKTOKEN_AVAILABLE else "ESTIMATED_HEURISTIC"

    return {
        "json_bytes": json_bytes,
        "jdogo_bytes": jdogo_bytes,
        "json_tokens": json_tokens,
        "jdogo_tokens": jdogo_tokens,
        "byte_reduction_pct": byte_savings_pct,
        "token_reduction_pct": token_savings_pct,
        "measurement_method": measurement_method,
        "model": model_name,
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
