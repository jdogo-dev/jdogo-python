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


def _encode_toon(data: Any) -> str:
    """Lightweight TOON encoder for token candidate comparison."""
    if data is None:
        return "null"
    if isinstance(data, list):
        if not data:
            return "[0]{}:"
        first = data[0]
        if isinstance(first, dict):
            keys = list(first.keys())
            header = f"[{len(data)}]{{{','.join(str(k) for k in keys)}}}:"
            lines = [header]
            for item in data:
                if item is None:
                    lines.append("  null")
                    continue
                row_vals = []
                for k in keys:
                    v = item.get(k) if isinstance(item, dict) else None
                    if v is None:
                        row_vals.append("null")
                    elif isinstance(v, bool):
                        row_vals.append("true" if v else "false")
                    elif isinstance(v, (int, float)):
                        row_vals.append(str(v))
                    else:
                        s = str(v)
                        if any(c in s for c in (",", ":", "\n", " ", "{", "[")):
                            row_vals.append(f'"{s}"')
                        else:
                            row_vals.append(s)
                lines.append("  " + ",".join(row_vals))
            return "\n".join(lines)
        else:
            return f"[{len(data)}]: " + ", ".join("null" if x is None else str(x) for x in data)
    if isinstance(data, dict):
        if not data:
            return "{}"
        lines = []
        for k, v in data.items():
            if v is None:
                lines.append(f"{k}: null")
            elif isinstance(v, bool):
                lines.append(f"{k}: {'true' if v else 'false'}")
            elif isinstance(v, (int, float)):
                lines.append(f"{k}: {v}")
            else:
                s = str(v)
                if any(c in s for c in (",", ":", "\n", " ", "{", "[")):
                    lines.append(f'{k}: "{s}"')
                else:
                    lines.append(f"{k}: {s}")
        return "\n".join(lines)
    return str(data)


class OptimizationResult:
    __slots__ = ("text", "receipt")

    def __init__(self, text: str, receipt: Dict[str, Any]):
        self.text = text
        self.receipt = receipt

    def __iter__(self):
        return iter((self.text, self.receipt))

    def __getitem__(self, item):
        if item == 0:
            return self.text
        if item == 1:
            return self.receipt
        raise IndexError("OptimizationResult index out of range")

    def __repr__(self) -> str:
        return f"OptimizationResult(chosen={self.receipt.get('chosen')!r}, savedPercent={self.receipt.get('savedPercent')}%)"


def optimize(
    data: Any,
    model_name: str = "gpt-4o",
    mode: str = "compact",
    instruction_tokens: int = 41
) -> OptimizationResult:
    """
    Evaluates candidate formats (jdogo, toon, json) against data, determines the most
    token-efficient representation, and returns an OptimizationResult containing the
    chosen text representation and an auditable optimization receipt.
    """
    import time
    from .doc import encode as doc_encode

    t0 = time.perf_counter()

    # Determine tokenizer label
    if _TIKTOKEN_AVAILABLE:
        model_lower = model_name.lower()
        enc_label = "o200k_base (measured)" if any(k in model_lower for k in ("4o", "o1", "o3", "omni")) else "cl100k_base (measured)"
    else:
        enc_label = "estimated"

    # Encode JSON baseline
    try:
        json_text = json.dumps(data, separators=(',', ':'), ensure_ascii=False)
    except Exception:
        json_text = str(data)

    json_tokens = count_tokens(json_text, model_name)

    # Encode JDogo
    try:
        if mode == "typed":
            jdogo_text = typed_encode(data)
        elif mode == "v1":
            jdogo_text = compact_encode(data)
        else:
            jdogo_text = doc_encode(data)
    except Exception:
        jdogo_text = json_text

    jdogo_tokens = count_tokens(jdogo_text, model_name)

    # Encode TOON
    try:
        toon_text = _encode_toon(data)
    except Exception:
        toon_text = json_text

    toon_tokens = count_tokens(toon_text, model_name)

    candidates = [
        {"format": "jdogo", "tokens": jdogo_tokens},
        {"format": "toon", "tokens": toon_tokens},
        {"format": "json", "tokens": json_tokens}
    ]

    # Evaluate winner and reason
    # Tiny payload check: if data has 0-1 rows or is empty dict/list/scalar, JSON overhead is lower
    is_tiny = False
    if data is None or data == [] or data == {}:
        is_tiny = True
    elif isinstance(data, (int, float, str, bool)):
        is_tiny = True
    elif isinstance(data, list) and len(data) <= 1:
        is_tiny = True
    elif isinstance(data, dict) and len(data) <= 2 and not any(isinstance(v, (list, dict)) for v in data.values()):
        is_tiny = True

    if is_tiny:
        chosen = "json"
        reason = "tiny payload (overhead exceeds data savings)"
        chosen_text = json_text
        saved_tokens = 0
        saved_percent = 0.0
        inst_tok = 0
    elif jdogo_tokens < json_tokens and jdogo_tokens <= toon_tokens:
        chosen = "jdogo"
        reason = "fewest tokens"
        chosen_text = jdogo_text
        saved_tokens = max(0, json_tokens - jdogo_tokens)
        saved_percent = round((saved_tokens / max(1, json_tokens)) * 100.0, 1)
        inst_tok = instruction_tokens
    elif toon_tokens < jdogo_tokens and toon_tokens < json_tokens:
        chosen = "toon"
        reason = "fewest tokens"
        chosen_text = toon_text
        saved_tokens = max(0, json_tokens - toon_tokens)
        saved_percent = round((saved_tokens / max(1, json_tokens)) * 100.0, 1)
        inst_tok = 0
    else:
        chosen = "json"
        reason = "json has fewer tokens"
        chosen_text = json_text
        saved_tokens = 0
        saved_percent = 0.0
        inst_tok = 0

    encode_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    receipt = {
        "chosen": chosen,
        "reason": reason,
        "tokenizer": enc_label,
        "candidates": candidates,
        "instructionTokens": inst_tok,
        "savedTokens": saved_tokens,
        "savedPercent": saved_percent,
        "fallback": None,
        "encodeMs": encode_ms
    }

    return OptimizationResult(text=chosen_text, receipt=receipt)

