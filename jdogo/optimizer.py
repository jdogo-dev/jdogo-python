"""
AI Prompt and Token Optimizer for JDogo Python SDK.
Uses real tiktoken BPE token counting with compact production JSON baselines.
"""

from typing import Any, Callable, Dict, List, Optional, Union
import copy
import warnings
import json
import re
import time
from .compact import encode as compact_encode
from .typed import encode as typed_encode

try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except ImportError:
    tiktoken = None
    _TIKTOKEN_AVAILABLE = False

# Describes the old 1.x pipe format. 2.x text is described by legible.instruction_for(text),
# which names only the features the text uses; the helpers below use it unless mode="v1".
JDOGO_LLM_INSTRUCTION = (
    "You are processing data formatted using JDogo (an ultra-compact tabular data format). "
    "Lines starting with '@' denote field column headers separated by commas. "
    "Subsequent rows contain values separated by '|'. Null values are represented by '~' or 'null'."
)

_ENCODING_CACHE = {}

def _encoding_name(model_name: str) -> str:
    """o200k_base for GPT-4o and later models; cl100k_base for GPT-4 and GPT-3.5."""
    m = model_name.lower()
    if m.startswith("gpt-3.5") or m == "gpt-4" or m.startswith(("gpt-4-", "gpt-4-turbo")):
        return "cl100k_base"
    return "o200k_base"


def get_bpe_encoding(model_name: str = "gpt-4o"):
    if not _TIKTOKEN_AVAILABLE:
        return None
    enc_name = _encoding_name(model_name)
    if enc_name not in _ENCODING_CACHE:
        try:
            _ENCODING_CACHE[enc_name] = tiktoken.get_encoding(enc_name)
        except Exception:
            return None
    return _ENCODING_CACHE.get(enc_name)


_PIECES = re.compile(r" ?[A-Za-z]+|\d+|[^\sA-Za-z\d]+|\s+")


def approx_tokens(text: str) -> int:
    """Token estimate without a tokenizer, within about 15% of o200k on JSON and JDogo.

    Words count one token per 6 letters (a leading space joins the word), digits one per 3,
    punctuation runs one per 4 characters (so JSON's '":"' is one), whitespace runs one.
    The same rule is TypeScript's estimateTokens."""
    n = 0
    for m in _PIECES.finditer(text):
        piece = m.group()
        c = piece[-1]
        if c.isspace():
            n += 1
        elif c.isdigit():
            n += -(-len(piece) // 3)
        elif c.isalpha():
            n += -(-len(piece.strip()) // 6)
        else:
            n += -(-len(piece) // 4)
    return n


def count_tokens(text: str, model_name: str = "gpt-4o") -> int:
    """Count tokens with tiktoken when it is installed, else estimate them (approx_tokens)."""
    if not text:
        return 0
    enc = get_bpe_encoding(model_name)
    if enc is not None:
        try:
            return len(enc.encode(text))
        except Exception:
            pass
    return approx_tokens(text)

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

    jdogo_str = _encode(obj, mode)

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
    Put JDogo data into a prompt template, with the instruction a model needs to read it in front.

    mode: "compact" (default, the 2.x document), "typed", or "v1" (the old pipe format and its instruction).
    """
    jdogo_str = _encode(data, mode)
    formatted = prompt.replace(placeholder, jdogo_str)
    if include_instruction:
        from .legible import instruction_for
        instr = JDOGO_LLM_INSTRUCTION if mode == "v1" else instruction_for(jdogo_str)
        if instr and instr not in formatted:
            return f"{instr}\n\n{formatted}"
    return formatted

def wrap_tool_call(tool_name: str, arguments: Any) -> str:
    """
    Encode tool call arguments in compact JDogo for agent frameworks (LangChain, LlamaIndex, DSPy).
    """
    payload = _encode(arguments, "compact")
    return f"tool_call:{tool_name}\n{payload}"


def _encode(data: Any, mode: str) -> str:
    """The 2.x document for "compact", typed text for "typed", the old pipe format only for "v1"."""
    m = mode.lower()
    if m == "typed":
        return typed_encode(data)
    if m in ("v1", "legacy"):
        return compact_encode(data)
    if m != "compact":
        raise ValueError(f"unknown mode {mode!r}: use compact, typed or v1")
    from .doc import encode as doc_encode
    return doc_encode(data)


REASON_FEWEST = "fewest tokens"
REASON_INSTRUCTION = "instruction costs more than it saves"
REASON_JSON_SMALLER = "json has fewer tokens"
REASON_NO_LOSSLESS = "no other format round-trips"


class OptimizationResult:
    """The text to send and the receipt that explains it. Unpacks as (text, receipt)."""
    __slots__ = ("text", "receipt")

    def __init__(self, text: str, receipt: Dict[str, Any]):
        self.text = text
        self.receipt = receipt

    def __iter__(self):
        return iter((self.text, self.receipt))

    def __getitem__(self, item):
        return (self.text, self.receipt)[item]

    def __repr__(self) -> str:
        return f"OptimizationResult(chosen={self.receipt['chosen']!r}, savedTokens={self.receipt['savedTokens']})"


_receipt_listeners: List[Callable[[Dict[str, Any]], None]] = []


def on_receipt(listener: Callable[[Dict[str, Any]], None]) -> Callable[[], None]:
    """Call ``listener(receipt)`` after every ``optimize()``, for logging and metrics.

    Returns a function that removes the listener. Each listener gets its own copy of the
    receipt. A listener that raises is reported with ``warnings.warn`` and never breaks
    ``optimize()``::

        stop = jdogo.on_receipt(lambda r: log.info("jdogo %s saved %s tokens", r["chosen"], r["savedTokens"]))
    """
    if not callable(listener):
        raise TypeError("on_receipt needs a callable")
    _receipt_listeners.append(listener)

    def remove() -> None:
        if listener in _receipt_listeners:
            _receipt_listeners.remove(listener)
    return remove


def _notify(receipt: Dict[str, Any]) -> None:
    for listener in list(_receipt_listeners):
        try:
            listener(copy.deepcopy(receipt))
        except Exception as exc:  # a monitoring hook must never break the call it observes
            warnings.warn(f"jdogo receipt listener {listener!r} raised {exc!r}", RuntimeWarning, stacklevel=3)


def optimize(data: Any, model_name: str = "gpt-4o", mode: str = "compact") -> OptimizationResult:
    """Return the cheaper of JDogo and JSON for sending ``data`` to a model, with a receipt.

    JDogo is charged its text plus the instruction a model needs to read it (``instruction_for``),
    so it is chosen only when it costs fewer tokens overall; otherwise the result is compact JSON,
    which every JDogo reader also accepts. JDogo is only offered if it decodes back to ``data``.
    Tokens are counted with tiktoken when installed (the receipt says which encoding), else estimated.

    ``mode`` is the JDogo form to try: "compact" (default), "readable" or "typed".
    The receipt has the same fields and reasons as Java's OptimizedPayload.receipt() and
    TypeScript's optimize().
    """
    from .doc import encode as doc_encode
    from .legible import encode_legible_keys, instruction_for
    from ._read import read

    m = mode.lower()
    if m not in ("compact", "readable", "typed"):
        raise ValueError(f"unknown mode {mode!r}: use compact, readable or typed")
    encoder = {"compact": doc_encode, "readable": encode_legible_keys, "typed": typed_encode}[m]
    name = "jdogo-typed" if m == "typed" else "jdogo"
    tokenizer = (_encoding_name(model_name) + " (measured)") if get_bpe_encoding(model_name) is not None \
        else "estimated (within about 15%)"

    t0 = time.perf_counter()
    json_text = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    json_ms = (time.perf_counter() - t0) * 1000.0
    json_tokens = count_tokens(json_text, model_name)

    jdogo_text, jdogo_ms = None, 0.0
    try:
        t0 = time.perf_counter()
        text = encoder(data)
        jdogo_ms = (time.perf_counter() - t0) * 1000.0
        if read(text) == json.loads(json_text):
            jdogo_text = text
    except (ValueError, TypeError, KeyError, IndexError, RecursionError):
        pass

    candidates = []
    instruction_tokens = 0
    if jdogo_text is not None:
        jdogo_tokens = count_tokens(jdogo_text, model_name)
        instruction_tokens = count_tokens(instruction_for(jdogo_text), model_name)
        candidates.append({"format": name, "tokens": jdogo_tokens})
    candidates.append({"format": "json", "tokens": json_tokens})

    if jdogo_text is None:
        chosen, reason, fallback = "json", REASON_NO_LOSSLESS, "json"
    elif jdogo_tokens + instruction_tokens < json_tokens:
        chosen, reason, fallback = name, REASON_FEWEST, None
    else:
        chosen, fallback = "json", None
        reason = REASON_INSTRUCTION if jdogo_tokens < json_tokens else REASON_JSON_SMALLER

    saved = json_tokens - jdogo_tokens - instruction_tokens if chosen != "json" else 0
    receipt = {
        "chosen": chosen,
        "reason": reason,
        "tokenizer": tokenizer,
        "candidates": candidates,
        "instructionTokens": instruction_tokens,
        "savedTokens": saved,
        "savedPercent": round(saved * 100.0 / json_tokens, 1) if json_tokens else 0.0,
        "fallback": fallback,
        "encodeMs": round(jdogo_ms if chosen != "json" else json_ms, 2),
    }
    if _receipt_listeners:
        _notify(receipt)
    return OptimizationResult(jdogo_text if chosen != "json" else json_text, receipt)
