"""
AI Prompt and Token Optimizer for JDogo Python SDK.
Uses real tiktoken BPE token counting with compact production JSON baselines.
"""

from typing import Any, Callable, Dict, List, Optional, TypedDict, Union
import copy
import warnings
import json
import re
import time
from ._typed import encode as typed_encode

try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except ImportError:
    tiktoken = None
    _TIKTOKEN_AVAILABLE = False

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

class _ReceiptFields(TypedDict):
    chosen: str                 # "jdogo", "jdogo-typed" or "json"
    reason: str                 # one of the REASON_* texts
    tokenizer: str              # "o200k_base (measured)" or "estimated (within about 15%)"
    candidates: List[Dict[str, Any]]  # [{"format": ..., "tokens": ...}]
    instructionTokens: int
    savedTokens: int
    savedPercent: float
    fallback: Optional[str]     # "json" when JDogo did not round-trip, else None
    encodeMs: float
    rejected: List[Dict[str, str]]  # [{"format": ..., "reason": REJECT_*}]: formats not offered, and why


class Receipt(_ReceiptFields, total=False):
    """What optimize() reports. The same fields, names and reasons in every JDogo SDK (spec vectors
    fixtures/optimizer_receipt_vectors.json); stable from 3.0. ``budgetTokens`` and ``overBudget`` are
    present only when optimize() was given a ``token_budget``."""
    budgetTokens: int
    overBudget: bool


REASON_FEWEST = "fewest tokens"
REASON_INSTRUCTION = "instruction costs more than it saves"
REASON_JSON_SMALLER = "json has fewer tokens"
REASON_NO_LOSSLESS = "no other format round-trips"
REJECT_NOT_LOSSLESS = "does not round-trip"
REJECT_ENCODE_ERROR = "encode error"


class OptimizeResult:
    """The text to send and the receipt that explains it. Unpacks as (text, receipt)."""
    __slots__ = ("text", "receipt")

    def __init__(self, text: str, receipt: Receipt):
        self.text = text
        self.receipt = receipt

    def __iter__(self):
        return iter((self.text, self.receipt))

    def __getitem__(self, item):
        return (self.text, self.receipt)[item]

    def __repr__(self) -> str:
        return f"OptimizeResult(chosen={self.receipt['chosen']!r}, savedTokens={self.receipt['savedTokens']})"


_receipt_listeners: List[Callable[[Receipt], None]] = []


def on_receipt(listener: Callable[[Receipt], None]) -> Callable[[], None]:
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


def optimize(data: Any, *, model_name: str = "gpt-4o", mode: str = "compact",
             token_budget: Optional[int] = None) -> OptimizeResult:
    """Return the cheaper of JDogo and JSON for sending ``data`` to a model, with a receipt.

    JDogo is charged its text plus the instruction a model needs to read it (``instruction_for``),
    so it is chosen only when it costs fewer tokens overall; otherwise the result is compact JSON,
    which every JDogo reader also accepts. JDogo is only offered if it decodes back to ``data``.
    Tokens are counted with tiktoken when installed (the receipt says which encoding), else estimated.

    ``mode`` is the JDogo form to try: "compact" (default), "readable" or "typed".
    ``token_budget``: report in the receipt whether the chosen text, instruction included, fits it
    (``budgetTokens``, ``overBudget``). The cheapest lossless text is chosen either way.
    The receipt has the same fields and reasons as Java's OptimizedPayload.receipt() and
    TypeScript's optimize().
    """
    from ._doc import encode as doc_encode
    from ._legible import encode_legible_keys, instruction_for
    from ._read import read

    m = mode.lower()
    if m not in ("compact", "readable", "typed"):
        raise ValueError(f"unknown mode {mode!r}: use compact, readable or typed")
    encoder = {"compact": doc_encode, "readable": encode_legible_keys, "typed": typed_encode}[m]
    name = "jdogo-typed" if m == "typed" else "jdogo"
    tokenizer = (_encoding_name(model_name) + " (measured)") if get_bpe_encoding(model_name) is not None \
        else "estimated (within about 15%)"

    from ._value import prepare
    data = prepare(data, 64)  # the same values as encode(): EncodeError or LimitError for anything else
    t0 = time.perf_counter()
    json_text = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    json_ms = (time.perf_counter() - t0) * 1000.0
    json_tokens = count_tokens(json_text, model_name)

    if token_budget is not None and (isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget <= 0):
        raise ValueError("token_budget must be a positive integer")
    jdogo_text, jdogo_ms = None, 0.0
    rejected: List[Dict[str, str]] = []
    try:
        t0 = time.perf_counter()
        text = encoder(data)
        jdogo_ms = (time.perf_counter() - t0) * 1000.0
    except (ValueError, TypeError, KeyError, IndexError, RecursionError):
        rejected.append({"format": name, "reason": REJECT_ENCODE_ERROR})
    else:
        try:
            lossless = read(text) == json.loads(json_text)
        except (ValueError, TypeError, KeyError, IndexError, RecursionError):
            lossless = False  # text this SDK wrote but cannot read: not lossless, as in Java and TypeScript
        if lossless:
            jdogo_text = text
        else:
            rejected.append({"format": name, "reason": REJECT_NOT_LOSSLESS})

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
    receipt: Receipt = {
        "chosen": chosen,
        "reason": reason,
        "tokenizer": tokenizer,
        "candidates": candidates,
        "instructionTokens": instruction_tokens,
        "savedTokens": saved,
        "savedPercent": round(saved * 100.0 / json_tokens, 1) if json_tokens else 0.0,
        "fallback": fallback,
        "encodeMs": round(jdogo_ms if chosen != "json" else json_ms, 2),
        "rejected": rejected,
    }
    if token_budget is not None:
        receipt["budgetTokens"] = token_budget
        receipt["overBudget"] = (jdogo_tokens + instruction_tokens if chosen != "json" else json_tokens) > token_budget
    if _receipt_listeners:
        _notify(receipt)
    return OptimizeResult(jdogo_text if chosen != "json" else json_text, receipt)
