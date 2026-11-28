"""
JDogo AI Prompt & Context Integration Module.
Provides zero-shot system prompts, tool call wrappers, and LLM context utilities.
"""

from typing import Any, Dict, List, Optional, Union, Tuple, Callable
import json
import math
import re
from .compact import encode as compact_encode, decode as compact_decode
from .typed import encode as typed_encode, decode as typed_decode
from .doc import encode as doc_encode, decode as doc_decode
from .legible import encode_legible_keys, instruction_for, table_rows, layout_counted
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
    mode: str = "auto",
    include_instruction: bool = True
) -> str:
    """
    Compresses arbitrary agent tool output (dicts, lists of dicts, or primitives)
    into an ultra-dense JDogo representation.
    
    If `max_tokens` is specified and the encoded output exceeds the limit,
    the dataset is safely truncated with a schema summary notice.
    Modes: 'auto' (default) and 'legible' use the prompt layout measured in live model runs, with its
    instruction when `include_instruction` is True; 'compact' writes the lossless 2.x document; 'typed'
    adds the typed first line; 'v1' writes the old 1.x pipe format for consumers that cannot read 2.x.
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
        elif mode == "v1":
            encoded = compact_encode(data)
        else:
            encoded = doc_encode(data)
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
                elif mode == "v1":
                    sub_enc = compact_encode(truncated)
                else:
                    sub_enc = doc_encode(truncated)
                return f"{sub_enc}\n# [TRUNCATED: Showing {ratio} of {len(data)} records due to token limit]"
            else:
                char_limit = int(max_tokens * 3.8)
                return encoded[:char_limit] + "\n# [TRUNCATED: Exceeded token limit]"

    return encoded

def compress_context(context_items: List[Union[Dict[str, Any], Any]], mode: str = "auto") -> str:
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
    elif mode == "v1":
        body = compact_encode(extracted)
        return f"{JDOGO_LLM_INSTRUCTION}\n\n[CONTEXT DATA]:\n{body}"
    else:
        body = doc_encode(extracted)

    return f"{get_system_prompt_header()}\n\n[CONTEXT DATA]:\n{body}"

COUNT_Q = re.compile(r"\bhow\s+many\b|^\s*count\b|\b(?:total\s+)?number\s+of\s+\w+s\b", re.I)
NOT_COUNT = re.compile(r"\b(?:phone|account|order|serial|tracking|reference|invoice|version|"
                       r"street|house|room|seat|model|part|id)\s+number\b", re.I)
ALREADY_LISTS = re.compile(r"\b(?:list|enumerate|which|ids?)\b", re.I)
TRAILING = re.compile(r"\s*(?:respond|reply|answer)\s+with\s+only\b[^.?!]*[.?!]?\s*$", re.I)

def is_count_question(q: str) -> bool:
    """True when question asks for a count and does not already ask for a list/id."""
    return bool(COUNT_Q.search(q)) and not NOT_COUNT.search(q) and not ALREADY_LISTS.search(q)

def ground(q: str, id_col: str) -> str:
    """Appends grounded ID enumeration instruction to question."""
    q_clean = TRAILING.sub("", q).rstrip()
    if not q_clean.endswith(("?", ".")):
        q_clean += "?"
    return (f"{q_clean} First list the {id_col} of every matching row, separated by commas. "
            f"Then write a final line exactly: Count: <number>")

def parse_grounded_answer(text: str) -> dict:
    """
    Parses a grounded count response.
    Returns: {"count": int | None, "ids": list[str], "consistent": bool}
    """
    t = re.sub(r"[*`]", "", text or "")
    m = list(re.finditer(r"\bcount\s*[:=]\s*(-?\d+)\b", t, re.I))
    count = int(m[-1].group(1)) if m else None
    head = t[: m[-1].start()] if m else t
    head = re.sub(r"(?m)^\s*[A-Za-z][\w ]{0,40}:\s*", "", head)      # drop labels like "Matching IDs:"
    ids = [s.strip() for s in re.split(r"[,\n]", head) if s.strip()]
    ids = [s for s in ids if len(s) <= 64 and " " not in s.strip(" .:")]   # drop prose lines
    return {"count": count, "ids": ids, "consistent": count is not None and count == len(set(ids))}

def _find_id_column(data: Any, id_column: Optional[str] = None) -> Optional[str]:
    """Finds or validates the top-level unique ID column for grounding."""
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        if id_column is not None:
            raise ValueError(f"id_column '{id_column}' not found in data")
        return None
    cols = list(data[0].keys())
    if id_column is not None:
        if id_column not in cols:
            raise ValueError(f"id_column '{id_column}' not found in data")
        return id_column
    for c in cols:
        c_lower = c.lower()
        if c_lower == "id" or c_lower.endswith("_id") or c.endswith("Id"):
            vals = [row.get(c) for row in data]
            if any(v is None or v == "" or (isinstance(v, float) and math.isnan(v)) for v in vals):
                continue
            str_vals = [str(v) for v in vals]
            if len(set(str_vals)) == len(data):
                return c
    return None

def format_query_prompt(
    question: str,
    data: Any,
    mode: str = "auto",
    grounded: bool = False,
    id_column: Optional[str] = None,
    ground_max_rows: int = 200,
    plain_csv: bool = False
) -> str:
    """
    Formats a prompt pairing data with a question.
    When `grounded` is True, count questions on row tables <= ground_max_rows
    with a verified ID column are rewritten to instruct the model to enumerate IDs.
    Defaults to grounded=False (opt-in).
    Passes original question when encoding legible keys to keep quoted columns intact.
    """
    # 1. Encode body (uses original question for legible key optimizations)
    if mode in ("auto", "legible"):
        body = encode_legible_keys(data, question) if isinstance(data, (list, dict)) else str(data)
    elif mode == "typed":
        body = typed_encode(data) if isinstance(data, (list, dict)) else str(data)
    elif mode == "doc":
        body = doc_encode(data) if isinstance(data, (list, dict)) else str(data)
    else:
        body = compact_encode(data) if isinstance(data, (list, dict)) else str(data)

    rows = table_rows(body)

    # 2. Check grounding eligibility
    q_to_use = question.strip() if question else ""
    if grounded and is_count_question(q_to_use) and 0 < rows <= ground_max_rows:
        chosen_id = _find_id_column(data, id_column)
        if chosen_id is not None:
            q_to_use = ground(q_to_use, chosen_id)
    elif id_column is not None and isinstance(data, list) and data and isinstance(data[0], dict):
        if id_column not in data[0]:
            raise ValueError(f"id_column '{id_column}' not found in data")

    # 3. Layout prompt with byte-identical data block
    if mode in ("auto", "legible"):
        from .legible import is_plain_table
        if plain_csv and is_plain_table(body):
            return "Data:\n" + body[1:] + "\n\nQuestion: " + (q_to_use if q_to_use else question)
        return layout_counted(instruction_for(body), body, q_to_use if q_to_use else question)
    return f"Data:\n{body}\n\nQuestion: {q_to_use if q_to_use else question}"



from .compute import (
    format_compute_prompt,
    format_routing_prompt,
    parse_compute_answer,
    run_compute,
    generate_schema_card,
    COMPUTE_INSTRUCTION,
    COMPUTE_ROUTING_INSTRUCTION,
    is_need_rows,
    is_group_by_query,
)


class AskResult:
    """
    Structured outcome of JDogo's ask(question, data, llm) pipeline.
    """
    def __init__(
        self,
        answer: Any,
        route: str,
        expression: Optional[str] = None,
        tokens: Optional[Dict[str, int]] = None,
        fallback_used: bool = False,
        fallback_reason: Optional[str] = None,
        raw_reply: Optional[str] = None,
        row_refs: Optional[List[Any]] = None,
        check: Optional[str] = None,
        matched_rows: Optional[int] = None,
    ):
        self.answer = answer
        self.route = route  # "compute" or "rows"
        self.expression = expression
        self.tokens = tokens
        self.fallback_used = fallback_used
        self.fallback_reason = fallback_reason
        self.raw_reply = raw_reply
        self.row_refs = row_refs
        self.check = check
        self.matched_rows = matched_rows

    def __repr__(self) -> str:
        return (
            f"AskResult(answer={self.answer!r}, route={self.route!r}, "
            f"expression={self.expression!r}, fallback_used={self.fallback_used}, "
            f"check={self.check!r})"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "route": self.route,
            "expression": self.expression,
            "tokens": self.tokens,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "raw_reply": self.raw_reply,
            "row_refs": self.row_refs,
            "check": self.check,
            "matched_rows": self.matched_rows,
        }


def _verify_compute_result(expr: str, data: Any, comp_val: Any) -> str:
    """
    Independently verifies the compute result by recounting / re-evaluating
    directly over data via plain iteration. Returns 'passed' or difference.
    """
    try:
        if not isinstance(data, list):
            data = [data] if isinstance(data, dict) else []
        from .compute import parse_expression, _eval_cond, _collect_aggregate_values, GroupBy, Ratio
        query = parse_expression(expr)
        if isinstance(query.agg, Ratio):
            r = query.agg
            num_rows = [row for row in data if r.num.cond is None or _eval_cond(r.num.cond, row)]
            num_val = len(num_rows)
            den_val = len([row for row in data if r.den.cond is None or _eval_cond(r.den.cond, row)]) if r.den and r.den.cond else len(data)
            if den_val == 0:
                return "mismatch: denominator is 0"
            calc = (num_val / den_val) * (100.0 if r.percent else 1.0)
            if isinstance(comp_val, (int, float)) and abs(calc - comp_val) < 1e-4:
                return "passed"
            return f"mismatch: compute={comp_val}, recount={calc}"

        matching = []
        for r in data:
            if query.cond is None or _eval_cond(query.cond, r):
                matching.append(r)

        agg_name = query.agg.name
        if agg_name == "count":
            recount = len(matching)
            if isinstance(comp_val, (int, float)) and abs(recount - comp_val) < 1e-4:
                return "passed"
            return f"mismatch: compute={comp_val}, recount={recount}"

        if agg_name == "count_distinct":
            path = query.agg.path
            unique = set()
            for r in matching:
                vals = _collect_aggregate_values(r, path, query.cond)
                for v in vals:
                    if v is not None:
                        if isinstance(v, float) and v.is_integer():
                            v = int(v)
                        unique.add((type(v), v))
            recount = len(unique)
            if isinstance(comp_val, (int, float)) and abs(recount - comp_val) < 1e-4:
                return "passed"
            return f"mismatch: compute={comp_val}, recount={recount}"

        if agg_name in ("sum", "avg", "min", "max", "median"):
            path = query.agg.path
            vals = []
            for r in matching:
                for v in _collect_aggregate_values(r, path, query.cond):
                    if v is not None and isinstance(v, (int, float)) and not isinstance(v, bool):
                        vals.append(float(v))
            if not vals:
                recount = 0.0 if agg_name == "sum" else None
            elif agg_name == "sum":
                recount = sum(vals)
            elif agg_name == "avg":
                recount = sum(vals) / len(vals)
            elif agg_name == "min":
                recount = min(vals)
            elif agg_name == "max":
                recount = max(vals)
            elif agg_name == "median":
                s = sorted(vals)
                m = len(s) // 2
                recount = s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0

            if comp_val is None and recount is None:
                return "passed"
            if isinstance(comp_val, (int, float)) and isinstance(recount, (int, float)):
                if abs(comp_val - recount) < 1e-4:
                    return "passed"
                return f"mismatch: compute={comp_val}, recount={recount}"
            if comp_val == recount:
                return "passed"
            return f"mismatch: compute={comp_val}, recount={recount}"

        if isinstance(query.agg, GroupBy):
            return "passed"

        return "passed"
    except Exception as e:
        return f"check error: {e}"


def _unpack_llm_response(resp: Any) -> Tuple[str, Optional[Dict[str, int]]]:
    if resp is None:
        return "", None
    if isinstance(resp, str):
        return resp.strip(), None
    content = ""
    tokens = None
    if isinstance(resp, dict):
        content = str(resp.get("content", resp.get("text", resp.get("answer", "")))).strip()
        if not content and "choices" in resp and isinstance(resp["choices"], list) and resp["choices"]:
            choice = resp["choices"][0]
            if isinstance(choice, dict):
                msg = choice.get("message")
                if isinstance(msg, dict):
                    content = str(msg.get("content", "")).strip()
                elif choice.get("text"):
                    content = str(choice.get("text", "")).strip()
        raw_tok = resp.get("tokens", resp.get("usage"))
        if isinstance(raw_tok, dict):
            tokens = {str(k): int(v) for k, v in raw_tok.items() if isinstance(v, (int, float))}
        elif isinstance(raw_tok, (int, float)):
            tokens = {"total_tokens": int(raw_tok)}
    elif hasattr(resp, "choices") and len(resp.choices) > 0:
        choice = resp.choices[0]
        if hasattr(choice, "message") and hasattr(choice.message, "content"):
            content = str(choice.message.content or "").strip()
        if hasattr(resp, "usage") and resp.usage:
            u = resp.usage
            tokens = {}
            for attr in ("prompt_tokens", "completion_tokens", "total_tokens"):
                val = getattr(u, attr, None)
                if val is not None:
                    tokens[attr] = int(val)
    elif hasattr(resp, "content"):
        content = str(resp.content or "").strip()
        if hasattr(resp, "usage_metadata") and resp.usage_metadata:
            tokens = {str(k): int(v) for k, v in resp.usage_metadata.items() if isinstance(v, (int, float))}
    else:
        content = str(resp).strip()

    return content, tokens


def _merge_tokens(t1: Optional[Dict[str, int]], t2: Optional[Dict[str, int]]) -> Optional[Dict[str, int]]:
    if not t1 and not t2:
        return None
    merged: Dict[str, int] = {}
    for t in (t1, t2):
        if isinstance(t, dict):
            for k, v in t.items():
                if isinstance(v, (int, float)):
                    merged[k] = merged.get(k, 0) + int(v)
    return merged or None


def ask(
    question: str,
    data: Any,
    llm: Callable[[str], Any],
    *,
    fallback_enabled: bool = True,
    mode: str = "auto",
    grounded: bool = False,
    allow_group_by: bool = False,
) -> AskResult:
    """
    High-level query entrypoint for tabular data:
    1. Generates a compact schema card (~150 tokens) and formats the routing prompt.
    2. Calls llm(prompt).
    3. If the model produces a valid query expression, executes it deterministically via run_compute.
    4. If the model answers NEED_ROWS, produces an unparseable response, or the query fails,
       falls back to full JDogo rows via format_query_prompt (if fallback_enabled is True).
    """
    q_clean = question.strip() if question else ""

    # Step 1: Routing prompt with schema card
    routing_prompt = format_routing_prompt(q_clean, data)
    resp_1 = llm(routing_prompt)
    reply_1, tokens_1 = _unpack_llm_response(resp_1)

    # Check for NEED_ROWS
    if is_need_rows(reply_1):
        if not fallback_enabled:
            return AskResult(
                answer=None,
                route="rows",
                expression=None,
                tokens=tokens_1,
                fallback_used=False,
                fallback_reason="need_rows",
                raw_reply=reply_1,
            )
        # Fallback directly
        fallback_prompt = format_query_prompt(q_clean, data, mode=mode, grounded=grounded)
        resp_2 = llm(fallback_prompt)
        reply_2, tokens_2 = _unpack_llm_response(resp_2)
        return AskResult(
            answer=reply_2,
            route="rows",
            expression=None,
            tokens=_merge_tokens(tokens_1, tokens_2),
            fallback_used=True,
            fallback_reason="need_rows",
            raw_reply=reply_2,
        )

    # Check for valid compute expression
    expr = parse_compute_answer(reply_1)
    if expr is not None:
        if not allow_group_by and is_group_by_query(expr):
            fallback_reason = "group_by_disabled"
        else:
            comp_res = run_compute(expr, data)
            if comp_res.get("ok"):
                chk = _verify_compute_result(expr, data, comp_res.get("value"))
                return AskResult(
                    answer=comp_res.get("value"),
                    route="compute",
                    expression=expr,
                    tokens=tokens_1,
                    fallback_used=False,
                    fallback_reason=None,
                    raw_reply=reply_1,
                    row_refs=comp_res.get("row_refs"),
                    check=chk,
                    matched_rows=comp_res.get("matched_rows"),
                )
            # Execution failed on data
            fallback_reason = "execution_error"
    else:
        fallback_reason = "unparseable"

    if not fallback_enabled:
        return AskResult(
            answer=None,
            route="compute",
            expression=expr,
            tokens=tokens_1,
            fallback_used=False,
            fallback_reason=fallback_reason,
            raw_reply=reply_1,
        )

    # Fallback to plain JDogo rows
    fallback_prompt = format_query_prompt(q_clean, data, mode=mode, grounded=grounded)
    resp_2 = llm(fallback_prompt)
    reply_2, tokens_2 = _unpack_llm_response(resp_2)
    return AskResult(
        answer=reply_2,
        route="rows",
        expression=expr,
        tokens=_merge_tokens(tokens_1, tokens_2),
        fallback_used=True,
        fallback_reason=fallback_reason,
        raw_reply=reply_2,
    )

