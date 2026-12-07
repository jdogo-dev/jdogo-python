"""
JDogo key-preserving Legible encoder (what JDogo AUTO ships), ported from
com.jdogo.core.doc.DocCodec.encodeLegibleKeys so Python callers send the same payload the
benchmarks measured.

Output is byte-identical to Java for JSON-like input (dict / list / str / int / float / bool /
None) as Jackson parses it; this is checked against conformance_encode_vectors.json. Known gap:
Java 17's Double.toString is not always the shortest representation, so exotic doubles (e.g.
values near the limits of double precision) may print differently; the decoded value is the same.

    >>> from jdogo.prompt import instruction_for, format_prompt
    >>> payload = jdogo.encode(rows, mode="readable")
    >>> prompt = format_prompt(rows, question)   # instruction + Data + Question layout
"""

import heapq
import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["encode_legible_keys", "encode_legible_keys_dense", "encode_hybrid",
           "instruction_for", "format_prompt", "layout", "layout_counted", "table_rows", "is_wide_sparse"]

_ABSENT = object()
_ANY, _OBJ, _ARR, _CONST, _PREFIX = 0, 1, 2, 3, 5

SPARSE_MIN_COLUMNS = 8
SPARSE_MAX_FILL = 0.5
# A prompt table also uses '@:' rows when one of its columns is missing from this share of the rows (and the
# rows are not much longer): models count names reliably, but miscount empty cells between commas.
PROMPT_MISSING_SHARE = 0.2
PROMPT_HYBRID_MAX_GROWTH = 1.5
_ISO_DATE_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2})?)?$")
COLLAPSE_THRESHOLD = 0.5
_COLLAPSE_SAMPLE_ROWS = 256
_UNIFORM_SAMPLE_ROWS = 64
_BOUNDARY_SEPARATORS = "_-:/.@#"

_CTRL = {chr(i) for i in range(0x20)}
_UNSAFE_PLAIN = _CTRL | set(',[]{}"\\;')
_UNSAFE_WRAP = _UNSAFE_PLAIN | {"(", ")"}
_UNSAFE_KEY = _CTRL | set(',[]{}()"\\;=:@?+^$')

_HYBRID_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*")
_NUMBER_TOKEN = re.compile(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?")


# ------------------------------------------------------------------ Java string semantics

def _u16(s: str) -> List[int]:
    b = s.encode("utf-16-le", "surrogatepass")
    return [b[i] | (b[i + 1] << 8) for i in range(0, len(b), 2)]


def _from_u16(units: List[int]) -> str:
    return b"".join(u.to_bytes(2, "little") for u in units).decode("utf-16-le", "surrogatepass")


def _len16(s: str) -> int:
    return len(s) + sum(1 for ch in s if ord(ch) > 0xFFFF)


def _is_surrogate(u: int) -> bool:
    return 0xD800 <= u <= 0xDFFF


def _is_letter(u: int) -> bool:
    return not _is_surrogate(u) and unicodedata.category(chr(u)).startswith("L")


def _is_digit(u: int) -> bool:
    return not _is_surrogate(u) and unicodedata.category(chr(u)) == "Nd"


def _is_whitespace(u: int) -> bool:
    if u in (0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x1C, 0x1D, 0x1E, 0x1F):
        return True
    if _is_surrogate(u) or u in (0x00A0, 0x2007, 0x202F):
        return False
    return unicodedata.category(chr(u)) in ("Zs", "Zl", "Zp")


def _is_letter_or_digit_char(ch: str) -> bool:
    # Java checks one UTF-16 unit; a character outside the BMP is a surrogate there.
    u = ord(ch)
    return u <= 0xFFFF and (_is_letter(u) or _is_digit(u))


def _jtype(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    if isinstance(v, dict):
        return "map"
    if isinstance(v, list):
        return "list"
    return "other"


def _jeq(a: Any, b: Any) -> bool:
    """java.util.Objects.equals for Jackson-parsed values (Integer != Double, true != 1)."""
    if a is b:
        return True
    ta, tb = _jtype(a), _jtype(b)
    if ta != tb:
        return False
    if ta == "float":
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    if ta == "map":
        return len(a) == len(b) and all(k in b and _jeq(v, b[k]) for k, v in a.items())
    if ta == "list":
        return len(a) == len(b) and all(_jeq(x, y) for x, y in zip(a, b))
    return a == b


def _jkey(v: Any) -> Any:
    return (_jtype(v), v) if _jtype(v) in ("bool", "int", "float", "str", "null") else (_jtype(v), id(v))


def _java_double_str(d: float) -> str:
    """Double.toString: plain decimal for 1e-3 <= |d| < 1e7, else d.dddE<exp>."""
    if math.isnan(d) or math.isinf(d):
        return "null"  # not a JSON number: null, as JSON.stringify and pandas write it
    if d == 0:
        return "-0.0" if math.copysign(1.0, d) < 0 else "0.0"
    sign = "-" if d < 0 else ""
    r = repr(abs(d))
    if "e" in r or "E" in r:
        m, _, e = r.lower().partition("e")
        e10 = int(e)
    else:
        m, e10 = r, 0
    if "." in m:
        ip, fp = m.split(".")
    else:
        ip, fp = m, ""
    digits = (ip + fp).lstrip("0")
    lead_zeros = len(ip + fp) - len((ip + fp).lstrip("0"))
    point = len(ip) + e10 - lead_zeros  # position of decimal point relative to digits
    digits = digits.rstrip("0") or "0"
    a = abs(d)
    if 1e-3 <= a < 1e7:
        if point <= 0:
            s = "0." + "0" * (-point) + digits
        elif point >= len(digits):
            s = digits + "0" * (point - len(digits)) + ".0"
        else:
            s = digits[:point] + "." + digits[point:]
        return sign + s
    exp10 = point - 1
    return sign + digits[0] + "." + (digits[1:] or "0") + "E" + str(exp10)


def _quote(s: str) -> str:
    if not any(c < " " or c in '"\\' for c in s):
        return '"' + s + '"'
    out = ['"']
    for c in s:
        if c == '"':
            out.append('\\"')
        elif c == "\\":
            out.append("\\\\")
        elif c == "\n":
            out.append("\\n")
        elif c == "\r":
            out.append("\\r")
        elif c == "\t":
            out.append("\\t")
        elif c == "\b":
            out.append("\\b")
        elif c == "\f":
            out.append("\\f")
        elif c < " ":
            out.append("\\u%04x" % ord(c))
        else:
            out.append(c)
    out.append('"')
    return "".join(out)


def _looks_numeric(s: str) -> bool:
    n = len(s)
    if n == 0:
        return False
    c0 = s[0]
    if c0 != "-" and c0 != "." and not ("0" <= c0 <= "9"):
        return False
    i = 1 if c0 == "-" else 0
    ds = i
    while i < n and "0" <= s[i] <= "9":
        i += 1
    int_digits, frac = i - ds, 0
    if i < n and s[i] == ".":
        i += 1
        fs = i
        while i < n and "0" <= s[i] <= "9":
            i += 1
        frac = i - fs
        if frac == 0:
            return False
    if int_digits == 0 and frac == 0:
        return False
    if i < n and s[i] in "eE":
        i += 1
        if i < n and s[i] in "+-":
            i += 1
        es = i
        while i < n and "0" <= s[i] <= "9":
            i += 1
        if i == es:
            return False
    return i == n


def _edge_space(s: str) -> bool:
    return s[0] in " \t" or s[-1] in " \t"


def _needs_quote_raw(s: str, in_wrap: bool, prefix: bool) -> bool:
    if not s or _edge_space(s):
        return True
    unsafe = _UNSAFE_WRAP if in_wrap else _UNSAFE_PLAIN
    return any(ch in unsafe or (prefix and ch in "+$^") for ch in s)


def _needs_quote_value(s: str, in_wrap: bool, top: bool) -> bool:
    if not s or _edge_space(s):
        return True
    if top and (s[0] in ("@", "\ufeff") or s.startswith("!JDOGO/")):  # spec 2.3 rule 7.3
        return True
    unsafe = _UNSAFE_WRAP if in_wrap else _UNSAFE_PLAIN
    if any(ch in unsafe for ch in s):
        return True
    if s in ("~", "^", "true", "null", "false"):
        return True
    return _looks_numeric(s)


def _write_string(s: str, in_wrap: bool, top: bool) -> str:
    return _quote(s) if _needs_quote_value(s, in_wrap, top) else s


def _write_raw_string(s: str, in_wrap: bool) -> str:
    return _quote(s) if _needs_quote_raw(s, in_wrap, False) else s


def _write_key(k: str) -> str:
    if not k or _edge_space(k) or any(ch in _UNSAFE_KEY for ch in k):
        return _quote(k)
    return k


def _num_token(n: Any) -> str:
    """DocEscaper.appendNumToken."""
    if isinstance(n, int):
        return str(n)
    if math.isnan(n) or math.isinf(n):
        return "null"
    if n == math.floor(n) and abs(n) < 1e15:
        return str(int(n))
    s = _java_double_str(n)
    if s.startswith("0."):
        return s[1:]
    if s.startswith("-0."):
        return "-" + s[2:]
    return s


def _write_inline(v: Any, in_wrap: bool, top: bool) -> str:
    if v is None:
        return "~"
    if isinstance(v, str):
        return _write_string(v, in_wrap, top)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _java_double_str(v)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_write_inline(e, in_wrap, False) for e in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(_write_key(k) + ":" + _write_inline(e, in_wrap, False) for k, e in v.items()) + "}"
    raise TypeError("Unsupported value: %r" % type(v))


# ------------------------------------------------------------------ field model

class _Field:
    __slots__ = ("name", "kind", "sub", "wrapped", "const_val", "prefix", "suffix", "trim_integral")

    def __init__(self, name: str):
        self.name = name
        self.kind = _ANY
        self.sub: Optional[List["_Field"]] = None
        self.wrapped = False
        self.const_val: Any = None
        self.prefix: Optional[str] = None
        self.suffix: Optional[str] = None
        self.trim_integral = False


class _Opts:
    def __init__(self, nest: bool, question: Optional[str]):
        self.nest = nest
        self.question = question
        self.saw_nested = False


def _cell_count(fields: List[_Field]) -> int:
    c = 0
    for f in fields:
        if f.kind == _CONST:
            continue
        c += _cell_count(f.sub) if (f.kind == _OBJ and not f.wrapped) else 1
    return c


# ------------------------------------------------------------------ shape inference

def _union_key_shape(maps: List[dict]) -> Optional[Tuple[List[str], bool]]:
    if not maps:
        return [], True
    first = maps[0]
    expected = len(first)
    if all(len(m) == expected for m in maps[1:]):
        u = list(first.keys())
        if not all(isinstance(k, str) for k in u):
            return None
        if all(list(m.keys()) == u for m in maps[1:]):
            return u, True
    first_seen: Dict[str, int] = {}
    succ: Dict[str, set] = {}
    indeg: Dict[str, int] = {}
    for m in maps:
        prev = None
        for k in m.keys():
            if not isinstance(k, str):
                return None
            if k not in first_seen:
                first_seen[k] = len(first_seen)
                indeg[k] = 0
            if prev is not None:
                s = succ.setdefault(prev, set())
                if k not in s:
                    s.add(k)
                    indeg[k] += 1
            prev = k
    ready = [(first_seen[k], k) for k, d in indeg.items() if d == 0]
    heapq.heapify(ready)
    out: List[str] = []
    while ready:
        _, k = heapq.heappop(ready)
        out.append(k)
        for nx in succ.get(k, ()):
            indeg[nx] -= 1
            if indeg[nx] == 0:
                heapq.heappush(ready, (first_seen[nx], nx))
    if len(out) != len(first_seen):
        return None
    return out, False


def _build_fields(maps: List[dict], o: _Opts) -> Optional[List[_Field]]:
    shape = _union_key_shape(maps)
    return _build_fields_shape(maps, o, shape) if shape is not None else None


def _build_fields_shape(maps: List[dict], o: _Opts, shape: Tuple[List[str], bool]) -> Optional[List[_Field]]:
    keys, uniform = shape
    if not keys:
        return None
    n_maps = len(maps)
    sample = _UNIFORM_SAMPLE_ROWS if (uniform and n_maps > _UNIFORM_SAMPLE_ROWS) else n_maps
    rows = maps[:sample] if uniform else maps
    cols = [[m[k] if k in m else _ABSENT for m in rows] for k in keys]
    out: List[_Field] = []
    for i, k in enumerate(keys):
        f = _build_field(k, cols[i], o, i == 0)
        if f.kind == _CONST and sample < n_maps:
            for m in maps[sample:]:
                if not _jeq(f.const_val, m.get(k)):
                    f.kind, f.const_val = _ANY, None
                    break
        elif f.kind == _PREFIX and sample < n_maps:
            for m in maps[sample:]:
                v = m.get(k)
                if (not isinstance(v, str) or (f.prefix is not None and not v.startswith(f.prefix))
                        or (f.suffix is not None and not v.endswith(f.suffix))):
                    f.kind, f.prefix, f.suffix = _ANY, None, None
                    break
        out.append(f)
    _apply_collapse_guard(out, keys, maps)
    return out


def _build_field(name: str, vals: List[Any], o: _Opts, is_first: bool) -> _Field:
    has_absent = has_null = complex_ = seen = False
    for v in vals:
        if v is _ABSENT:
            has_absent = True
        elif v is None:
            has_null = True
        elif not seen:
            seen = True
            complex_ = isinstance(v, (dict, list))
    if not complex_ and o.nest:
        f = _Field(name)
        if not has_absent and len(vals) >= 2:
            _optimize_leaf(f, vals, o, is_first)
        return f
    present = [v for v in vals if v is not _ABSENT]
    non_null = [v for v in present if v is not None]
    if o.nest and non_null:
        if all(isinstance(v, dict) for v in non_null):
            sub = _build_fields(non_null, o)
            if sub:
                f = _Field(name)
                f.kind, f.sub, f.wrapped = _OBJ, sub, has_absent or has_null
                o.saw_nested = True
                return f
        elif all(isinstance(v, list) for v in non_null):
            elems: List[dict] = []
            null_elem = bad = False
            for v in non_null:
                for e in v:
                    if e is None:
                        null_elem = True
                    elif isinstance(e, dict):
                        elems.append(e)
                    else:
                        bad = True
                        break
                if bad:
                    break
            if not bad and elems:
                sub = _build_fields(elems, o)
                if sub:
                    f = _Field(name)
                    f.kind, f.sub = _ARR, sub
                    f.wrapped = null_elem or _cell_count(sub) <= 1
                    o.saw_nested = True
                    return f
    f = _Field(name)
    if not has_absent and len(present) >= 2:
        _optimize_leaf(f, present, o, is_first)
    return f


# ------------------------------------------------------------------ leaf optimisation

def _snap_prefix(vals: List[Any]) -> str:
    if not vals or not isinstance(vals[0], str):
        return ""
    units = []
    for v in vals:
        if not isinstance(v, str):
            return ""
        units.append(_u16(v))
    lcp = units[0]
    for s in units[1:]:
        k, m = 0, min(len(lcp), len(s))
        while k < m and lcp[k] == s[k]:
            k += 1
        if k == 0:
            return ""
        if k < len(lcp):
            lcp = lcp[:k]
    best = 0
    seps = {ord(c) for c in _BOUNDARY_SEPARATORS}
    for i, c in enumerate(lcp):
        if c in seps:
            best = i + 1
        elif _is_letter(c):
            if all(len(s) > i + 1 and _is_digit(s[i + 1]) for s in units):
                best = i + 1
    if best > 0 and 0xD800 <= lcp[best - 1] <= 0xDBFF:
        best -= 1
    return _from_u16(lcp[:best])


def _snap_suffix(vals: List[Any], pfx_len: int) -> str:
    if not vals or not isinstance(vals[0], str):
        return ""
    f16 = _u16(vals[0])
    if len(f16) <= pfx_len:
        return ""
    s0 = f16[pfx_len:]
    max_k = len(s0)
    for v in vals[1:]:
        if not isinstance(v, str):
            return ""
        s16 = _u16(v)
        if len(s16) <= pfx_len:
            return ""
        cur = s16[pfx_len:]
        k, m = 0, min(max_k, len(cur))
        while k < m and s0[len(s0) - 1 - k] == cur[len(cur) - 1 - k]:
            k += 1
        max_k = k
        if max_k == 0:
            return ""
    common = s0[len(s0) - max_k:]
    seps = {ord(c) for c in _BOUNDARY_SEPARATORS}
    for i, c in enumerate(common):
        if c in seps:
            return _from_u16(common[i:])
    return ""


def _is_identifier_column(name: str, vals: List[Any], is_first: bool) -> bool:
    lower = name.lower()
    if lower in ("id", "key", "uuid", "ref", "sku") or lower.endswith(("_id", "_key", "_uuid", "_ref")):
        return True
    if is_first and vals:
        seen = set()
        for v in vals:
            if v is None:
                return False
            key = _jkey(v)
            if key in seen:
                return False
            seen.add(key)
        return True
    return False


def _quoted_by_question(vals: List[Any], question: Optional[str]) -> bool:
    if not question:
        return False
    seen = set()
    for v in vals:
        if not isinstance(v, str) or _len16(v) < 2 or v in seen:
            continue
        seen.add(v)
        frm = 0
        while True:
            at = question.find(v, frm)
            if at < 0:
                break
            end = at + len(v)
            left_ok = at == 0 or not _is_letter_or_digit_char(question[at - 1])
            right_ok = end == len(question) or not _is_letter_or_digit_char(question[end])
            if left_ok and right_ok:
                return True
            frm = at + 1
        if len(seen) > 2000:
            break
    return False


def _is_bare_number(s: str) -> bool:
    if not s:
        return False
    digit = False
    for c in s:
        if "0" <= c <= "9":
            digit = True
        elif c not in ".-+":
            return False
    return digit


def _strip_inner(s: str, pfx: str, sfx: str) -> str:
    return s[len(pfx):len(s) - len(sfx)] if sfx else s[len(pfx):]


def _stripping_leaves_bare_numbers(vals: List[Any], pfx: str, sfx: str) -> bool:
    non_null = numeric = 0
    need = _len16(pfx) + _len16(sfx)
    for v in vals:
        if not isinstance(v, str):
            continue
        non_null += 1
        if _len16(v) < need:
            continue
        if _is_bare_number(_strip_inner(v, pfx, sfx)):
            numeric += 1
    return non_null > 0 and numeric * 2 >= non_null


def _tok_est(s: Optional[str]) -> int:
    if not s:
        return 0
    u = _u16(s)
    tokens, i, n = 0, 0, len(u)
    while i < n:
        c = u[i]
        j = i
        if 0x30 <= c <= 0x39:
            while j < n and 0x30 <= u[j] <= 0x39:
                j += 1
            tokens += (j - i + 2) // 3
        elif _is_letter(c):
            while j < n and _is_letter(u[j]):
                j += 1
            tokens += max(1, (j - i + 2) // 4)
        elif _is_whitespace(c):
            j += 1
        else:
            j += 1
            tokens += 1
        i = j
    return max(1, tokens)


def _tok_est_str(s: Optional[str]) -> int:
    if not s:
        return 1
    cost = _tok_est(s)
    if _needs_quote_raw(s, False, False):
        cost += 2
    return cost


def _raw_prefix(p: str) -> str:
    return _quote(p) if _needs_quote_raw(p, False, True) else p


def _optimize_leaf(f: _Field, vals: List[Any], o: _Opts, is_first: bool) -> None:
    f.trim_integral = True
    first = vals[0]
    if all(_jeq(first, v) for v in vals):
        f.kind, f.const_val = _CONST, first
        return
    if not all(isinstance(v, str) for v in vals):
        return
    n = len(vals)
    # Dates and timestamps stay whole: a model compares them with the times a question names.
    is_ident = (_is_identifier_column(f.name, vals, is_first) or _quoted_by_question(vals, o.question)
                or all(_ISO_DATE_TIME.match(v) for v in vals))
    pfx = "" if is_ident else _snap_prefix(vals)
    sfx = "" if is_ident else _snap_suffix(vals, _len16(pfx))
    if (pfx or sfx) and _stripping_leaves_bare_numbers(vals, pfx, sfx):
        if sfx and not _stripping_leaves_bare_numbers(vals, "", sfx):
            pfx = ""
        elif pfx and sfx and not _stripping_leaves_bare_numbers(vals, pfx, ""):
            sfx = ""
        else:
            pfx = sfx = ""
    can_prefix = not is_ident and n >= 3 and (_len16(pfx) >= 2 or _len16(sfx) >= 2)
    if not can_prefix:
        return
    best = sum(_tok_est_str(v) for v in vals) * 0.95
    pc = 0.0
    if pfx:
        pc += _tok_est(_raw_prefix(pfx)) + 1
    if sfx:
        pc += _tok_est(_raw_prefix(sfx)) + 1
    for v in vals:
        pc += _tok_est_str(_strip_inner(v, pfx, sfx))
    if pc < best:
        f.kind = _PREFIX
        f.prefix = pfx or None
        f.suffix = sfx or None


# ------------------------------------------------------------------ collapse guard

def _strip_affix16(s: Optional[str], pfx: Optional[str], sfx: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    u = _u16(s)
    start = _len16(pfx) if pfx is not None else 0
    end = len(u) - _len16(sfx) if sfx is not None else len(u)
    if start > end:
        return None
    return _from_u16(u[start:end])


def _scalar_text(v: Any) -> Optional[str]:
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _java_double_str(v)
    return None


def _apply_collapse_guard(fields: List[_Field], keys: List[str], maps: List[dict]) -> None:
    n_rows = min(len(maps), _COLLAPSE_SAMPLE_ROWS)
    if n_rows < 2 or len(fields) < 2:
        return
    raw = [[_scalar_text(maps[r].get(k)) for r in range(n_rows)] for k in keys]
    for k, f in enumerate(fields):
        if f.kind != _PREFIX:
            continue
        pfx, sfx = f.prefix, f.suffix
        has_p, has_s = bool(pfx), bool(sfx)
        candidates = [(pfx, sfx)]
        if has_p and has_s:
            candidates += [(None, sfx), (pfx, None)]
        for cp, cs in candidates:
            if not _collides(k, cp, cs, fields, raw, n_rows):
                f.prefix, f.suffix = cp, cs
                break
        else:
            f.kind, f.prefix, f.suffix = _ANY, None, None


def _collides(k: int, pfx: Optional[str], sfx: Optional[str], fields: List[_Field], raw: List[List[Optional[str]]], n_rows: int) -> bool:
    limit = math.ceil(n_rows * COLLAPSE_THRESHOLD)
    for j, g in enumerate(fields):
        if j == k or g.kind not in (_ANY, _PREFIX):
            continue
        hits = 0
        for r in range(n_rows):
            mine = _strip_affix16(raw[k][r], pfx, sfx)
            theirs = _strip_affix16(raw[j][r], g.prefix, g.suffix) if g.kind == _PREFIX else raw[j][r]
            if mine is not None and mine == theirs:
                hits += 1
                if hits >= limit:
                    return True
    return False


# ------------------------------------------------------------------ writers

def _write_specs(fields: List[_Field]) -> str:
    parts = []
    for f in fields:
        s = _write_key(f.name)
        if f.kind == _OBJ:
            s += ("?" if f.wrapped else "") + "{" + _write_specs(f.sub) + "}"
        elif f.kind == _ARR:
            s += "[]" + ("?" if f.wrapped else "") + "{" + _write_specs(f.sub) + "}"
        elif f.kind == _CONST:
            s += "=" + _write_inline(f.const_val, False, False)
        elif f.kind == _PREFIX:
            if f.prefix:
                s += "^" + _raw_prefix(f.prefix)
            if f.suffix:
                s += "$" + _raw_prefix(f.suffix)
        parts.append(s)
    return ",".join(parts)


def _write_leaf(f: _Field, v: Any, in_wrap: bool) -> str:
    if f.kind == _PREFIX:
        if v is None:
            return "~"
        s = v
        start = len(f.prefix) if f.prefix else 0
        end = len(s) - len(f.suffix) if f.suffix else len(s)
        if start > end or start > len(s) or end < 0:
            return _write_raw_string(s, in_wrap)
        mid = s[start:end]
        if mid[:1] in ("~", "^"):
            return _quote(mid)  # a bare leading '~' or '^' reads as null or ditto (spec 2.3 rule 7.2)
        return _write_raw_string(mid, in_wrap)
    if (f.trim_integral and isinstance(v, float) and not math.isinf(v) and not math.isnan(v)
            and v == math.floor(v) and abs(v) < 1e15 and not (v == 0 and math.copysign(1.0, v) < 0)):
        return str(int(v))
    return _write_inline(v, in_wrap, False)


def _write_fields(out: List[str], fields: List[_Field], m: dict, started: bool, in_wrap: bool) -> bool:
    for f in fields:
        if f.kind == _CONST:
            continue
        v = m[f.name] if f.name in m else _ABSENT
        if f.kind == _OBJ:
            if not f.wrapped:
                started = _write_fields(out, f.sub, v, started, in_wrap)
                continue
            if started:
                out.append(",")
            started = True
            if v is _ABSENT:
                continue
            if v is None:
                out.append("~")
                continue
            out.append("(")
            _write_fields(out, f.sub, v, False, True)
            out.append(")")
        elif f.kind == _ARR:
            if started:
                out.append(",")
            started = True
            if v is _ABSENT:
                continue
            if v is None:
                out.append("~")
                continue
            out.append("[")
            for i, e in enumerate(v):
                if i > 0:
                    out.append(";")
                if f.wrapped:
                    if e is None:
                        out.append("~")
                        continue
                    out.append("(")
                    _write_fields(out, f.sub, e, False, True)
                    out.append(")")
                else:
                    _write_fields(out, f.sub, e, False, in_wrap)
            out.append("]")
        else:
            if started:
                out.append(",")
            started = True
            if v is _ABSENT:
                continue
            out.append(_write_leaf(f, v, in_wrap))
    return started


def _table(lead: str, fields: List[_Field], rows: List[dict], keys: Optional[List[str]], uniform: bool) -> Optional[str]:
    out = [lead, _write_specs(fields)]
    flat = all(f.kind not in (_OBJ, _ARR) for f in fields)
    if flat and keys is None and uniform:
        live = [f for f in fields if f.kind != _CONST]
        for m in rows:
            out.append("\n")
            out.append(",".join(_write_leaf(f, m[f.name], False) for f in live))
        return "".join(out)
    for r, m in enumerate(rows):
        out.append("\n")
        mark = len(out)
        started = False
        if keys is not None:
            out.append(_write_raw_string(keys[r], False))
            started = True
        _write_fields(out, fields, m, started, False)
        if all(not x for x in out[mark:]):
            return None
    return "".join(out)


def _matrix(rows: List[list]) -> Optional[str]:
    for r in rows:
        if not r or any(isinstance(x, (dict, list)) for x in r):
            return None
    return "@[]" + "".join("\n" + ",".join(_write_inline(x, False, False) for x in r) for r in rows)


def _encode_with(v: Any, o: _Opts) -> Optional[str]:
    if isinstance(v, list):
        if not v:
            return None
        if all(isinstance(e, dict) for e in v):
            shape = _union_key_shape(v)
            if shape is None or not shape[0]:
                return None
            fields = _build_fields_shape(v, o, shape)
            if not fields or _cell_count(fields) == 0:
                return None
            return _table("@", fields, v, None, shape[1])
        if len(v) >= 2 and all(isinstance(e, list) for e in v):
            return _matrix(v)
        return None
    if isinstance(v, dict):
        if not v:
            return None
        if len(v) >= 2 and all(isinstance(e, dict) for e in v.values()):
            maps = list(v.values())
            shape = _union_key_shape(maps)
            if shape is not None and shape[0]:
                fields = _build_fields_shape(maps, o, shape)
                if fields and _cell_count(fields) > 0:
                    return _table("@{}", fields, maps, list(v.keys()), shape[1])
        one = [v]
        shape = _union_key_shape(one)
        if shape is None or not shape[0]:
            return None
        fields = _build_fields_shape(one, o, shape)
        if not fields or _cell_count(fields) == 0:
            return None
        return _table("@=", fields, one, None, shape[1])
    return None


# ------------------------------------------------------------------ hybrid rows

def _is_hybrid_scalar(v: Any) -> bool:
    return v is None or isinstance(v, (str, int, float, bool))


def _write_hybrid_scalar(v: Any) -> str:
    if v is None:
        return "~"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        t = _num_token(v)
        # Record lines keep a fraction's leading zero (spec 2.3 rule 7.4): every record reader takes 0.5 as a number.
        return "0" + t if t.startswith(".") else ("-0" + t[1:] if t.startswith("-.") else t)
    s = v
    bare = (s != "" and s not in ("~", "true", "false") and not _NUMBER_TOKEN.fullmatch(s)
            and s[0] not in "{[" and not any(c <= " " or c in ',="\\' for c in s))
    return s if bare else _quote(s)


def is_wide_sparse(rows: List[Any]) -> bool:
    """True for a list of objects whose union of keys is wide (>= 8) and mostly (> 50%) absent per row."""
    if len(rows) < 2 or not all(isinstance(r, dict) for r in rows):
        return False
    keys = set()
    present = 0
    for r in rows:
        keys.update(r.keys())
        present += len(r)
    if len(keys) < SPARSE_MIN_COLUMNS:
        return False
    return present < SPARSE_MAX_FILL * len(keys) * len(rows)


def has_missing_column(rows: List[Any]) -> bool:
    """True for 5+ objects where some field is missing from at least PROMPT_MISSING_SHARE of the rows."""
    if len(rows) < 5 or not all(isinstance(r, dict) for r in rows):
        return False
    counts: Dict[str, int] = {}
    for r in rows:
        for k in r:
            counts[k] = counts.get(k, 0) + 1
    if len(counts) < 3:
        return False
    return any(len(rows) - c >= PROMPT_MISSING_SHARE * len(rows) for c in counts.values())


def encode_hybrid(rows: List[dict]) -> Optional[str]:
    """'@:' + leading columns every row has, then one row per line: those as CSV, the rest as name=value."""
    dense: Optional[List[str]] = None
    for m in rows:
        prefix: List[str] = []
        for k, val in m.items():
            if not isinstance(k, str) or not _HYBRID_NAME.fullmatch(k):
                return None
            if dense is not None and len(prefix) >= len(dense):
                continue
            if dense is not None and dense[len(prefix)] != k:
                break
            if not _is_hybrid_scalar(val):
                break
            prefix.append(k)
        if dense is None:
            dense = prefix
        elif len(prefix) < len(dense):
            dense = dense[:len(prefix)]
    if not dense and any(not m for m in rows):
        return None
    for m in rows:
        for k in m:
            if not isinstance(k, str) or not _HYBRID_NAME.fullmatch(k):
                return None
    out = ["@:", ",".join(dense)]
    for m in rows:
        out.append("\n")
        i = 0
        first = True
        for k, val in m.items():
            if i < len(dense):
                if i > 0:
                    out.append(",")
                out.append(_write_hybrid_scalar(val))
                i += 1
                first = False
                continue
            if not first:
                out.append(" ")
            first = False
            out.append(k + "=")
            out.append(_write_hybrid_scalar(val) if _is_hybrid_scalar(val) else _write_inline(val, False, False))
    return "".join(out)


# ------------------------------------------------------------------ public API

def _encode(v: Any, question: Optional[str], dense_sparse: bool) -> str:
    nested = _Opts(True, question)
    res = _encode_with(v, nested)
    if res is None or nested.saw_nested:
        flat = _encode_with(v, _Opts(False, question))
        if flat is not None and (res is None or _len16(flat) <= _len16(res)):
            res = flat
    if (isinstance(v, list) and len(v) >= 2 and all(isinstance(r, dict) for r in v)
            and (res is None or (not dense_sparse and res[0] == "@" and is_wide_sparse(v)))):
        hybrid = encode_hybrid(v)
        if hybrid is not None:
            return hybrid
    if (not dense_sparse and res is not None and res[:1] == "@" and res[:2] != "@:" and isinstance(v, list)
            and has_missing_column(v)):
        hybrid = encode_hybrid(v)
        if hybrid is not None and _len16(hybrid) <= PROMPT_HYBRID_MAX_GROWTH * _len16(res):
            return hybrid
    if res is not None:
        return res
    return _write_inline(v, False, True)


def encode_legible_keys(v: Any, question: Optional[str] = None) -> str:
    """Key-preserving Legible JDogo (Java DocCodec.encodeLegibleKeys). Columns the question quotes stay verbatim."""
    return _encode(v, question, False)


def encode_legible_keys_dense(v: Any, question: Optional[str] = None) -> str:
    """Like encode_legible_keys, but wide sparse rows stay one CSV table instead of '@:' hybrid rows."""
    return _encode(v, question, True)


_CONCISE = "JDogo: '@' header (^P prefix, $S suffix), rows newline-separated, '~' null."
_DICT = "JDogo: '@' header (dictionary '@v1;v2' indexed 0,1..), rows newline-separated, '~' null."


def instruction_for(payload: str) -> str:
    """Plain-language instruction naming only the header features the payload uses (Java JDogoAI.instructionFor)."""
    if not payload or payload[0] != "@":
        return _CONCISE
    if payload.startswith("@:"):
        nl0 = payload.find("\n")
        cols = payload[2:] if nl0 < 0 else payload[2:nl0]
        rows = payload.count("\n")
        lead = "Each row lists" if not cols else "Each row starts with " + cols.replace(",", ", ") + " (comma-separated), then lists"
        return ("Data has " + _count_text(rows) + ", one per line after the '@:' header line. " + lead
                + " only the other fields it has, as name=value separated by spaces; a field not listed is missing from that row."
                + (" '~' is null." if ("=~" in payload or ",~" in payload) else ""))
    nl = payload.find("\n")
    header = payload[1:] if nl < 0 else payload[1:nl]
    body = "" if nl < 0 else payload[nl + 1:]
    if ";" in header or "+" in header:
        return _DICT if ";" in header else _CONCISE
    keyed = header.startswith("{}")
    if keyed:
        header = header[2:]
    try:
        specs = _parse_header(header)
    except ValueError:
        return _CONCISE
    nulls = body.startswith("~,") or ",~," in body or ",~\n" in body or "\n~," in body or body.endswith(",~")
    lines = body.split("\n")
    rows = sum(1 for line in lines if line)
    empty = any(line.startswith(",") or line.endswith(",") or ",," in line for line in lines)
    cells: List[str] = []
    notes: List[str] = []
    nested = _describe(specs, cells, notes)
    rows_text = _count_text(rows)
    if nested:
        out = ("Data is a table of " + rows_text + ", one per line after the '@' header line. Each row's cells, in order: "
               + ("key, " if keyed else "") + ", ".join(cells) + ".")
    else:
        out = "Data is a CSV table of " + rows_text + ": the first line (after '@') names the columns, then one row per line."
        if keyed:
            out += " '@{}': each row starts with its key name."
    for n in notes:
        out += " " + n
    if nulls:
        out += " '~' is null."
    if empty:
        out += " An empty cell means the row does not have that field."
    return out


_CONST_NOTE = "'col=V' means every row has value V; that column is not repeated in the rows."


class _Spec:
    __slots__ = ("raw", "name", "prefix", "suffix", "const", "kind", "wrapped", "sub")

    def __init__(self):
        self.raw = self.name = ""
        self.prefix = self.suffix = self.const = None
        self.kind = 0
        self.wrapped = False
        self.sub: List["_Spec"] = []


def _count_text(rows: int) -> str:
    # "all N rows (the complete result...)": told only "N rows", a model that cannot count the lines by eye takes the
    # table for a summary or a cut-off page and fetches again (Qwen3.8 Flash, 5 of 5 fetch runs; agent benchmark).
    return str(rows) + (" row" if rows == 1 else " rows") if rows < 2 else "all " + str(rows) + " rows (the complete result; nothing was left out)"


def _describe(specs: List[_Spec], cells: List[str], notes: List[str], rel: str = "", abs_: str = "") -> bool:
    # Columns of a flattened object are named by their path (head.ref, base.ref), and each list or wrapped object
    # is described before the lists inside it: bare names made "ref, sha, ref, sha" ambiguous, and inner-first
    # notes described a nested list before its parent. rel: path inside the row or list entry; abs_: from the row.
    nested = False
    for s in specs:
        if s.const is not None:
            if _CONST_NOTE not in notes:
                notes.append(_CONST_NOTE)
            continue
        if s.kind == 1 and not s.wrapped:
            nested = True
            _describe(s.sub, cells, notes, rel + s.name + ".", abs_ + s.name + ".")
            continue
        path = abs_ + s.name
        name = rel + s.name
        cells.append(f'"{name}"' if "," in name else name)
        if s.kind in (1, 2):
            nested = True
            sub: List[str] = []
            inner: List[str] = []
            _describe(s.sub, sub, inner, "", path + ".")
            if s.kind == 1:
                notes.append(path + " is written as (" + ",".join(sub) + "), left empty when missing.")
            else:
                notes.append(path + " is a list in [ ] with one entry per ';'; each entry is "
                             + ("(" + ",".join(sub) + ") or ~" if s.wrapped else ",".join(sub)) + ".")
            for n in inner:
                if n != _CONST_NOTE or n not in notes:
                    notes.append(n)
        elif s.prefix is not None or s.suffix is not None:
            # Describe the column, not a task: told to "add" text, some models narrate doing it instead of answering.
            if s.prefix is not None and s.suffix is not None:
                what = "starts with '" + s.prefix + "' and ends with '" + s.suffix + "'"
            elif s.prefix is not None:
                what = "starts with '" + s.prefix + "'"
            else:
                what = "ends with '" + s.suffix + "'"
            notes.append("In column " + path + " (header '" + s.raw + "'), every value " + what
                         + "; the rows leave that part out.")
    return nested


def _scan_header_value(h: str, p: int, stops: str) -> int:
    depth = 0
    while p < len(h):
        c = h[p]
        if c == '"':
            p += 1
            while p < len(h) and h[p] != '"':
                if h[p] == "\\":
                    p += 1
                p += 1
            p += 1
            continue
        if c in "[{(":
            if depth == 0 and c in stops:
                return p
            depth += 1
        elif c in "]})":
            if depth == 0:
                return p
            depth -= 1
        elif depth == 0 and c in stops:
            return p
        p += 1
    return p


def _unquote_header(s: str) -> str:
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return s


def _parse_header(h: str) -> List[_Spec]:
    p = [0]
    out = _parse_specs(h, p, False)
    if p[0] != len(h):
        raise ValueError("unbalanced header")
    return out


def _parse_specs(h: str, p: List[int], inner: bool) -> List[_Spec]:
    out: List[_Spec] = []
    while p[0] < len(h):
        s = _Spec()
        start = p[0]
        e = _scan_header_value(h, p[0], "{[?^$=,")
        s.name = _unquote_header(h[p[0]:e])
        p[0] = e
        if p[0] < len(h) and (h[p[0]] == "{" or h.startswith("?{", p[0])):
            s.kind = 1
            s.wrapped = h[p[0]] == "?"
            p[0] += 2 if s.wrapped else 1
            s.sub = _parse_specs(h, p, True)
        elif h.startswith("[]", p[0]):
            s.kind = 2
            p[0] += 2
            if p[0] < len(h) and h[p[0]] == "?":
                s.wrapped = True
                p[0] += 1
            if p[0] >= len(h) or h[p[0]] != "{":
                raise ValueError("list spec without fields")
            p[0] += 1
            s.sub = _parse_specs(h, p, True)
        else:
            if p[0] < len(h) and h[p[0]] == "=":
                e = _scan_header_value(h, p[0] + 1, ",")
                s.const = _unquote_header(h[p[0] + 1:e])
                p[0] = e
            if p[0] < len(h) and h[p[0]] == "^":
                e = _scan_header_value(h, p[0] + 1, "$,")
                s.prefix = _unquote_header(h[p[0] + 1:e])
                p[0] = e
            if p[0] < len(h) and h[p[0]] == "$":
                e = _scan_header_value(h, p[0] + 1, ",")
                s.suffix = _unquote_header(h[p[0] + 1:e])
                p[0] = e
        s.raw = h[start:p[0]]
        out.append(s)
        if p[0] >= len(h):
            break
        c = h[p[0]]
        if c == ",":
            p[0] += 1
            continue
        if c == "}" and inner:
            p[0] += 1
            return out
        raise ValueError("unexpected '%s' in header" % c)
    if inner:
        raise ValueError("missing '}' in header")
    return out


def layout(instruction: str, data: str, question: str) -> str:
    """Canonical prompt layout: [instruction\\n\\n]Data:\\n<payload>\\n\\nQuestion: <question>."""
    head = instruction + "\n\n" if instruction else ""
    return head + "Data:\n" + data + "\n\nQuestion: " + question


def table_rows(data: str) -> int:
    """Data rows of a JDogo table payload (lines after the '@' header), or -1 when it is not a row table."""
    if not data or len(data) < 2 or data[0] != "@" or data.startswith("@="):
        return -1
    nl = data.find("\n")
    if nl < 0:
        return -1
    return sum(1 for line in data[nl + 1:].split("\n") if line)


def layout_counted(instruction: str, data: str, question: str, number_rows: bool = True) -> str:
    """Layout AUTO uses for JDogo tables: the data label carries the row count ("Data (60 rows):").
    On Gemini 2.5 Flash this raised exact counting answers from 20/66 to 29/66 (p = 0.004).

    number_rows (on by default) numbers each row of a table of NUMBER_ROWS_FROM rows or more. Benchmark run 2
    (December 2026): small models gain on counting questions (Qwen3.8 Flash +5.6 pts, p 0.01; DeepSeek V4.1 Flash
    +4.9 pts, p 0.004), while Luna, Haiku and Gemini 3.8 Flash are unchanged and Sonnet 5.5 is 2.8 pts lower
    (not significant). It costs 5-10% more input tokens; turn it off for large models to save them. Without it,
    Qwen3.8 Flash fell 11 points behind JSON on new data (answers cut off while counting). For exact counts, ask()
    is the better tool."""
    rows = table_rows(data)
    if rows < 0:
        return layout(instruction, data, question)
    # Tried and removed (benchmark run 2): ending the instruction with "Answer the question directly." did not stop
    # Claude Haiku 5.5 from narrating lookups, and cost counting accuracy (289 vs 293 of 296 on four models).
    head = instruction + "\n\n" if instruction else ""
    if number_rows and rows >= NUMBER_ROWS_FROM:
        lines = data.split("\n")
        data = lines[0] + "".join("\n" + str(i) + ". " + line for i, line in enumerate(lines[1:], start=1))
        head = (instruction + " " if instruction else "") + ROW_NUMBER_NOTE + "\n\n"
    return head + "Data (" + str(rows) + (" row" if rows == 1 else " rows") + "):\n" + data + "\n\nQuestion: " + question


NUMBER_ROWS_FROM = 20
ROW_NUMBER_NOTE = "Rows are numbered 1., 2., ... to help counting; the numbers are not part of the data, and answers should not quote rows."


def is_plain_table(payload: str) -> bool:
    """True when payload is a simple CSV table without JDogo features:
    header of plain names, and rows with exactly that many cells, none empty, null ('~') or quoted.
    Such a table needs no format instruction."""
    if not payload or len(payload) < 2 or payload[0] != "@":
        return False
    payload = payload.rstrip("\r\n")
    nl = payload.find("\n")
    if nl < 0:
        return False
    header = payload[1:nl]
    if not header or header.startswith(",") or header.endswith(",") or ",," in header:
        return False
    cols = 1
    for c in header:
        if c == ",":
            cols += 1
            continue
        if not (c.isalnum() or c in ("_", "-", ".")):
            return False
    line_start = nl + 1
    while line_start <= len(payload):
        end = payload.find("\n", line_start)
        if end < 0:
            end = len(payload)
        line = payload[line_start:end]
        if not line or '"' in line or "\\" in line:
            return False
        cells = 1
        cell_start = 0
        for i in range(len(line) + 1):
            if i == len(line) or line[i] == ",":
                cell = line[cell_start:i]
                if not cell or cell == "~":
                    return False
                if i < len(line):
                    cells += 1
                cell_start = i + 1
        if cells != cols:
            return False
        if end == len(payload):
            break
        line_start = end + 1
    return True


def format_prompt(data: Any, question: str, plain_csv: bool = False, number_rows: bool = True) -> str:
    """Full prompt for one question over data, in the layout JDogo AUTO sends. number_rows: see layout_counted."""
    payload = encode_legible_keys(data, question)
    if plain_csv and is_plain_table(payload):
        return "Data:\n" + payload[1:] + "\n\nQuestion: " + question
    return layout_counted(instruction_for(payload), payload, question, number_rows)

