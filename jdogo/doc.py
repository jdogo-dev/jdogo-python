"""
JDogo 2.0 Document Codec for Python.

Lossless, order-preserving encoding of generic JSON-like trees
(objects, arrays, strings, numbers, booleans, None).
Matches com.jdogo.core.doc.DocCodec in Java byte-for-byte.
"""

from typing import Any, List, Dict, Optional, Tuple, Union
import json
import math
import re

ABSENT = object()

ANY = 0
OBJ = 1
ARR = 2
CONST = 3
DICT = 4
PREFIX = 5
DELTA = 6

class Field:
    def __init__(self, name: str):
        self.name = name
        self.kind = ANY
        self.sub: Optional[List['Field']] = None
        self.wrapped = False
        self.const_val: Any = None
        self.dict: Optional[List[str]] = None
        self.dict_index: Optional[Dict[str, int]] = None
        self.prefix: Optional[str] = None
        self.suffix: Optional[str] = None
        self.delta = False
        self.prev: Optional[int] = None
        self.prev_val: Any = None

class Opts:
    def __init__(self, nest: bool, opt: bool):
        self.nest = nest
        self.opt = opt
        self.saw_nested = False

def is_plain_object(v: Any) -> bool:
    return isinstance(v, dict)

def is_integer(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)

NUMERIC_RE = re.compile(r'^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?$')

def looks_numeric(s: str) -> bool:
    return bool(NUMERIC_RE.match(s))

def unsafe_char(ch: str, in_wrap: bool) -> bool:
    code = ord(ch)
    return (code < 0x20 or ch in (',', '[', ']', '{', '}', '"', '\\', ';')
            or (in_wrap and ch in ('(', ')')))

def needs_quote_raw(s: str, in_wrap: bool, prefix: bool) -> bool:
    if not s:
        return True
    for ch in s:
        if unsafe_char(ch, in_wrap) or (prefix and ch == '+'):
            return True
    return False

def needs_quote_value(s: str, in_wrap: bool, top: bool) -> bool:
    if not s:
        return True
    if top and s[0] == '@':
        return True
    for ch in s:
        if unsafe_char(ch, in_wrap):
            return True
    if s in ('~', 'true', 'false', 'null', '^'):
        return True
    return looks_numeric(s)

def quote(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)

def write_raw_string(s: str, in_wrap: bool) -> str:
    return quote(s) if needs_quote_raw(s, in_wrap, False) else s

def write_string(s: str, in_wrap: bool, top: bool) -> str:
    return quote(s) if needs_quote_value(s, in_wrap, top) else s

def write_key(k: str) -> str:
    if not k:
        return quote(k)
    for ch in k:
        if unsafe_char(ch, False) or ch == ':':
            return quote(k)
    return k

def num_token(n: Union[int, float]) -> str:
    if isinstance(n, int) and not isinstance(n, bool):
        return str(n)
    if math.isnan(n) or math.isinf(n):
        return "null"
    if n == int(n) and abs(n) < 1e15:
        return str(int(n))
    s = str(n)
    if s.startswith("0."):
        return s[1:]
    if s.startswith("-0."):
        return "-" + s[2:]
    return s

def write_inline(v: Any, in_wrap: bool, top: bool) -> str:
    if v is None:
        return "~"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return num_token(v)
    if isinstance(v, str):
        return write_string(v, in_wrap, top)
    if isinstance(v, list):
        items = [write_inline(x, in_wrap, False) for x in v]
        return "[" + ";".join(items) + "]"
    if isinstance(v, dict):
        entries = [f"{write_key(k)}:{write_inline(val, in_wrap, False)}" for k, val in v.items()]
        return "{" + ",".join(entries) + "}"
    return write_string(str(v), in_wrap, top)

# ------------------------------------------------------------------ schema builder

def cell_count(fields: List[Field]) -> int:
    cnt = 0
    for f in fields:
        if f.kind == CONST:
            continue
        if f.kind == OBJ and not f.wrapped and f.sub:
            cnt += cell_count(f.sub)
        else:
            cnt += 1
    return cnt

def collect_keys(maps: List[Dict[str, Any]]) -> List[str]:
    seen = set()
    order = []
    for m in maps:
        for k in m.keys():
            if k not in seen:
                seen.add(k)
                order.append(k)
    return order

def build_fields(maps: List[Dict[str, Any]], o: Opts) -> Optional[List[Field]]:
    keys = collect_keys(maps)
    if not keys:
        return None
    fields: List[Field] = []

    for k in keys:
        f = Field(k)
        values = [m[k] if k in m else ABSENT for m in maps]
        non_absent = [v for v in values if v is not ABSENT]
        non_null = [v for v in non_absent if v is not None]

        handled = False
        if o.nest and non_null:
            # 1. Nested objects
            if all(is_plain_object(v) for v in non_null):
                sub_maps = [v for v in non_null]
                sub = build_fields(sub_maps, o)
                if sub and cell_count(sub) > 0:
                    f.kind = OBJ
                    f.sub = sub
                    f.wrapped = any(v is ABSENT or v is None for v in values)
                    o.saw_nested = True
                    handled = True

            # 2. Arrays of objects
            if not handled and all(isinstance(v, list) for v in non_null):
                all_items = []
                ok = True
                any_items = False
                has_null_item = False
                for lst in non_null:
                    for item in lst:
                        if item is None:
                            has_null_item = True
                        elif is_plain_object(item):
                            all_items.append(item)
                            any_items = True
                        else:
                            ok = False
                            break
                    if not ok:
                        break
                if ok and any_items:
                    sub = build_fields(all_items, o)
                    if sub and cell_count(sub) > 0:
                        f.kind = ARR
                        f.sub = sub
                        f.wrapped = has_null_item
                        o.saw_nested = True
                        handled = True

        if not handled and o.opt and len(non_absent) == len(maps) and len(maps) >= 2:
            # CONST
            if len(non_null) == len(maps):
                first = non_null[0]
                if isinstance(first, (str, int, float, bool)) and all(v == first for v in non_null):
                    f.kind = CONST
                    f.const_val = first
                    fields.append(f)
                    continue

            # DELTA
            if len(non_null) == len(maps) and all(is_integer(v) for v in non_null):
                nums = [int(n) for n in non_null]
                mono = all(nums[i] >= nums[i - 1] for i in range(1, len(nums)))
                if mono and nums[-1] > nums[0]:
                    f.kind = DELTA
                    f.delta = True
                    fields.append(f)
                    continue

            # DICT / PREFIX for strings
            if len(non_null) == len(maps) and all(isinstance(v, str) for v in non_null):
                strs = non_null
                unique = list(dict.fromkeys(strs))
                if 2 <= len(unique) <= 16 and len(unique) * 2 < len(strs):
                    total_len = sum(len(u) for u in unique)
                    if total_len < sum(len(s) for s in strs) // 2:
                        f.kind = DICT
                        f.dict = unique
                        f.dict_index = {s: idx for idx, s in enumerate(unique)}
                        fields.append(f)
                        continue

                # PREFIX + DELTA
                if len(strs) >= 2 and len(strs[0]) >= 3:
                    pfx = strs[0]
                    for s in strs[1:]:
                        while pfx and not s.startswith(pfx):
                            pfx = pfx[:-1]
                    if len(pfx) >= 3:
                        suffixes = [s[len(pfx):] for s in strs]
                        if all(s.isdigit() for s in suffixes):
                            f.kind = PREFIX
                            f.prefix = pfx
                            f.delta = True
                            fields.append(f)
                            continue
                        elif len(pfx) >= 5:
                            f.kind = PREFIX
                            f.prefix = pfx
                            fields.append(f)
                            continue

        fields.append(f)

    return fields

# ------------------------------------------------------------------ table writer

def write_header_specs(fields: List[Field]) -> str:
    parts = []
    for f in fields:
        s = write_key(f.name)
        if f.kind == CONST:
            s += "=" + write_inline(f.const_val, False, False)
        elif f.kind == OBJ:
            s += ("?{" if f.wrapped else "{") + write_header_specs(f.sub or []) + "}"
        elif f.kind == ARR:
            s += ("[]?{" if f.wrapped else "[]{") + write_header_specs(f.sub or []) + "}"
        elif f.kind == DICT:
            s += "@" + ";".join(write_raw_string(d, False) for d in (f.dict or []))
        elif f.kind == PREFIX:
            pfx = f.prefix or ""
            s += "^" + (quote(pfx) if needs_quote_raw(pfx, False, True) else pfx)
            if f.delta:
                s += "+"
        elif f.kind == DELTA:
            s += "+"
        parts.append(s)
    return ",".join(parts)

def write_fields(fields: List[Field], m: Dict[str, Any], started: List[bool], in_wrap: bool) -> str:
    out = []
    for f in fields:
        if f.kind == CONST:
            continue
        present = f.name in m
        v = m[f.name] if present else ABSENT

        if f.kind == OBJ:
            if not f.wrapped:
                out.append(write_fields(f.sub or [], v if isinstance(v, dict) else {}, started, in_wrap))
            else:
                if started[0]:
                    out.append(",")
                started[0] = True
                if v is ABSENT:
                    pass
                elif v is None:
                    out.append("~")
                else:
                    out.append("(" + write_fields(f.sub or [], v, [False], True) + ")")
        elif f.kind == ARR:
            if started[0]:
                out.append(",")
            started[0] = True
            if v is ABSENT:
                pass
            elif v is None:
                out.append("~")
            else:
                out.append("[")
                lst = v if isinstance(v, list) else []
                for i, item in enumerate(lst):
                    if i > 0:
                        out.append(";")
                    if f.wrapped:
                        if item is None:
                            out.append("~")
                        else:
                            out.append("(" + write_fields(f.sub or [], item, [False], True) + ")")
                    else:
                        out.append(write_fields(f.sub or [], item if isinstance(item, dict) else {}, [False], in_wrap))
                out.append("]")
        else:
            if started[0]:
                out.append(",")
            started[0] = True
            if v is not ABSENT:
                if not in_wrap and f.kind == ANY and f.prev_val is not None and v == f.prev_val and is_repeat_shorter(v):
                    out.append('^')
                else:
                    out.append(write_leaf(f, v, in_wrap))
                    f.prev_val = v
    return "".join(out)

def is_repeat_shorter(v: Any) -> bool:
    if isinstance(v, str):
        return len(v) > 1 or needs_quote_value(v, False, False)
    if isinstance(v, bool):
        return True
    if isinstance(v, int):
        return v <= -10 or v >= 10
    if isinstance(v, float):
        return True
    return False

def write_leaf(f: Field, v: Any, in_wrap: bool) -> str:
    if f.kind == DICT:
        return str(f.dict_index.get(v, 0) if f.dict_index else 0)
    if f.kind == PREFIX:
        s = str(v)
        suf = s[len(f.prefix or ""):]
        if f.delta:
            cur = int(suf)
            diff = cur if f.prev is None else cur - f.prev
            f.prev = cur
            return str(diff)
        return write_raw_string(suf, in_wrap)
    if f.kind == DELTA:
        cur = int(v)
        diff = cur if f.prev is None else cur - f.prev
        f.prev = cur
        return str(diff)
    return write_inline(v, in_wrap, False)

def encode_table(prefix: str, fields: List[Field], maps: List[Dict[str, Any]], keys: Optional[List[str]]) -> str:
    for f in fields:
        f.prev = None
        f.prev_val = None
    lines = [prefix + write_header_specs(fields)]
    for i, m in enumerate(maps):
        started = [False]
        row_str = ""
        if keys is not None:
            row_str += write_raw_string(keys[i], False)
            started[0] = True
        row_str += write_fields(fields, m, started, False)
        lines.append(row_str)
    return "\n".join(lines)

def encode_matrix(coll: List[List[Any]]) -> str:
    lines = ["@[]"]
    for row in coll:
        lines.append(",".join(write_inline(cell, False, False) for cell in row))
    return "\n".join(lines)

def encode_with(v: Any, o: Opts) -> Optional[str]:
    if isinstance(v, list):
        if not v:
            return None
        if all(is_plain_object(x) for x in v):
            fields = build_fields(v, o)
            if not fields or cell_count(fields) == 0:
                return None
            return encode_table("@", fields, v, None)
        if len(v) >= 2 and all(isinstance(x, list) for x in v):
            return encode_matrix(v)
        return None
    if is_plain_object(v):
        entries = list(v.items())
        if not entries:
            return None
        if len(entries) >= 2 and all(is_plain_object(val) for _, val in entries):
            maps = [val for _, val in entries]
            fields = build_fields(maps, o)
            if fields and cell_count(fields) > 0:
                return encode_table("@{}", fields, maps, [k for k, _ in entries])
        one = [v]
        fields = build_fields(one, o)
        if not fields or cell_count(fields) == 0:
            return None
        return encode_table("@=", fields, one, None)
    return None

def encode(v: Any) -> str:
    o = Opts(True, True)
    best = encode_with(v, o)
    if best is not None and o.saw_nested:
        flat = encode_with(v, Opts(False, True))
        if flat is not None and len(flat) < len(best):
            best = flat
    if best is None or len(best) < 256:
        inline = write_inline(v, False, True)
        if best is None or len(inline) <= len(best):
            best = inline
    return best

# ------------------------------------------------------------------ decoder

class Cursor:
    def __init__(self, s: str, max_depth: int, max_collection: int):
        self.s = s
        self.max_depth = max_depth
        self.max_collection = max_collection
        self.p = 0
        self.depth = 0

    def eof(self) -> bool:
        return self.p >= len(self.s)

    def peek(self) -> str:
        return self.s[self.p]

    def expect(self, c: str) -> None:
        if self.eof() or self.s[self.p] != c:
            raise self.err(f"expected '{c}'")
        self.p += 1

    def err(self, msg: str) -> ValueError:
        return ValueError(f"Invalid JDogo document at offset {self.p}: {msg}")

    def enter(self) -> None:
        self.depth += 1
        if self.depth > self.max_depth:
            raise ValueError(f"Maximum deserialization depth exceeded: {self.depth} > {self.max_depth}")

    def leave(self) -> None:
        self.depth -= 1

def parse_quoted(c: Cursor) -> str:
    c.expect('"')
    start = c.p - 1
    while not c.eof():
        ch = c.peek()
        c.p += 1
        if ch == '"':
            return json.loads(c.s[start:c.p])
        if ch == '\\':
            if not c.eof():
                c.p += 1
    raise c.err("unterminated quoted string")

def parse_token(c: Cursor, in_wrap: bool) -> str:
    start = c.p
    stop_chars = {',', '\n', '\r', '[', ']', '{', '}', ':', ';'}
    if in_wrap:
        stop_chars.add('(')
        stop_chars.add(')')
    while not c.eof():
        if c.peek() in stop_chars:
            break
        c.p += 1
    return c.s[start:c.p]

def parse_value_token(c: Cursor, in_wrap: bool) -> str:
    """A bare value runs to the next ',', ']', '}', ';' or line end (and ')' inside a wrap), as in Java:
    ':' and brackets inside it are text (timestamps, URLs, "key: value")."""
    start = c.p
    stop_chars = {',', '\n', '\r', ']', '}', ';'}
    if in_wrap:
        stop_chars.add(')')
    while not c.eof():
        if c.peek() in stop_chars:
            break
        c.p += 1
    return c.s[start:c.p]

def parse_value(c: Cursor, in_wrap: bool) -> Any:
    if c.eof():
        return ABSENT
    ch = c.peek()
    stop_chars = {',', '\n', '\r', ']', '}', ';'}
    if in_wrap:
        stop_chars.add(')')
    if ch in stop_chars:
        return ABSENT
    if ch == '"':
        return parse_quoted(c)
    if ch == '[':
        c.enter()
        c.p += 1
        lst = []
        while not c.eof() and c.peek() != ']':
            if len(lst) >= c.max_collection:
                raise ValueError("Maximum collection size exceeded")
            v = parse_value(c, in_wrap)
            lst.append(None if v is ABSENT else v)
            if not c.eof() and c.peek() in (';', ','):
                c.p += 1
                continue
            break
        c.expect(']')
        c.leave()
        return lst
    if ch == '{':
        c.enter()
        c.p += 1
        obj = {}
        while not c.eof() and c.peek() != '}':
            if c.peek() == '"':
                key = parse_quoted(c)
            else:
                key = parse_token(c, False)
            c.expect(':')
            v = parse_value(c, in_wrap)
            obj[key] = None if v is ABSENT else v
            if not c.eof() and c.peek() == ',':
                c.p += 1
                continue
            break
        c.expect('}')
        c.leave()
        return obj

    tok = parse_value_token(c, in_wrap)
    if tok in ('~', 'null'):
        return None
    if tok == 'true':
        return True
    if tok == 'false':
        return False
    if looks_numeric(tok):
        try:
            return int(tok)
        except ValueError:
            return float(tok)
    return tok

def parse_specs(c: Cursor) -> List[Field]:
    c.enter()
    fields: List[Field] = []
    while True:
        fields.append(parse_spec(c))
        if not c.eof() and c.peek() == ',':
            c.p += 1
            continue
        break
    c.leave()
    return fields

def parse_spec(c: Cursor) -> Field:
    if not c.eof() and c.peek() == '"':
        name = parse_quoted(c)
    else:
        start = c.p
        stop = set("{[?=@+^$,}\n\r")
        while not c.eof() and c.peek() not in stop:
            c.p += 1
        name = c.s[start:c.p]

    f = Field(name)
    if c.eof():
        return f

    ch = c.peek()
    if ch == '{':
        c.p += 1
        f.kind = OBJ
        f.sub = parse_specs(c)
        c.expect('}')
    elif ch == '?':
        c.p += 1
        c.expect('{')
        f.kind = OBJ
        f.wrapped = True
        f.sub = parse_specs(c)
        c.expect('}')
    elif ch == '[':
        c.p += 1
        c.expect(']')
        if not c.eof() and c.peek() == '?':
            c.p += 1
            f.wrapped = True
        c.expect('{')
        f.kind = ARR
        f.sub = parse_specs(c)
        c.expect('}')
    elif ch == '=':
        c.p += 1
        v = parse_value(c, False)
        if v is ABSENT:
            raise c.err("empty constant")
        f.kind = CONST
        f.const_val = v
    elif ch == '@':
        c.p += 1
        f.kind = DICT
        f.dict = []
        while True:
            f.dict.append(parse_quoted(c) if c.peek() == '"' else parse_token(c, False))
            if not c.eof() and c.peek() == ';':
                c.p += 1
                continue
            break
    elif ch in ('^', '$', '+'):
        # Affix modifiers in any order, as the Java codec writes them: ^prefix, $suffix, + (delta).
        while not c.eof() and c.peek() in ('^', '$', '+'):
            mod = c.peek()
            c.p += 1
            if mod == '+':
                if f.kind == PREFIX:
                    f.delta = True
                else:
                    f.kind = DELTA
                    f.delta = True
                continue
            f.kind = PREFIX
            if not c.eof() and c.peek() == '"':
                val = parse_quoted(c)
            else:
                start = c.p
                stop = set("+,}\n\r;" + ('$' if mod == '^' else '^'))
                while not c.eof() and c.peek() not in stop:
                    c.p += 1
                val = c.s[start:c.p]
            if mod == '^':
                f.prefix = val
            else:
                f.suffix = val
    return f

def parse_fields(c: Cursor, fields: List[Field], target: Dict[str, Any], started: List[bool], in_wrap: bool) -> None:
    for f in fields:
        if f.kind == CONST:
            target[f.name] = f.const_val
            continue
        if f.kind == OBJ and not f.wrapped:
            # An unwrapped object writes no separator of its own: its fields are cells of this row.
            sub = {}
            parse_fields(c, f.sub or [], sub, started, in_wrap)
            target[f.name] = sub
            continue
        if started[0]:
            if not c.eof() and c.peek() == ',':
                c.p += 1
        started[0] = True

        if f.kind == OBJ:
            if c.eof() or c.peek() in (',', '\n', '\r'):
                pass
            elif c.peek() == '~':
                c.p += 1
                target[f.name] = None
            elif c.peek() == '(':
                c.p += 1
                sub = {}
                parse_fields(c, f.sub or [], sub, [False], True)
                c.expect(')')
                target[f.name] = sub
        elif f.kind == ARR:
            if c.eof() or c.peek() in (',', '\n', '\r'):
                pass
            elif c.peek() == '~':
                c.p += 1
                target[f.name] = None
            elif c.peek() == '[':
                c.p += 1
                lst = []
                while not c.eof() and c.peek() != ']':
                    if len(lst) >= c.max_collection:
                        raise ValueError("Maximum collection size exceeded")
                    if f.wrapped:
                        if c.peek() == '~':
                            c.p += 1
                            lst.append(None)
                        elif c.peek() == '(':
                            c.p += 1
                            sub = {}
                            parse_fields(c, f.sub or [], sub, [False], True)
                            c.expect(')')
                            lst.append(sub)
                    else:
                        sub = {}
                        parse_fields(c, f.sub or [], sub, [False], in_wrap)
                        lst.append(sub)
                    if not c.eof() and c.peek() == ';':
                        c.p += 1
                        continue
                    break
                c.expect(']')
                target[f.name] = lst
        else:
            # An empty cell (field absent) ends at ',' or the line, or at ';' / ']' inside a list item
            # and ')' inside a wrap.
            if c.eof() or c.peek() in (',', '\n', '\r', ';', ']') or (in_wrap and c.peek() == ')'):
                pass
            else:
                v = parse_leaf(c, f, in_wrap)
                if v is not ABSENT:
                    target[f.name] = v

def parse_leaf(c: Cursor, f: Field, in_wrap: bool) -> Any:
    if f.kind == DICT:
        idx_tok = parse_token(c, in_wrap)
        try:
            idx = int(idx_tok)
            return f.dict[idx] if f.dict and idx < len(f.dict) else idx_tok
        except ValueError:
            return idx_tok
    if f.kind == PREFIX:
        if not c.eof() and c.peek() == '~':
            c.p += 1
            return None
        if f.delta:
            diff_tok = parse_token(c, in_wrap)
            diff = int(diff_tok)
            cur = diff if f.prev is None else f.prev + diff
            f.prev = cur
            return (f.prefix or "") + str(cur) + (f.suffix or "")
        mid = parse_quoted(c) if c.peek() == '"' else parse_value_token(c, in_wrap)
        return (f.prefix or "") + mid + (f.suffix or "")
    if f.kind == DELTA:
        diff_tok = parse_token(c, in_wrap)
        diff = int(diff_tok)
        cur = diff if f.prev is None else f.prev + diff
        f.prev = cur
        return cur
    if not in_wrap and c.peek() == '^':
        p = c.p
        next_char = c.s[p + 1] if p + 1 < len(c.s) else ''
        if p + 1 >= len(c.s) or next_char in (',', ']', '}', ';', '\n', '\r') or (in_wrap and next_char == ')'):
            c.p += 1
            return f.prev_val
    v = parse_value(c, in_wrap)
    if v is not ABSENT:
        f.prev_val = v
    return v

HYBRID_NUMBER_RE = re.compile(r'-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?$')


def read_hybrid_scalar(c: Cursor, dense_cell: bool) -> Any:
    if c.eof():
        raise c.err("missing value")
    ch = c.peek()
    if ch == '"':
        return parse_quoted(c)
    if not dense_cell and ch in ('{', '['):
        return parse_value(c, False)
    start = c.p
    while not c.eof():
        x = c.peek()
        if x == ' ' or x == '\n' or (dense_cell and x == ','):
            break
        c.p += 1
    tok = c.s[start:c.p]
    if not tok:
        raise c.err("empty value")
    if tok == '~':
        return None
    if tok == 'true':
        return True
    if tok == 'false':
        return False
    if HYBRID_NUMBER_RE.match(tok):
        if '.' in tok or 'e' in tok or 'E' in tok:
            return float(tok)
        return int(tok)
    return tok


def decode_hybrid(c: Cursor) -> List[Dict[str, Any]]:
    """Hybrid rows: '@:a,b' then per line the a,b cells as CSV, then ' name=value' for each other field."""
    c.p = 2
    dense: List[str] = []
    while not c.eof() and c.peek() != '\n':
        st = c.p
        while not c.eof() and c.peek() not in (',', '\n'):
            c.p += 1
        dense.append(c.s[st:c.p])
        if not c.eof() and c.peek() == ',':
            c.p += 1
    rows: List[Dict[str, Any]] = []
    while not c.eof():
        c.expect('\n')
        if len(rows) >= c.max_collection:
            raise ValueError("Maximum collection size exceeded")
        row: Dict[str, Any] = {}
        for i, name in enumerate(dense):
            if i > 0:
                c.expect(',')
            row[name] = read_hybrid_scalar(c, True)
        first = not dense
        while not c.eof() and c.peek() != '\n':
            if not first:
                c.expect(' ')
            first = False
            st = c.p
            while not c.eof() and c.peek() not in ('=', ' ', '\n'):
                c.p += 1
            key = c.s[st:c.p]
            if not key:
                raise c.err("empty field name")
            c.expect('=')
            row[key] = read_hybrid_scalar(c, False)
        rows.append(row)
    return rows


def decode(text: str, max_depth: int = 64, max_collection: int = 100_000) -> Any:
    s = text.rstrip('\r\n')
    if not s:
        return None

    c = Cursor(s, max_depth, max_collection)
    if s[0] != '@':
        v = parse_value(c, False)
        if v is ABSENT:
            raise c.err("empty value")
        if not c.eof():
            raise c.err("unexpected trailing data")
        return v

    c.p = 1
    if s.startswith(":", 1):
        return decode_hybrid(c)
    if s.startswith("[]", 1):
        c.p = 3
        rows = []
        while not c.eof():
            c.expect('\n')
            if len(rows) >= c.max_collection:
                raise ValueError("Maximum collection size exceeded")
            row = []
            while True:
                v = parse_value(c, False)
                if v is ABSENT:
                    raise c.err("empty matrix cell")
                row.append(v)
                if not c.eof() and c.peek() == ',':
                    c.p += 1
                    continue
                break
            rows.append(row)
        return rows

    mode = 0  # 0 list, 1 single object, 2 keyed map
    if s.startswith("=", 1):
        mode = 1
        c.p = 2
    elif s.startswith("{}", 1):
        mode = 2
        c.p = 3

    fields = parse_specs(c)
    for f in fields:
        f.prev = None
        f.prev_val = None

    if mode == 0:
        rows = []
        while not c.eof():
            c.expect('\n')
            if len(rows) >= c.max_collection:
                raise ValueError("Maximum collection size exceeded")
            row = {}
            parse_fields(c, fields, row, [False], False)
            rows.append(row)
        return rows

    if mode == 1:
        if not c.eof():
            c.expect('\n')
            obj = {}
            parse_fields(c, fields, obj, [False], False)
            return obj
        return {}

    # mode 2: keyed
    result_map = {}
    while not c.eof():
        c.expect('\n')
        if len(result_map) >= c.max_collection:
            raise ValueError("Maximum collection size exceeded")
        key = parse_quoted(c) if c.peek() == '"' else parse_token(c, False)
        row = {}
        parse_fields(c, fields, row, [True], False)
        result_map[key] = row
    return result_map


def iter_decode(text: str, max_depth: int = 64) -> Any:
    """Stream rows from a JDogo document one by one without buffering the entire collection."""
    s = text.rstrip('\r\n')
    if not s:
        return
    c = Cursor(s, max_depth, 100_000_000)
    if s[0] != '@':
        v = parse_value(c, False)
        if v is ABSENT:
            raise c.err("empty value")
        if not c.eof():
            raise c.err("unexpected trailing data")
        if isinstance(v, list):
            yield from v
        else:
            yield v
        return

    c.p = 1
    if s.startswith(":", 1):
        dense = []
        c.p = 2
        while not c.eof() and c.peek() != '\n':
            if dense:
                c.expect(',')
            st = c.p
            while not c.eof() and c.peek() not in (',', '\n'):
                c.p += 1
            name = c.s[st:c.p]
            if not name:
                raise c.err("empty dense column name")
            dense.append(name)
        while not c.eof():
            c.expect('\n')
            row = {}
            for i, name in enumerate(dense):
                if i > 0:
                    c.expect(',')
                row[name] = read_hybrid_scalar(c, True)
            first = len(dense) == 0
            while not c.eof() and c.peek() != '\n':
                if not first:
                    c.expect(' ')
                first = False
                st = c.p
                while not c.eof() and c.peek() not in ('=', ' ', '\n'):
                    c.p += 1
                key = c.s[st:c.p]
                if not key:
                    raise c.err("empty field name")
                c.expect('=')
                row[key] = read_hybrid_scalar(c, False)
            yield row
        return

    if s.startswith("[]", 1):
        c.p = 3
        while not c.eof():
            c.expect('\n')
            row_list = []
            while True:
                v = parse_value(c, False)
                if v is ABSENT:
                    raise c.err("empty matrix cell")
                row_list.append(v)
                if not c.eof() and c.peek() == ',':
                    c.p += 1
                    continue
                break
            yield row_list
        return

    mode = 0
    if s.startswith("=", 1):
        mode = 1
        c.p = 2
    elif s.startswith("{}", 1):
        mode = 2
        c.p = 3

    fields = parse_specs(c)
    for f in fields:
        f.prev = None
        f.prev_val = None

    if mode == 0:
        while not c.eof():
            c.expect('\n')
            row_dict = {}
            parse_fields(c, fields, row_dict, [False], False)
            yield row_dict
        return

    if mode == 1:
        if not c.eof():
            c.expect('\n')
            obj = {}
            parse_fields(c, fields, obj, [False], False)
            yield obj
        return

    while not c.eof():
        c.expect('\n')
        key = parse_quoted(c) if c.peek() == '"' else parse_token(c, False)
        row_dict = {}
        parse_fields(c, fields, row_dict, [True], False)
        yield (key, row_dict)

