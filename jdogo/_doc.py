"""
JDogo 2.0 Document Codec for Python.

Lossless, order-preserving encoding of generic JSON-like trees
(objects, arrays, strings, numbers, booleans, None).
Matches com.jdogo.core.doc.DocCodec in Java byte-for-byte.
"""

from typing import Any, List, Dict, Optional, Tuple, Union
import json
from json.decoder import scanstring as _scanstring
import decimal
import math
import re
import unicodedata
from ._errors import DecodeError, LimitError

ABSENT = object()

ANY = 0
OBJ = 1
ARR = 2
CONST = 3
DICT = 4
PREFIX = 5
DELTA = 6
TIME = 7  # spec 2.2: '+t' / '+t3', UTC timestamps stored as differences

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
        self.time_unit = 0  # TIME: 0 = whole seconds ('+t'), 3 = milliseconds ('+t3')
        self.prev: Optional[int] = None
        self.prev_val: Any = None
        # Copy sizes (spec 2.3.2 rule 8.1): the text as written of the constant, each dictionary entry,
        # the prefix plus suffix, and the cell that a '^' repeats.
        self.const_size = 0
        self.dict_sizes: Optional[List[int]] = None
        self.affix_size = 0
        self.prev_size = 0

class Opts:
    def __init__(self, nest: bool, opt: bool, time_deltas: bool = False):
        self.nest = nest
        self.opt = opt
        self.time_deltas = time_deltas
        self.saw_nested = False

# ------------------------------------------------------------------ timestamps (spec 2.2, '+t' and '+t3')
# Integer calendar arithmetic (proleptic Gregorian, UTC), identical in every SDK, so a timestamp
# always comes back as the exact same string. No date library is involved.

_TS_RE = re.compile(r'([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{3}))?Z')
_DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _days_from_civil(y: int, m: int, d: int) -> int:
    y -= 1 if m <= 2 else 0
    era = y // 400
    yoe = y - era * 400
    doy = (153 * (m - 3 if m > 2 else m + 9) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def _civil_from_days(z: int) -> Tuple[int, int, int]:
    z += 719468
    era = z // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + 3 if mp < 10 else mp - 9
    return yoe + era * 400 + (1 if m <= 2 else 0), m, d


TIME_MIN_SECONDS = _days_from_civil(1, 1, 1) * 86400
TIME_MAX_SECONDS = _days_from_civil(9999, 12, 31) * 86400 + 86399


def parse_timestamp(s: str) -> Optional[Tuple[int, int]]:
    """(unit, value) for a canonical UTC timestamp: 'YYYY-MM-DDTHH:MM:SSZ' -> (0, seconds since 1970) or
    'YYYY-MM-DDTHH:MM:SS.sssZ' -> (3, milliseconds since 1970). None for anything else, including dates
    that do not exist, leap seconds and years before 0001."""
    m = _TS_RE.fullmatch(s)
    if m is None:
        return None
    y, mo, d, h, mi, sec = (int(m.group(i)) for i in range(1, 7))
    if y < 1 or not 1 <= mo <= 12 or h > 23 or mi > 59 or sec > 59:
        return None
    dim = 29 if mo == 2 and y % 4 == 0 and (y % 100 != 0 or y % 400 == 0) else _DAYS_IN_MONTH[mo - 1]
    if not 1 <= d <= dim:
        return None
    seconds = _days_from_civil(y, mo, d) * 86400 + h * 3600 + mi * 60 + sec
    if m.group(7) is None:
        return 0, seconds
    return 3, seconds * 1000 + int(m.group(7))


def format_timestamp(unit: int, value: int) -> Optional[str]:
    """The canonical string for a '+t' (unit 0) or '+t3' (unit 3) value, or None when it is outside 0001-9999."""
    seconds, millis = (value, 0) if unit == 0 else (value // 1000, value % 1000)
    if not TIME_MIN_SECONDS <= seconds <= TIME_MAX_SECONDS:
        return None
    days, rem = divmod(seconds, 86400)
    y, mo, d = _civil_from_days(days)
    out = f"{y:04d}-{mo:02d}-{d:02d}T{rem // 3600:02d}:{rem // 60 % 60:02d}:{rem % 60:02d}"
    return out + (f".{millis:03d}Z" if unit == 3 else "Z")


def time_column(vals: List[Any]) -> Optional[Tuple[int, List[int]]]:
    """(unit, values) when every value is a canonical timestamp of the same precision, else None."""
    unit, out = None, []
    for v in vals:
        if not isinstance(v, str):
            return None
        t = parse_timestamp(v)
        if t is None or (unit is not None and t[0] != unit):
            return None
        unit = t[0]
        out.append(t[1])
    return (unit, out) if unit is not None else None

def is_plain_object(v: Any) -> bool:
    return isinstance(v, dict)

def same_value(a: Any, b: Any) -> bool:
    """Equality as the Java codec sees it: same type and same value. Python's own == treats
    0 == False == 0.0 and 0.0 == -0.0, which made the encoder write '^' or a constant for a
    different value (0.0 came back as false)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float) and a == 0 and b == 0:
        return math.copysign(1.0, a) == math.copysign(1.0, b)
    return a == b

def deep_same(a: Any, b: Any) -> bool:
    """same_value for lists and objects too: same types, same keys in the same order, same items."""
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a.keys()) == list(b.keys()) and all(deep_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(deep_same(x, y) for x, y in zip(a, b))
    return same_value(a, b)

BOUNDARY_SEPARATORS = "_-:/.@#"

def snap_suffix(strs: List[str], pfx_len: int) -> str:
    """The Java codec's snapSuffix: the longest common suffix after the prefix, cut so that it starts at a
    separator ('@company.internal', '/END'), never inside a word or number."""
    if not strs or any(len(s) <= pfx_len for s in strs):
        return ""
    rest = [s[pfx_len:] for s in strs]
    k = min(len(r) for r in rest)
    common = 0
    while common < k and all(r[-1 - common] == rest[0][-1 - common] for r in rest):
        common += 1
    if common == 0:
        return ""
    sfx = rest[0][len(rest[0]) - common:]
    for i, ch in enumerate(sfx):
        if ch in BOUNDARY_SEPARATORS:
            return sfx[i:]
    return ""

def _copy_deep(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _copy_deep(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_copy_deep(x) for x in v]
    return v

def is_integer(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)

# Same rule as the Java codec's DocEscaper.looksNumeric: an optional '-', digits (leading zeros allowed),
# an optional '.digits' (so '.5' is a number, as the encoders write it), at least one digit, optional exponent.
NUMERIC_RE = re.compile(r'^-?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$')  # ASCII digits only, like Java

def looks_numeric(s: str) -> bool:
    return bool(NUMERIC_RE.match(s))

def unsafe_char(ch: str, in_wrap: bool) -> bool:
    code = ord(ch)
    return (code < 0x20 or ch in (',', '[', ']', '{', '}', '"', '\\', ';')
            or (in_wrap and ch in ('(', ')')))

def edge_space(s: str) -> bool:
    """Leading or trailing space or tab: readers ignore whitespace around unquoted text, as JSON does."""
    return s[0] in ' \t' or s[-1] in ' \t'

# unsafe_char as one character class: control characters and , [ ] { } " \ ; (and ( ) inside a wrap, and
# + $ ^ in a prefix or suffix). One regex search per string instead of a Python loop per character.
_UNSAFE = {
    (False, False): re.compile(r'[\x00-\x1f,\[\]{}"\\;]'),
    (True, False): re.compile(r'[\x00-\x1f,\[\]{}"\\;()]'),
    (False, True): re.compile(r'[\x00-\x1f,\[\]{}"\\;+$^]'),
    (True, True): re.compile(r'[\x00-\x1f,\[\]{}"\\;()+$^]'),
}


def needs_quote_raw(s: str, in_wrap: bool, prefix: bool) -> bool:
    if not s or edge_space(s):
        return True
    return _UNSAFE[(in_wrap, prefix)].search(s) is not None

def needs_quote_value(s: str, in_wrap: bool, top: bool) -> bool:
    if not s or edge_space(s):
        return True
    # At the top level, text a reader would take for something else (spec 2.3 rule 7.3): a document header,
    # a byte-order mark (every reader drops it) or the typed marker.
    if top and (s[0] in ('@', '\ufeff') or s.startswith('!JDOGO/')):
        return True
    if _UNSAFE[(in_wrap, False)].search(s) is not None:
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

# Characters that must be quoted in a key: the same set as Java's DocEscaper.UNSAFE_KEY. Header syntax uses
# '=', '@', '?', '+', '^' and '$' as markers, so a key such as '$schema' has to be quoted.
UNSAFE_KEY_CHARS = frozenset(',[]{}()"\\;=:@?+^$')

def write_key(k: str) -> str:
    if not k or edge_space(k):
        return quote(k)
    for ch in k:
        if ord(ch) < 0x20 or ch in UNSAFE_KEY_CHARS:
            return quote(k)
    return k

def int_text(n: int) -> str:
    """str(n), also past Python's 4,300-digit limit for int-to-text conversion (Java and TypeScript have none)."""
    try:
        return str(n)
    except ValueError:
        from decimal import Decimal
        return format(Decimal(n), "f")

def text_int(tok: str) -> int:
    """int(tok), also past Python's 4,300-digit limit."""
    try:
        return int(tok)
    except ValueError:
        if not tok.lstrip("-").isdigit():
            raise
        from decimal import Decimal
        return int(Decimal(tok))

def js_number(x: float) -> str:
    """The shortest digits of x, spelled as ECMAScript's Number.prototype.toString spells them (spec 2.3 rule 5.7):
    plain decimals from 1e-6 up to 1e21, otherwise d.ddde+N / d.ddde-N. Every SDK writes compact numbers this way."""
    r = repr(x)
    if 'e' not in r and 'n' not in r:
        # repr already gives the shortest digits; without an exponent it is ECMAScript's spelling too,
        # except that a whole number drops its '.0'.
        return r[:-2] if r.endswith('.0') else r
    sign, digits, exp = decimal.Decimal(repr(abs(x))).normalize().as_tuple()
    ds = "".join(map(str, digits))
    k = len(ds)
    n = k + exp   # x = 0.ds x 10^n
    out = "-" if x < 0 else ""
    if k <= n <= 21:
        return out + ds + "0" * (n - k)
    if 0 < n <= 21:
        return out + ds[:n] + "." + ds[n:]
    if -6 < n <= 0:
        return out + "0." + "0" * (-n) + ds
    e = n - 1
    return out + ds[0] + ("." + ds[1:] if k > 1 else "") + "e" + ("+" if e >= 0 else "-") + str(abs(e))


def num_token(n: Union[int, float]) -> str:
    if isinstance(n, int) and not isinstance(n, bool):
        return int_text(n)
    if math.isnan(n) or math.isinf(n):
        return "null"
    if n == int(n) and abs(n) < 1e15:
        return str(int(n))
    s = js_number(n)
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
        # ',' between items, as the Java reference codec writes them (decoders accept ',' and ';').
        return "[" + ",".join(items) + "]"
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

def collect_keys(maps: List[Dict[str, Any]]) -> Optional[List[str]]:
    """One column order that keeps every row's own key order (as the Java codec does): a topological sort of
    "a comes before b" taken from each row, ties broken by first appearance. None if rows disagree."""
    import heapq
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
                nxt = succ.setdefault(prev, set())
                if k not in nxt:
                    nxt.add(k)
                    indeg[k] += 1
            prev = k
    ready = [(first_seen[k], k) for k, d in indeg.items() if d == 0]
    heapq.heapify(ready)
    order: List[str] = []
    while ready:
        _, k = heapq.heappop(ready)
        order.append(k)
        for nx in succ.get(k, ()):
            indeg[nx] -= 1
            if indeg[nx] == 0:
                heapq.heappush(ready, (first_seen[nx], nx))
    return order if len(order) == len(first_seen) else None

def is_canonical_uint(s: str) -> bool:
    """ASCII digits written the way int() would write them back: no leading zero (except '0' itself)."""
    # At most 17 digits, like Java's canonicalInt: the decoder reads the number as a 64-bit integer.
    return bool(s) and len(s) <= 17 and s.isascii() and s.isdigit() and (s == "0" or s[0] != "0")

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
                        # Items with one cell or less are wrapped as (..), or an empty object would vanish.
                        f.wrapped = has_null_item or cell_count(sub) <= 1
                        o.saw_nested = True
                        handled = True

        if not handled and o.opt and len(non_absent) == len(maps) and len(maps) >= 2:
            if optimize_leaf(f, non_absent, o):
                fields.append(f)
                continue
        fields.append(f)

    if o.opt:
        collapse_guard(fields, keys, maps)
    return fields


COLLAPSE_THRESHOLD = 0.5
_COLLAPSE_SAMPLE_ROWS = 256


def collapse_guard(fields: List[Field], keys: List[str], maps: List[Dict[str, Any]]) -> None:
    """Java's applyCollapseGuard: a hoisted prefix or suffix must not leave a column printing the same cells as
    another column in half the rows or more (user_77 -> 77 next to id 77); models misread such columns.
    Tries prefix and suffix, then suffix only, then prefix only, else writes the values plainly."""
    from ._legible import _scalar_text, _strip_affix16  # same text rules as the prompt encoder
    n_rows = min(len(maps), _COLLAPSE_SAMPLE_ROWS)
    if n_rows < 2 or len(fields) < 2:
        return
    raw = [[_scalar_text(maps[r].get(k)) for r in range(n_rows)] for k in keys]
    limit = math.ceil(n_rows * COLLAPSE_THRESHOLD)

    def collides(k: int, pfx: Optional[str], sfx: Optional[str]) -> bool:
        for j, g in enumerate(fields):
            if j == k or not (g.kind == ANY or (g.kind == PREFIX and not g.delta)):
                continue
            hits = 0
            for r in range(n_rows):
                mine = _strip_affix16(raw[k][r], pfx, sfx)
                theirs = _strip_affix16(raw[j][r], g.prefix, g.suffix) if g.kind == PREFIX else raw[j][r]
                if mine is not None and mine == theirs:
                    hits += 1
                    if hits >= limit:
                        return True
        return False

    for k, f in enumerate(fields):
        if f.kind != PREFIX or f.delta:
            continue
        pfx, sfx = f.prefix, f.suffix
        candidates = [(pfx, sfx)]
        if pfx and sfx:
            candidates += [(None, sfx), (pfx, None)]
        for cp, cs in candidates:
            if not collides(k, cp, cs):
                f.prefix, f.suffix = cp, cs
                break
        else:
            f.kind, f.prefix, f.suffix = ANY, None, None

# ------------------------------------------------------------------ column choices (port of the Java codec's optimizeLeaf)

def _len16(s: str) -> int:
    return len(s.encode("utf-16-le")) // 2


_JAVA_SPACE_CONTROLS = frozenset((0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x1C, 0x1D, 0x1E, 0x1F))

def _java_space(u: int) -> bool:
    """Java's Character.isWhitespace(char) on one UTF-16 unit: Unicode space, line and paragraph separators except
    the no-break spaces (U+00A0, U+2007, U+202F), plus the ASCII controls above. Python's isspace() differs (U+0085,
    the no-break spaces)."""
    if u in _JAVA_SPACE_CONTROLS:
        return True
    if u in (0x00A0, 0x2007, 0x202F) or 0xD800 <= u <= 0xDFFF:
        return False
    return unicodedata.category(chr(u)) in ("Zs", "Zl", "Zp")

_DIGIT_RUNS = re.compile(r'[0-9]+')
_LETTER_RUNS = re.compile(r'[A-Za-z]+')
_ASCII_JAVA_SPACES = re.compile(r'[\t\n\x0b\x0c\r\x1c-\x1f ]')


def _tok_est_ascii(s: str) -> int:
    """_tok_est for ASCII text, with regexes instead of a loop per character. The same count: digit runs
    cost 1 per 3, letter runs 1 per 4 (at least 1), Java whitespace nothing, any other character 1."""
    tokens, covered = 0, 0
    for run in _DIGIT_RUNS.findall(s):
        tokens += (len(run) + 2) // 3
        covered += len(run)
    for run in _LETTER_RUNS.findall(s):
        tokens += max(1, (len(run) + 2) // 4)
        covered += len(run)
    spaces = len(_ASCII_JAVA_SPACES.findall(s))
    tokens += len(s) - covered - spaces
    return max(1, tokens) if s else 0


def _tok_est(s: str) -> int:
    """The Java codec's calibrated token estimate: digit runs cost 1 per 3, letter runs 1 per 4, other symbols 1.
    Counted over UTF-16 code units, as Java and TypeScript count them (an emoji is two units, so two symbols)."""
    if s.isascii():
        return _tok_est_ascii(s)
    units = s.encode("utf-16-le")
    u = [units[k] | (units[k + 1] << 8) for k in range(0, len(units), 2)]
    tokens, i, n = 0, 0, len(u)

    def is_digit(x: int) -> bool:
        return 0x30 <= x <= 0x39

    def is_letter(x: int) -> bool:
        return not (0xD800 <= x <= 0xDFFF) and chr(x).isalpha()

    while i < n:
        c = u[i]
        j = i
        if is_digit(c):
            while j < n and is_digit(u[j]):
                j += 1
            tokens += (j - i + 2) // 3
        elif is_letter(c):
            while j < n and is_letter(u[j]):
                j += 1
            tokens += max(1, (j - i + 2) // 4)
        elif _java_space(c):
            j += 1
        else:
            j += 1
            tokens += 1
        i = j
    return max(1, tokens) if n else 0   # as Java: a non-empty value costs at least one token (a lone space too)

def _tok_est_str(s: str) -> int:
    if not s:
        return 1
    return _tok_est(s) + (2 if needs_quote_raw(s, False, False) else 0)

def _raw_affix(p: str) -> str:
    return quote(p) if needs_quote_raw(p, False, True) else p

def _digits(x: int) -> int:
    return len(str(abs(x))) + (1 if x < 0 else 0)

def _bmp_letter(c: str) -> bool:
    # Java's Character.isLetter(char) sees one UTF-16 unit: half of a surrogate pair (𝐀, 😀) is never a letter.
    return ord(c) < 0x10000 and c.isalpha()

def _bmp_decimal(c: str) -> bool:
    # Java's Character.isDigit(char): decimal digits (Nd) only, so '٣' counts and '²' does not.
    return ord(c) < 0x10000 and c.isdecimal()

def snap_prefix(strs: List[str]) -> str:
    """The Java codec's snapPrefix: the common prefix, cut after its last separator, or after a letter that every
    value follows with a digit ('ORD-' in 'ORD-1', 'v' in 'v12')."""
    lcp = strs[0]
    for s in strs[1:]:
        k, m = 0, min(len(lcp), len(s))
        while k < m and lcp[k] == s[k]:
            k += 1
        if k == 0:
            return ""
        lcp = lcp[:k]
    best = 0
    for i, c in enumerate(lcp):
        if c in BOUNDARY_SEPARATORS:
            best = i + 1
        elif _bmp_letter(c) and all(len(s) > i + 1 and _bmp_decimal(s[i + 1]) for s in strs):
            best = i + 1
    return lcp[:best]

def _canonical_int(s: str) -> bool:
    return 0 < len(s) <= 17 and s.isascii() and s.isdigit() and (len(s) == 1 or s[0] != "0")

def optimize_leaf(f: 'Field', vals: List[Any], o: Optional[Opts] = None) -> bool:
    """Choose a column form exactly as the Java codec does. Returns True when one was chosen."""
    first = vals[0]
    if all(deep_same(v, first) for v in vals) and (first is None or isinstance(first, (str, int, float, bool, list, dict))):
        f.kind = CONST
        f.const_val = first
        return True
    if o is not None and o.time_deltas:
        tc = time_column(vals)
        if tc is not None:
            f.kind = TIME
            f.time_unit = tc[0]
            f.delta = True
            return True
    n = len(vals)
    if n >= 4 and all(is_integer(v) for v in vals):
        prev, deltas = 0, []
        for v in vals:
            deltas.append(v - prev)
            prev = v
        if all(-2 ** 63 <= d < 2 ** 63 for d in deltas) and all(-2 ** 63 <= v < 2 ** 63 for v in vals):
            plain = sum((_digits(v) + 2) // 3 for v in vals)
            dc = sum((_digits(d) + 2) // 3 for d in deltas)
            if dc <= plain * 0.85:
                f.kind = DELTA
                f.delta = True
                return True
        return False
    if not all(isinstance(v, str) for v in vals):
        return False
    distinct = list(dict.fromkeys(vals))
    pfx = snap_prefix(vals)
    sfx = snap_suffix(vals, len(pfx))
    can_dict = n >= 4 and len(distinct) <= 99 and len(distinct) * 2 <= n
    can_affix = n >= 3 and (_len16(pfx) >= 2 or _len16(sfx) >= 2)
    if not can_dict and not can_affix:
        return False
    plain = sum(_tok_est_str(v) for v in vals)
    best_cost, best = plain * 0.95, None
    if can_dict:
        dc = sum(_tok_est_str(k) + 1 for k in distinct) + n
        if dc < best_cost:
            best_cost, best = dc, "dict"
    prefix_delta = False
    if can_affix:
        inner = [v[len(pfx):len(v) - len(sfx)] for v in vals]
        pc = (_tok_est(_raw_affix(pfx)) + 1 if pfx else 0) + (_tok_est(_raw_affix(sfx)) + 1 if sfx else 0)
        pc += sum(_tok_est_str(x) for x in inner)
        pd = float("inf")
        if not sfx and pfx and all(_canonical_int(x) for x in inner):
            prev, ds = 0, []
            for x in inner:
                cur = int(x)
                ds.append(cur - prev)
                prev = cur
            pd = _tok_est(_raw_affix(pfx)) + 2 + sum((_digits(d) + 2) // 3 for d in ds)
        if pd < pc and pd < best_cost:
            best_cost, best, prefix_delta = pd, "affix", True
        elif pc < best_cost:
            best_cost, best, prefix_delta = pc, "affix", False
    if best == "dict":
        f.kind = DICT
        f.dict = distinct
        f.dict_index = {k: i for i, k in enumerate(distinct)}
        return True
    if best == "affix":
        f.kind = PREFIX
        f.prefix = pfx or None
        f.suffix = sfx or None
        f.delta = prefix_delta
        return True
    return False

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
            if f.prefix:
                s += "^" + (quote(f.prefix) if needs_quote_raw(f.prefix, False, True) else f.prefix)
            if f.suffix:
                s += "$" + (quote(f.suffix) if needs_quote_raw(f.suffix, False, True) else f.suffix)
            if f.delta:
                s += "+"
        elif f.kind == DELTA:
            s += "+"
        elif f.kind == TIME:
            s += "+t3" if f.time_unit == 3 else "+t"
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
                if not in_wrap and f.kind == ANY and f.prev_val is not None and same_value(v, f.prev_val) and is_repeat_shorter(v):
                    out.append('^')
                else:
                    out.append(write_leaf(f, v, in_wrap))
                    f.prev_val = v
    return "".join(out)

def is_repeat_shorter(v: Any) -> bool:
    """Whether the ditto mark '^' is worth writing for a repeated value. Never for booleans:
    tokenizers merge ",true" into one token while ",^," splits into two or three. Same rule in all SDKs."""
    if isinstance(v, str):
        return _len16(v) > 1 or needs_quote_value(v, False, False)   # UTF-16 units, as every SDK counts (spec 2.3 rule 2.5)
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return v <= -10 or v >= 10
    if isinstance(v, float):
        if v == int(v) and abs(v) < 1e15:
            return v <= -10 or v >= 10   # written as an integer (spec 2.3 rule 1.1), so the integer rule applies
        return True
    return False

def write_leaf(f: Field, v: Any, in_wrap: bool) -> str:
    if f.kind == DICT:
        return str(f.dict_index.get(v, 0) if f.dict_index else 0)
    if f.kind == PREFIX:
        s = str(v)
        suf = s[len(f.prefix or ""):len(s) - len(f.suffix or "")]
        if f.delta:
            cur = int(suf)
            diff = cur if f.prev is None else cur - f.prev
            f.prev = cur
            return str(diff)
        if suf[:1] in ("~", "^"):
            # Readers take a leading '~' as null and a lone '^' as "same as above" in affix columns too
            return quote(suf)
        return write_raw_string(suf, in_wrap)
    if f.kind == DELTA:
        cur = int(v)
        diff = cur if f.prev is None else cur - f.prev
        f.prev = cur
        return str(diff)
    if f.kind == TIME:
        t = parse_timestamp(v)
        assert t is not None and t[0] == f.time_unit  # checked when the column form was chosen
        cur = t[1]
        diff = cur if f.prev is None else cur - f.prev
        f.prev = cur
        return str(diff)
    return write_inline(v, in_wrap, False)

def encode_table(prefix: str, fields: List[Field], maps: List[Dict[str, Any]], keys: Optional[List[str]]) -> Optional[str]:
    for f in fields:
        f.prev = None
        f.prev_val = None
        f.prev_size = 0
    lines = [prefix + write_header_specs(fields)]
    for i, m in enumerate(maps):
        started = [False]
        row_str = ""
        if keys is not None:
            row_str += write_raw_string(keys[i], False)
            started[0] = True
        row_str += write_fields(fields, m, started, False)
        if not row_str:
            return None  # a blank row would be ambiguous (decoders drop empty lines), as in Java
        lines.append(row_str)
    return "\n".join(lines)

def encode_matrix(coll: List[List[Any]]) -> Optional[str]:
    # As in Java: every row non-empty and scalar only, or the matrix form would lose data.
    for row in coll:
        if not row or any(isinstance(x, (list, dict)) for x in row):
            return None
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

def encode(v: Any, time_deltas: bool = False) -> str:
    """The compact document. time_deltas=True (spec 2.2) writes columns of canonical UTC timestamps
    ('2026-11-01T08:05:51Z', or with exactly 3 fraction digits) as '+t' / '+t3' differences. Readers
    that only know spec 2.1 reject such documents, so turn it on once every reader is on 2.2."""
    o = Opts(True, True, time_deltas)
    best = encode_with(v, o)
    if best is not None and o.saw_nested:
        flat = encode_with(v, Opts(False, True, time_deltas))
        if flat is not None and _len16(flat) < _len16(best):
            best = flat
    if best is None or _len16(best) < 256:
        inline = write_inline(v, False, True)
        if best is None or _len16(inline) <= _len16(best):
            best = inline
    return best

# ------------------------------------------------------------------ decoder

DEFAULT_MAX_EXPANSION = 50_000_000  # spec 2.3.2 rule 8.2


class Cursor:
    def __init__(self, s: str, max_depth: int, max_collection: int, max_expansion: int = DEFAULT_MAX_EXPANSION):
        self.s = s
        self.max_depth = max_depth
        self.max_collection = max_collection
        self.max_expansion = max_expansion
        self.expansion = 0
        self.p = 0
        self.depth = 0

    def copy(self, size: int) -> None:
        """Counts a copied value (spec 2.3.2 rule 8.1) and fails past the expansion limit (rule 8.2)."""
        self.expansion += size
        if self.expansion > self.max_expansion:
            raise LimitError(f"Maximum expansion exceeded: more than {self.max_expansion} characters copied "
                             "by constants, dictionaries, prefixes, suffixes and '^' cells")

    def eof(self) -> bool:
        return self.p >= len(self.s)

    def peek(self) -> str:
        return self.s[self.p]

    def expect(self, c: str) -> None:
        if c == '\n' and self.s.startswith('\r\n', self.p):
            self.p += 1  # Windows line endings (CRLF), as the Java codec accepts them
        if self.eof() or self.s[self.p] != c:
            raise self.err(f"expected '{c}'")
        self.p += 1

    def err(self, msg: str) -> ValueError:
        return DecodeError(f"Invalid JDogo document at offset {self.p}: {msg}")

    def enter(self) -> None:
        self.depth += 1
        if self.depth > self.max_depth:
            raise LimitError(f"Maximum deserialization depth exceeded: {self.depth} > {self.max_depth}")

    def leave(self) -> None:
        self.depth -= 1

def skip_ws(c: "Cursor", newlines: bool = False) -> None:
    """Whitespace between tokens means nothing, as in JSON: spaces and tabs, and line breaks inside brackets."""
    s, n, p = c.s, len(c.s), c.p
    while p < n and (s[p] == ' ' or s[p] == '\t' or (newlines and (s[p] == '\n' or s[p] == '\r'))):
        p += 1
    c.p = p


def written_size(s: str, start: int, end: int) -> int:
    """The length of s[start:end] without the spaces and tabs at its end (rule 8.1: text as written)."""
    while end > start and (s[end - 1] == ' ' or s[end - 1] == '\t'):
        end -= 1
    return end - start


def parse_quoted(c: Cursor) -> str:
    """A JSON string literal at c.p, read by the json module's C scanner (raw control characters allowed,
    as in Java). The scanner returns the decoded text and the index after the closing quote."""
    c.expect('"')
    try:
        text, c.p = _scanstring(c.s, c.p, False)
    except ValueError as e:
        if c.s.find('"', c.p) < 0:
            raise c.err("unterminated quoted string") from None
        raise c.err(f"invalid quoted string: {e}") from None
    return text

# Bare tokens end at these characters (and at '(' or ')' inside a wrap). One regex match each, instead of a
# Python loop per character.
_TOKEN = re.compile(r'[^,\n\r\[\]{}:;]*')
_TOKEN_WRAP = re.compile(r'[^,\n\r\[\]{}:;()]*')
_VALUE_TOKEN = re.compile(r'[^,\n\r\]};]*')
_VALUE_TOKEN_WRAP = re.compile(r'[^,\n\r\]};)]*')


def parse_token(c: Cursor, in_wrap: bool) -> str:
    start = c.p
    c.p = (_TOKEN_WRAP if in_wrap else _TOKEN).match(c.s, start).end()
    return c.s[start:c.p].rstrip(' \t')

def parse_value_token(c: Cursor, in_wrap: bool) -> str:
    """A bare value runs to the next ',', ']', '}', ';' or line end (and ')' inside a wrap), as in Java:
    ':' and brackets inside it are text (timestamps, URLs, "key: value")."""
    start = c.p
    c.p = (_VALUE_TOKEN_WRAP if in_wrap else _VALUE_TOKEN).match(c.s, start).end()
    return c.s[start:c.p].rstrip(' \t')

_WS = ' \t\r\n'


def _starts_with_header(s: str) -> bool:
    """Whether the first non-whitespace character is '@', without copying the text."""
    for ch in s:
        if ch not in _WS:
            return ch == '@'
    return False


def parse_value(c: Cursor, in_wrap: bool, newlines: bool = False) -> Any:
    """One value, with the whitespace around it skipped (line breaks too when ``newlines``, inside brackets)."""
    if c.p < len(c.s) and c.s[c.p] in _WS:
        skip_ws(c, newlines)
    v = _parse_value(c, in_wrap)
    if v is not ABSENT and c.p < len(c.s) and c.s[c.p] in _WS:
        skip_ws(c, newlines)
    return v

def _parse_value(c: Cursor, in_wrap: bool) -> Any:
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
        s, n = c.s, len(c.s)
        if c.p < n and s[c.p] in _WS:
            skip_ws(c, True)
        while c.p < n and s[c.p] != ']':
            if len(lst) >= c.max_collection:
                raise LimitError("Maximum collection size exceeded")
            v = _parse_value(c, in_wrap)  # whitespace before it is already skipped
            if v is ABSENT:
                raise c.err("empty array element")  # as Java: never invent a null
            lst.append(v)
            if c.p < n and s[c.p] in _WS:
                skip_ws(c, True)
            if c.p < n and s[c.p] in (';', ','):
                c.p += 1
                if c.p < n and s[c.p] in _WS:
                    skip_ws(c, True)
                if not c.eof() and c.peek() == ']':
                    raise c.err("empty array element")  # trailing comma, as Java rejects it
                continue
            break
        c.expect(']')
        c.leave()
        return lst
    if ch == '{':
        c.enter()
        c.p += 1
        obj = {}
        s, n = c.s, len(c.s)
        if c.p < n and s[c.p] in _WS:
            skip_ws(c, True)
        while c.p < n and s[c.p] != '}':
            if s[c.p] == '"':
                key = parse_quoted(c)
                if c.p < n and s[c.p] in _WS:
                    skip_ws(c, True)
            else:
                start = c.p  # as Java: an unquoted key runs to the ':'
                while not c.eof() and c.peek() != ':':
                    c.p += 1
                key = c.s[start:c.p].rstrip(' \t\r\n')
            c.expect(':')
            if c.p < n and s[c.p] in _WS:
                skip_ws(c, True)
            v = _parse_value(c, in_wrap)
            if v is ABSENT:
                raise c.err("empty object value")  # as Java: never invent a null
            obj[key] = v
            if c.p < n and s[c.p] in _WS:
                skip_ws(c, True)
            if c.p < n and s[c.p] == ',':
                c.p += 1
                if c.p < n and s[c.p] in _WS:
                    skip_ws(c, True)
                if not c.eof() and c.peek() == '}':
                    raise c.err("trailing comma in object")  # as Java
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
            return text_int(tok)
        except ValueError:
            return finite_float(tok, c)
    return tok

def finite_float(tok: str, c: "Cursor") -> float:
    """A number too large for a 64-bit float (1e400) is an error, not infinity: infinity is not a JSON value
    and would be written back as null. Java rejects exponents it cannot represent as well."""
    f = float(tok)
    if math.isinf(f):
        raise c.err(f"number out of range: {tok[:40]}")
    return f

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
    skip_ws(c)
    if not c.eof() and c.peek() == '"':
        name = parse_quoted(c)
        skip_ws(c)
    else:
        start = c.p
        stop = set("{[?=@+^$,}\n\r")
        while not c.eof() and c.peek() not in stop:
            c.p += 1
        name = c.s[start:c.p].rstrip(' \t')
        if not name:
            raise c.err("expected a field name")  # as Java; an empty name must be written as ""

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
        skip_ws(c)
        start = c.p
        v = _parse_value(c, False)
        if v is ABSENT:
            raise c.err("empty constant")
        f.const_size = written_size(c.s, start, c.p)
        skip_ws(c)
        f.kind = CONST
        f.const_val = v
    elif ch == '@':
        c.p += 1
        f.kind = DICT
        f.dict = []
        f.dict_sizes = []
        while True:
            # Read like Java's readRaw: up to , ] } ; or the line end; ':' and brackets are text.
            start = c.p
            f.dict.append(parse_quoted(c) if not c.eof() and c.peek() == '"' else parse_value_token(c, False))
            f.dict_sizes.append(written_size(c.s, start, c.p))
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
                if not c.eof() and c.peek() == 't':
                    # '+t' / '+t3' (spec 2.2): a column of UTC timestamps stored as differences. It stands alone.
                    if f.kind == PREFIX:
                        raise c.err("'+t' cannot follow a prefix or suffix")
                    c.p += 1
                    f.time_unit = 0
                    if not c.eof() and c.peek() == '3':
                        c.p += 1
                        f.time_unit = 3
                    f.kind = TIME
                    f.delta = True
                    if not c.eof() and c.peek() in ('^', '$', '+'):
                        raise c.err("'+t' takes no other modifier")
                    break
                if f.kind == PREFIX:
                    f.delta = True
                else:
                    f.kind = DELTA
                    f.delta = True
                continue
            f.kind = PREFIX
            if not c.eof() and c.peek() == '"':
                start = c.p
                val = parse_quoted(c)
                f.affix_size += c.p - start
            else:
                start = c.p
                stop = set("+,}\n\r;" + ('$' if mod == '^' else '^'))
                while not c.eof() and c.peek() not in stop:
                    c.p += 1
                val = c.s[start:c.p].rstrip(' \t')
                f.affix_size += len(val)
            if mod == '^':
                f.prefix = val
            else:
                f.suffix = val
    return f

def parse_fields(c: Cursor, fields: List[Field], target: Dict[str, Any], started: List[bool], in_wrap: bool) -> None:
    for f in fields:
        if f.kind == CONST:
            c.copy(f.const_size)
            target[f.name] = _copy_deep(f.const_val)
            continue
        if f.kind == OBJ and not f.wrapped:
            # An unwrapped object writes no separator of its own: its fields are cells of this row.
            sub = {}
            parse_fields(c, f.sub or [], sub, started, in_wrap)
            target[f.name] = sub
            continue
        s, p = c.s, c.p
        if started[0]:
            # As Java: every cell after the first needs its ',', so a cut-off row is an error.
            # Usual case first: the ',' right here, no spaces.
            if p < len(s) and s[p] == ',':
                c.p = p = p + 1
            else:
                skip_ws(c)
                c.expect(',')
                p = c.p
        started[0] = True
        if p < len(s) and (s[p] == ' ' or s[p] == '\t'):
            skip_ws(c)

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
                # As Java: '[]' is empty; otherwise every item up to ']' is read, one per ';'. A wrapped item is
                # '(...)' or '~' (anything else is an error, not skipped); an unwrapped item may be empty.
                if not c.eof() and c.peek() == ']':
                    c.p += 1
                else:
                    while True:
                        if len(lst) >= c.max_collection:
                            raise LimitError("Maximum collection size exceeded")
                        if f.wrapped:
                            if not c.eof() and c.peek() == '~':
                                c.p += 1
                                lst.append(None)
                            else:
                                c.expect('(')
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
                        c.expect(']')
                        break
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
    if c.p < len(c.s) and c.s[c.p] in _WS:
        skip_ws(c)

def parse_leaf(c: Cursor, f: Field, in_wrap: bool) -> Any:
    if f.kind == DICT:
        idx_tok = parse_token(c, in_wrap)
        # As Java: an index outside the dictionary is an error, not a value (Python's -1 would even wrap).
        if not (idx_tok.isascii() and idx_tok.isdigit()) or int(idx_tok) >= len(f.dict or []):
            raise c.err(f"dictionary index out of range: {idx_tok!r}")
        i = int(idx_tok)
        c.copy(f.dict_sizes[i])
        return f.dict[i]
    if f.kind == PREFIX:
        if not c.eof() and c.peek() == '~':
            c.p += 1
            return None
        c.copy(f.affix_size)
        if f.delta:
            diff_tok = parse_token(c, in_wrap)
            diff = delta_int(diff_tok, c)
            cur = add_delta(f.prev, diff, c)
            f.prev = cur
            return (f.prefix or "") + str(cur) + (f.suffix or "")
        mid = parse_quoted(c) if c.peek() == '"' else parse_value_token(c, in_wrap)
        return (f.prefix or "") + mid + (f.suffix or "")
    if f.kind == DELTA:
        diff_tok = parse_token(c, in_wrap)
        diff = delta_int(diff_tok, c)
        cur = add_delta(f.prev, diff, c)
        f.prev = cur
        return cur
    if f.kind == TIME:
        diff_tok = parse_token(c, in_wrap)
        diff = delta_int(diff_tok, c)
        cur = add_delta(f.prev, diff, c)
        text = format_timestamp(f.time_unit, cur)
        if text is None:
            raise c.err("timestamp out of range")
        f.prev = cur
        return text
    if not in_wrap and c.peek() == '^':
        p = c.p
        q = p + 1
        while q < len(c.s) and c.s[q] in ' \t':
            q += 1
        next_char = c.s[q] if q < len(c.s) else ''
        if q >= len(c.s) or next_char in (',', ']', '}', ';', '\n', '\r') or (in_wrap and next_char == ')'):
            c.p += 1
            c.copy(f.prev_size)
            return f.prev_val
    start = c.p
    v = _parse_value(c, in_wrap)  # parse_fields has skipped the spaces before the cell
    if v is not ABSENT:
        f.prev_val = v
        f.prev_size = written_size(c.s, start, c.p)
        if c.p < len(c.s) and c.s[c.p] in ' \t':
            skip_ws(c)
    return v

DELTA_RE = re.compile(r'-?[0-9]+')


def delta_int(tok: str, c: "Cursor") -> int:
    """A difference cell: an optional '-' and ASCII digits, as Java reads it. Python's int() also takes
    '+50', ' 50', '5_0' and non-ASCII digits, which no writer produces."""
    if not DELTA_RE.fullmatch(tok) or len(tok) > 20:
        raise c.err(f"expected integer, got {tok[:40]!r}")
    return text_int(tok)


INT64_MIN, INT64_MAX = -2 ** 63, 2 ** 63 - 1


def add_delta(prev: Optional[int], diff: int, c: "Cursor") -> int:
    """The running value of a difference column. As Java: a difference or value outside 64 bits is an error
    (writers use differences only within 64 bits)."""
    cur = diff if prev is None else prev + diff
    if not (INT64_MIN <= diff <= INT64_MAX and INT64_MIN <= cur <= INT64_MAX):
        raise c.err("integer out of range")
    return cur


HYBRID_NUMBER_RE = re.compile(r'-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?$')


def read_hybrid_scalar(c: Cursor, dense_cell: bool) -> Any:
    if c.eof():
        raise c.err("missing value")
    ch = c.peek()
    if ch == '"':
        return parse_quoted(c)
    if not dense_cell and ch in ('{', '['):
        return _parse_value(c, False)  # ends at the bracket: the space after it separates the next field (rule 7.1)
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
            return finite_float(tok, c)
        return text_int(tok)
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
            raise LimitError("Maximum collection size exceeded")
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


def decode(text: str, max_depth: int = 64, max_collection: int = 100_000,
           max_expansion: int = DEFAULT_MAX_EXPANSION) -> Any:
    """Decode a JDogo document. Limits match the other SDKs and the spec (depth 64, 100,000 items, 50,000,000
    characters copied by constants, dictionaries, prefixes, suffixes and '^' cells).
    Bad input always raises ValueError, even when a caller raises max_depth past Python's recursion limit."""
    try:
        return _decode(text, max_depth, max_collection, max_expansion)
    except RecursionError:
        raise DecodeError("Invalid JDogo document: nesting is too deep for this Python stack") from None


def _decode(text: str, max_depth: int, max_collection: int, max_expansion: int = DEFAULT_MAX_EXPANSION) -> Any:
    if text.startswith('\ufeff'):
        text = text[1:]  # a byte-order mark is not part of the document (RFC 8259 lets readers ignore it)
    s = text.rstrip('\r\n')
    if not s.strip(' \t\r\n'):
        s = ''  # whitespace only reads as nothing, like empty text
    if not s:
        return None

    c = Cursor(s, max_depth, max_collection, max_expansion)
    if not _starts_with_header(s):
        v = parse_value(c, False, True)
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
                raise LimitError("Maximum collection size exceeded")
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
        f.prev_size = 0

    if mode == 0:
        rows = []
        while not c.eof():
            c.expect('\n')
            if len(rows) >= c.max_collection:
                raise LimitError("Maximum collection size exceeded")
            row = {}
            parse_fields(c, fields, row, [False], False)
            rows.append(row)
        return rows

    if mode == 1:
        if not c.eof():
            c.expect('\n')
            obj = {}
            parse_fields(c, fields, obj, [False], False)
            if not c.eof():
                raise c.err("unexpected trailing data")  # as Java: nothing may follow the one row
            return obj
        raise c.err("a single-object document ('@=') needs its row")  # as Java; '{}' is written inline

    # mode 2: keyed
    result_map = {}
    while not c.eof():
        c.expect('\n')
        if len(result_map) >= c.max_collection:
            raise LimitError("Maximum collection size exceeded")
        skip_ws(c)
        key = parse_quoted(c) if c.peek() == '"' else parse_value_token(c, False)  # like Java readRaw: ':' is text
        row = {}
        parse_fields(c, fields, row, [True], False)
        result_map[key] = row
    return result_map


def iter_decode(text: str, max_depth: int = 64, max_expansion: int = DEFAULT_MAX_EXPANSION) -> Any:
    """Stream rows from a JDogo document one by one without buffering the entire collection."""
    if text.startswith('\ufeff'):
        text = text[1:]  # a byte-order mark is not part of the document (RFC 8259 lets readers ignore it)
    s = text.rstrip('\r\n')
    if not s.strip(' \t\r\n'):
        s = ''  # whitespace only reads as nothing, like empty text
    if not s:
        return
    c = Cursor(s, max_depth, 100_000_000, max_expansion)
    if not _starts_with_header(s):
        v = parse_value(c, False, True)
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
        f.prev_size = 0

    if mode == 0:
        while not c.eof():
            c.expect('\n')
            row_dict = {}
            c.expansion = 0  # per row in a streaming reader (spec 2.3.2 rule 8.2)
            parse_fields(c, fields, row_dict, [False], False)
            yield row_dict
        return

    if mode == 1:
        if not c.eof():
            c.expect('\n')
            obj = {}
            parse_fields(c, fields, obj, [False], False)
            if not c.eof():
                raise c.err("unexpected trailing data")
            yield obj
            return
        raise c.err("a single-object document ('@=') needs its row")

    while not c.eof():
        c.expect('\n')
        skip_ws(c)
        key = parse_quoted(c) if c.peek() == '"' else parse_value_token(c, False)  # like Java readRaw: ':' is text
        row_dict = {}
        c.expansion = 0
        parse_fields(c, fields, row_dict, [True], False)
        yield (key, row_dict)

