"""
JDogo Compute Mode Module.
Implements safe recursive descent parsing and deterministic evaluation
of filter and aggregation expressions over structured tabular data.
Zero execution of model text (no eval/exec).
"""

from typing import Any, Dict, List, Optional, Tuple, Set, Union
import json
import decimal
import math
import re

COMPUTE_INSTRUCTION = (
    "Write a query expression to answer the question: count | count distinct(col) | sum(col) | avg(col) | min(col) | max(col) | [top|bottom] group by col with count|sum(col)|avg(col).\n"
    "Operators: = != < <= > >= in [..] and or not. is null (null or missing) / is not null / is missing (no such field) / is present (field there, even if null)\n"
    "min(col) and max(col) also work on text and timestamps. Nested fields: write customer.city.\n"
    "For lists items[], write items.sku or items.length. Use double quotes for strings.\n"
    "Examples:\n"
    '  count where status = "SHIPPED"\n'
    '  count distinct(city)\n'
    '  group by team with sum(points)\n'
    '  count where items.length >= 3\n'
    "Always answer with an expression, even when the schema already shows the number.\n"
    "Answer with one line: the expression only."
)

COMPUTE_ROUTING_INSTRUCTION = (
    "Write a query expression to answer the question: count | count distinct(col) | sum(col) | avg(col) | min(col) | max(col).\n"
    "Operators: = != < <= > >= in [..] and or not. is null (null or missing) / is not null / is missing (no such field) / is present (field there, even if null)\n"
    "min(col) and max(col) also work on text and timestamps. Nested fields: write customer.city.\n"
    "For lists items[], write items.sku or items.length. Use double quotes for strings.\n"
    "Examples:\n"
    '  count where status = "SHIPPED"\n'
    '  count distinct(city)\n'
    '  count where items.length >= 3\n'
    "If the question asks to list records, retrieve specific fields, look up an entity, or perform operations not supported by the grammar (such as group-by, percentage/ratios, or row arithmetic like price * qty), answer: NEED_ROWS.\n"
    "Always answer with an expression when the grammar can express the question, even when the schema already shows the number.\n"
    "Answer with one line: the expression only, or NEED_ROWS."
)

_NEED_ROWS_RE = re.compile(r"\bNEED_ROWS\b", re.IGNORECASE)

def is_need_rows(text: Optional[str]) -> bool:
    """Returns True if the text indicates a NEED_ROWS routing response."""
    if not text or not isinstance(text, str):
        return False
    return bool(_NEED_ROWS_RE.search(text))


class ParseError(Exception):
    """Raised when an expression violates the compute grammar."""
    pass

class EvalError(Exception):
    """Raised when an expression encounters type or path errors during evaluation."""
    pass


# ---------------------------------------------------------------------------
# AST Definitions
# ---------------------------------------------------------------------------

class ASTNode:
    pass

class Agg(ASTNode):
    def __init__(self, name: str, path: Optional[List[str]] = None):
        self.name = name.lower() # count, count_distinct, sum, avg, min, max
        self.path = path # e.g. ['items', 'qty'] or ['amount']

    def __repr__(self):
        if self.name == "count_distinct" and self.path:
            return f"count distinct({'.'.join(self.path)})"
        if self.path:
            return f"{self.name}({'.'.join(self.path)})"
        return self.name

class GroupBy(ASTNode):
    """Group rows by a key and score each group with count / sum / avg.

    limit None or 1: the single best group (a tie is an error).
    limit N > 1:     the N best groups, best first (a tie at the cut is an error).
    rank_all:        every group, best first (ties keep first-appearance order).
    having:          every group whose score passes (op, number), in first-appearance order.
    """
    def __init__(self, group_path: List[str], agg: Agg, order: str = "top", limit: Optional[int] = None,
                 rank_all: bool = False, having: Optional[Tuple[str, Any]] = None):
        self.name = "group_by"
        self.group_path = group_path
        self.agg = agg
        self.order = order.lower()
        self.limit = limit
        self.rank_all = rank_all
        self.having = having

    def __repr__(self):
        lead = "rank " if self.rank_all else (f"{self.order} {self.limit} " if self.limit and self.limit > 1 else
                                              ("bottom " if self.order == "bottom" else ""))
        tail = f" having {self.having[0]} {self.having[1]}" if self.having else ""
        return f"{lead}group by {'.'.join(self.group_path)} with {self.agg}{tail}"


class Ratio(ASTNode):
    """ratio(A, B) = A / B, and percent(A) = 100 * A / count, percent(A, B) = 100 * A / B,
    where A and B are aggregates with their own optional 'where'."""
    def __init__(self, num: "Query", den: Optional["Query"], percent: bool):
        self.name = "percent" if percent else "ratio"
        self.num = num
        self.den = den
        self.percent = percent

    def __repr__(self):
        inner = f"{self.num}" + (f", {self.den}" if self.den is not None else "")
        return f"{self.name}({inner})"

class Cond(ASTNode):
    pass

class Or(Cond):
    def __init__(self, left: Cond, right: Cond):
        self.left = left
        self.right = right

    def __repr__(self):
        return f"({self.left} or {self.right})"

class And(Cond):
    def __init__(self, left: Cond, right: Cond):
        self.left = left
        self.right = right

    def __repr__(self):
        return f"({self.left} and {self.right})"

class Not(Cond):
    def __init__(self, inner: Cond):
        self.inner = inner

    def __repr__(self):
        return f"not {self.inner}"

class Compare(Cond):
    def __init__(self, path: List[str], op: str, value: Any):
        self.path = path
        self.op = op # =, !=, <, <=, >, >=
        self.value = value

    def __repr__(self):
        val_repr = json.dumps(self.value) if isinstance(self.value, str) else str(self.value)
        return f"{'.'.join(self.path)} {self.op} {val_repr}"

class In(Cond):
    def __init__(self, path: List[str], values: List[Any]):
        self.path = path
        self.values = values

    def __repr__(self):
        vals_repr = "[" + ", ".join(json.dumps(v) if isinstance(v, str) else str(v) for v in self.values) + "]"
        return f"{'.'.join(self.path)} in {vals_repr}"

class IsNull(Cond):
    def __init__(self, path: List[str]):
        self.path = path

    def __repr__(self):
        return f"{'.'.join(self.path)} is null"

class IsNotNull(Cond):
    def __init__(self, path: List[str]):
        self.path = path

    def __repr__(self):
        return f"{'.'.join(self.path)} is not null"

class IsMissing(Cond):
    """The field is not there at all (a null value is not missing)."""
    def __init__(self, path: List[str]):
        self.path = path

    def __repr__(self):
        return f"{'.'.join(self.path)} is missing"

class IsPresent(Cond):
    """The field is there, whatever its value (null included)."""
    def __init__(self, path: List[str]):
        self.path = path

    def __repr__(self):
        return f"{'.'.join(self.path)} is present"

class Query(ASTNode):
    def __init__(self, agg: Union[Agg, GroupBy], cond: Optional[Cond] = None):
        self.agg = agg
        self.cond = cond

    def __repr__(self):
        if self.cond:
            return f"{self.agg} where {self.cond}"
        return str(self.agg)


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

KEYWORDS = {
    "count", "sum", "avg", "min", "max",
    "where", "or", "and", "not", "in", "is",
    "null", "true", "false",
    "distinct", "group", "by", "with", "top", "bottom"
}

def tokenize(s: str) -> List[Tuple[str, Any, int]]:
    tokens: List[Tuple[str, Any, int]] = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c == '(':
            tokens.append(("LPAREN", "(", i))
            i += 1
        elif c == ')':
            tokens.append(("RPAREN", ")", i))
            i += 1
        elif c == '[':
            tokens.append(("LBRACKET", "[", i))
            i += 1
        elif c == ']':
            tokens.append(("RBRACKET", "]", i))
            i += 1
        elif c == ',':
            tokens.append(("COMMA", ",", i))
            i += 1
        elif c == '.':
            tokens.append(("DOT", ".", i))
            i += 1
        elif c == '=':
            tokens.append(("OP", "=", i))
            i += 1
        elif c == '!':
            if i + 1 < n and s[i+1] == '=':
                tokens.append(("OP", "!=", i))
                i += 2
            else:
                raise ParseError(f"Unexpected character '!' at pos {i}")
        elif c == '<':
            if i + 1 < n and s[i+1] == '=':
                tokens.append(("OP", "<=", i))
                i += 2
            else:
                tokens.append(("OP", "<", i))
                i += 1
        elif c == '>':
            if i + 1 < n and s[i+1] == '=':
                tokens.append(("OP", ">=", i))
                i += 2
            else:
                tokens.append(("OP", ">", i))
                i += 1
        elif c in ('"', "'"):
            quote_char = c
            start = i
            i += 1
            chars = []
            while i < n and s[i] != quote_char:
                if s[i] == '\\' and i + 1 < n:
                    i += 1
                    chars.append(s[i])
                else:
                    chars.append(s[i])
                i += 1
            if i >= n:
                raise ParseError(f"Unterminated string literal at pos {start}")
            i += 1
            tokens.append(("STRING", "".join(chars), start))
        elif c.isdigit() or (c == '-' and i + 1 < n and s[i+1].isdigit()):
            start = i
            i += 1
            while i < n and (s[i].isdigit() or s[i] == '.'):
                i += 1
            num_str = s[start:i]
            if '.' in num_str:
                tokens.append(("NUMBER", float(num_str), start))
            else:
                tokens.append(("NUMBER", int(num_str), start))
        elif c.isalpha() or c == '_':
            start = i
            while i < n and (s[i].isalnum() or s[i] == '_'):
                i += 1
            word = s[start:i]
            lower = word.lower()
            if lower in KEYWORDS:
                tokens.append((lower.upper(), lower, start))
            else:
                tokens.append(("IDENT", word, start))
        else:
            raise ParseError(f"Unexpected character '{c}' at pos {i}")
    tokens.append(("EOF", "", n))
    return tokens


# ---------------------------------------------------------------------------
# Recursive Descent Parser
# ---------------------------------------------------------------------------

class Parser:
    def __init__(self, tokens: List[Tuple[str, Any, int]]):
        self.tokens = tokens
        self.pos = 0
        self.depth = 0

    def current(self) -> Tuple[str, Any, int]:
        return self.tokens[self.pos]

    def peek_type(self, offset: int = 0) -> str:
        i = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[i][0]

    def consume(self, expected_type: Optional[str] = None) -> Tuple[str, Any, int]:
        tok = self.current()
        if expected_type and tok[0] != expected_type:
            raise ParseError(f"Expected {expected_type} but got {tok[0]} at pos {tok[2]}")
        self.pos += 1
        return tok

    def consume_ident(self) -> Tuple[str, Any, int]:
        tok = self.current()
        if tok[0] == "IDENT" or tok[0] in ("GROUP", "BY", "TOP", "BOTTOM", "WITH", "DISTINCT"):
            self.pos += 1
            return tok
        raise ParseError(f"Expected identifier but got {tok[0]} at pos {tok[2]}")

    def parse_path(self) -> List[str]:
        tok = self.consume_ident()
        if self.peek_type() == "LBRACKET":
            self.consume("LBRACKET")
            self.consume("RBRACKET")
        parts = [tok[1]]
        while self.peek_type() == "DOT":
            self.consume("DOT")
            sub = self.consume_ident()
            if self.peek_type() == "LBRACKET":
                self.consume("LBRACKET")
                self.consume("RBRACKET")
            parts.append(sub[1])
        return parts

    def parse_value(self) -> Any:
        tok = self.current()
        if tok[0] == "STRING":
            self.consume("STRING")
            return tok[1]
        elif tok[0] == "NUMBER":
            self.consume("NUMBER")
            return tok[1]
        elif tok[0] == "TRUE":
            self.consume("TRUE")
            return True
        elif tok[0] == "FALSE":
            self.consume("FALSE")
            return False
        raise ParseError(f"Expected value literal but got {tok[0]} at pos {tok[2]}")

    def parse_ratio(self) -> Query:
        """ratio(A, B) / percent(A[, B]): A and B are aggregates with their own optional 'where'."""
        percent = str(self.consume()[1]).lower() == "percent"
        self.consume("LPAREN")
        num = self.parse_simple_query()
        den = None
        if self.peek_type() == "COMMA":
            self.consume("COMMA")
            den = self.parse_simple_query()
        elif not percent:
            raise ParseError("ratio needs two aggregates: ratio(A, B)")
        self.consume("RPAREN")
        if self.peek_type() != "EOF":
            tok = self.current()
            raise ParseError(f"Unexpected token {tok[0]} after {('percent' if percent else 'ratio')}(...) at pos {tok[2]}")
        return Query(Ratio(num, den, percent))

    def parse_simple_query(self) -> Query:
        agg = self.parse_agg()
        cond = None
        if self.peek_type() == "WHERE":
            self.consume("WHERE")
            cond = self.parse_cond()
        return Query(agg, cond)

    def parse_having(self) -> Optional[Tuple[str, Any]]:
        tok = self.current()
        if tok[0] == "IDENT" and str(tok[1]).lower() == "having":
            self.consume()
            op = self.current()
            if op[0] != "OP":
                raise ParseError(f"having needs a comparison such as '> 10' at pos {op[2]}")
            self.consume()
            num = self.current()
            if num[0] != "NUMBER":
                raise ParseError(f"having compares the group score with a number, at pos {num[2]}")
            self.consume()
            return (op[1], num[1])
        return None

    def parse_query(self) -> Query:
        tok = self.current()
        # 'ratio', 'percent' and 'rank' are not reserved: they only start a query in these positions.
        if tok[0] == "IDENT" and str(tok[1]).lower() in ("ratio", "percent") and self.peek_type(1) == "LPAREN":
            return self.parse_ratio()
        rank_all = False
        if tok[0] == "IDENT" and str(tok[1]).lower() == "rank" and self.peek_type(1) == "GROUP":
            self.consume()
            rank_all = True
            tok = self.current()
        order = "top"
        has_order = False
        limit = None
        if tok[0] in ("TOP", "BOTTOM") and not rank_all:
            order_tok = self.consume()
            order = order_tok[1].lower()
            has_order = True
            if self.peek_type() == "NUMBER":
                num_tok = self.consume()
                if not isinstance(num_tok[1], int) or isinstance(num_tok[1], bool) or num_tok[1] < 1:
                    raise ParseError(f"{order} needs a whole number of groups, got {num_tok[1]}")
                limit = num_tok[1]

        tok = self.current()
        cond = None
        if tok[0] == "GROUP":
            self.consume("GROUP")
            self.consume("BY")
            group_path = self.parse_path()
            self.consume("WITH")
            sub_agg = self.parse_agg()
            if sub_agg.name not in ("count", "sum", "avg"):
                raise ParseError(f"group by only supports count, sum, avg; got {sub_agg.name}")
            having = self.parse_having()
            if self.peek_type() == "WHERE":
                self.consume("WHERE")
                cond = self.parse_cond()
            if having is None:
                having = self.parse_having()
            agg = GroupBy(group_path, sub_agg, order, limit, rank_all, having)
        else:
            agg = self.parse_agg()
            if self.peek_type() == "WHERE":
                self.consume("WHERE")
                cond = self.parse_cond()
            if self.peek_type() == "GROUP":
                self.consume("GROUP")
                self.consume("BY")
                group_path = self.parse_path()
                if self.peek_type() == "WITH":
                    self.consume("WITH")
                    sub_agg = self.parse_agg()
                else:
                    sub_agg = agg
                if sub_agg.name not in ("count", "sum", "avg"):
                    raise ParseError(f"group by only supports count, sum, avg; got {sub_agg.name}")
                having = self.parse_having()
                if self.peek_type() == "WHERE":
                    self.consume("WHERE")
                    c2 = self.parse_cond()
                    cond = And(cond, c2) if cond else c2
                if having is None:
                    having = self.parse_having()
                agg = GroupBy(group_path, sub_agg, order, limit, rank_all, having)
            elif has_order or rank_all:
                raise ParseError(f"{'rank' if rank_all else order} only supported with group by")

        if self.peek_type() != "EOF":
            tok = self.current()
            raise ParseError(f"Unexpected token {tok[0]} after query at pos {tok[2]}")
        return Query(agg, cond)

    def parse_group_by(self) -> GroupBy:
        order = "top"
        if self.peek_type() in ("TOP", "BOTTOM"):
            order = self.consume()[1].lower()
            if self.peek_type() == "NUMBER":
                num_tok = self.consume()
                if num_tok[1] != 1:
                    raise ParseError(f"group by only supports top/bottom 1; got {num_tok[1]}")
        self.consume("GROUP")
        self.consume("BY")
        group_path = self.parse_path()
        self.consume("WITH")
        sub_agg = self.parse_agg()
        if sub_agg.name not in ("count", "sum", "avg"):
            raise ParseError(f"group by only supports count, sum, avg; got {sub_agg.name}")
        return GroupBy(group_path, sub_agg, order)

    def parse_agg(self) -> Agg:
        tok = self.current()
        if tok[0] == "COUNT":
            self.consume("COUNT")
            if self.peek_type() == "DISTINCT":
                self.consume("DISTINCT")
                self.consume("LPAREN")
                path = self.parse_path()
                self.consume("RPAREN")
                return Agg("count_distinct", path)
            elif self.peek_type() == "LPAREN":
                self.consume("LPAREN")
                if self.peek_type() == "DISTINCT":
                    self.consume("DISTINCT")
                    path = self.parse_path()
                    self.consume("RPAREN")
                    return Agg("count_distinct", path)
                elif self.peek_type() == "RPAREN":
                    self.consume("RPAREN")
                    return Agg("count")
                else:
                    path = self.parse_path()
                    self.consume("RPAREN")
                    return Agg("count", path)
            return Agg("count")
        elif tok[0] == "IDENT" and str(tok[1]).lower() == "median" and self.peek_type(1) == "LPAREN":
            # 'median' is not a reserved word: it is an aggregate only when followed by '('.
            self.consume()
            self.consume("LPAREN")
            path = self.parse_path()
            self.consume("RPAREN")
            return Agg("median", path)
        elif tok[0] in ("SUM", "AVG", "MIN", "MAX"):
            name = self.consume()[1].lower()
            self.consume("LPAREN")
            if self.peek_type() == "DISTINCT":
                raise ParseError("distinct is only supported with count")
            path = self.parse_path()
            self.consume("RPAREN")
            return Agg(name, path)
        raise ParseError(f"Expected aggregate function at pos {tok[2]}")

    def parse_cond(self) -> Cond:
        left = self.parse_term()
        while self.peek_type() == "OR":
            self.consume("OR")
            right = self.parse_term()
            left = Or(left, right)
        return left

    def parse_term(self) -> Cond:
        left = self.parse_factor()
        while self.peek_type() == "AND":
            self.consume("AND")
            right = self.parse_factor()
            left = And(left, right)
        return left

    def parse_factor(self) -> Cond:
        if self.peek_type() == "NOT":
            self.consume("NOT")
            self.depth += 1
            if self.depth > 32:
                raise ParseError("Expression nested too deeply")
            inner = self.parse_factor()
            self.depth -= 1
            return Not(inner)
        elif self.peek_type() == "LPAREN":
            self.consume("LPAREN")
            self.depth += 1
            if self.depth > 32:
                raise ParseError("Expression nested too deeply")
            inner = self.parse_cond()
            self.consume("RPAREN")
            self.depth -= 1
            return inner
        return self.parse_compare()

    def parse_compare(self) -> Cond:
        path = self.parse_path()
        tok = self.current()
        if tok[0] == "IS":
            self.consume("IS")
            nxt = self.current()
            if nxt[0] == "IDENT" and str(nxt[1]).lower() in ("missing", "present"):
                # 'missing' and 'present' are not reserved words; they only mean this after 'is'
                self.consume()
                return IsMissing(path) if str(nxt[1]).lower() == "missing" else IsPresent(path)
            if self.peek_type() == "NOT":
                self.consume("NOT")
                self.consume("NULL")
                return IsNotNull(path)
            self.consume("NULL")
            return IsNull(path)
        elif tok[0] == "IN":
            self.consume("IN")
            self.consume("LBRACKET")
            values = [self.parse_value()]
            while self.peek_type() == "COMMA":
                self.consume("COMMA")
                values.append(self.parse_value())
            self.consume("RBRACKET")
            return In(path, values)
        elif tok[0] == "OP":
            op = self.consume("OP")[1]
            val = self.parse_value()
            return Compare(path, op, val)
        raise ParseError(f"Expected comparison operator at pos {tok[2]}")


def parse_expression(expr_str: str) -> Query:
    if len(expr_str) > 2000:
        raise ParseError("Expression too long")
    tokens = tokenize(expr_str)
    parser = Parser(tokens)
    return parser.parse_query()


def is_group_by_query(expr_str: Optional[str]) -> bool:
    """True for group-by and the other forms that have not been validated in a live routing test
    (ranked or filtered groups, ratio, percent, median). ask() rejects these unless allow_group_by is set."""
    if not expr_str or not isinstance(expr_str, str):
        return False
    try:
        q = parse_expression(expr_str)
        return isinstance(q.agg, (GroupBy, Ratio)) or getattr(q.agg, "name", None) == "median"
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

def _resolve_path(path: Optional[List[str]], rows: List[Any]) -> None:
    """A leaf name that is not a top-level column but sits under exactly one nested object or list
    (``city`` for ``customer.city``) is completed in place. Anything else is left for validation."""
    if not path or not rows:
        return
    head = path[0]
    sample = [r for r in rows[:200] if isinstance(r, dict)]
    if any(head in r for r in sample) or head.lower() in ("length", "size"):
        return
    parents = set()
    for r in sample:
        for k, v in r.items():
            if isinstance(v, dict) and head in v:
                parents.add(k)
            elif isinstance(v, list) and any(isinstance(i, dict) and head in i for i in v):
                parents.add(k)
    if len(parents) == 1:
        path.insert(0, parents.pop())


def _resolve_query(q: Any, rows: List[Any]) -> None:
    if isinstance(q, Query):
        _resolve_query(q.agg, rows)
        for p in (_get_cond_paths(q.cond) if q.cond is not None else []):
            _resolve_path(p, rows)
    elif isinstance(q, Ratio):
        _resolve_query(q.num, rows)
        if q.den is not None:
            _resolve_query(q.den, rows)
    elif isinstance(q, GroupBy):
        _resolve_path(q.group_path, rows)
        _resolve_query(q.agg, rows)
    elif isinstance(q, Agg):
        _resolve_path(q.path, rows)


def _validate_path(path: List[str], rows: List[Any]) -> None:
    if not path or not rows:
        return
    current_level = list(rows)
    for curr in path:
        next_level = []
        found = False
        for obj in current_level:
            if obj is None:
                continue
            if isinstance(obj, dict):
                if curr in obj:
                    found = True
                    next_level.append(obj[curr])
            elif isinstance(obj, list):
                if curr.lower() in ("length", "size"):
                    found = True
                for item in obj:
                    if isinstance(item, dict) and curr in item:
                        found = True
                        next_level.append(item[curr])
        if not found:
            raise EvalError(f"Unknown column '{curr}'")
        current_level = next_level


def _get_path_values(obj: Any, path: List[str]) -> List[Any]:
    """
    Traverses obj using path components. Returns list of leaf values encountered.
    A missing key resolves to [None].
    """
    if obj is None:
        return [None]
    if not path:
        return [obj]
    curr = path[0]
    rest = path[1:]

    if isinstance(obj, dict):
        if curr not in obj:
            return [None]
        val = obj[curr]
        if not rest:
            return [val]
        return _get_path_values(val, rest)
    elif isinstance(obj, list):
        if len(path) == 1 and curr.lower() in ("length", "size") and not (obj and isinstance(obj[0], dict) and curr in obj[0]):
            return [len(obj)]
        res = []
        for item in obj:
            res.extend(_get_path_values(item, path))
        return res
    raise EvalError(f"Cannot traverse path '{curr}' on non-object {type(obj).__name__}")


def _field_present(obj: Any, path: List[str]) -> List[bool]:
    """For each place the path leads to, whether its last field is there (null counts as there)."""
    if not path:
        return [True]
    if isinstance(obj, list):
        res: List[bool] = []
        for item in obj:
            res.extend(_field_present(item, path))
        return res
    if not isinstance(obj, dict):
        return [False]
    if path[0] not in obj:
        return [False]
    if len(path) == 1:
        return [True]
    nxt = obj[path[0]]
    if nxt is None:
        return [False]
    return _field_present(nxt, path[1:])


def _compare_values(a: Any, op: str, b: Any) -> bool:
    if a is None or b is None:
        if op == "=":
            return a is b
        if op == "!=":
            return a is not b
        return False

    # Disallow cross-type comparison between numbers and non-numbers
    a_is_num = isinstance(a, (int, float)) and not isinstance(a, bool)
    b_is_num = isinstance(b, (int, float)) and not isinstance(b, bool)
    if a_is_num != b_is_num:
        raise EvalError(f"Type mismatch: cannot compare {type(a).__name__} with {type(b).__name__}")

    # Booleans only support = and !=
    if isinstance(a, bool) or isinstance(b, bool):
        if not (isinstance(a, bool) and isinstance(b, bool)):
            raise EvalError(f"Type mismatch: cannot compare boolean with {type(b).__name__}")
        if op == "=":
            return a == b
        if op == "!=":
            return a != b
        raise EvalError(f"Unsupported operator '{op}' for booleans")

    # Strings only support exact match
    if isinstance(a, str) and isinstance(b, str):
        if op == "=":
            return a == b
        if op == "!=":
            return a != b
        if op == "<":
            return a < b
        if op == "<=":
            return a <= b
        if op == ">":
            return a > b
        if op == ">=":
            return a >= b

    if a_is_num and b_is_num:
        if op == "=":
            return a == b
        if op == "!=":
            return a != b
        if op == "<":
            return a < b
        if op == "<=":
            return a <= b
        if op == ">":
            return a > b
        if op == ">=":
            return a >= b

    raise EvalError(f"Unsupported comparison between {type(a).__name__} and {type(b).__name__}")


def _get_cond_paths(c: Cond) -> List[List[str]]:
    if isinstance(c, (Compare, In, IsNull, IsNotNull, IsMissing, IsPresent)):
        return [c.path]
    if isinstance(c, (And, Or)):
        return _get_cond_paths(c.left) + _get_cond_paths(c.right)
    if isinstance(c, Not):
        return _get_cond_paths(c.inner)
    return []


def _flatten_and(c: Cond) -> List[Cond]:
    if isinstance(c, And):
        return _flatten_and(c.left) + _flatten_and(c.right)
    return [c]


def _is_item_cond(c: Cond, list_name: str) -> bool:
    paths = _get_cond_paths(c)
    if not paths:
        return False
    for p in paths:
        if p[0] != list_name:
            return False
        if len(p) < 2:
            return False
        if len(p) == 2 and p[1] in ("length", "size"):
            return False
    return True


def _eval_cond(cond: Cond, row: Any) -> bool:
    if isinstance(cond, Or):
        return _eval_cond(cond.left, row) or _eval_cond(cond.right, row)
    if isinstance(cond, And):
        conjuncts = _flatten_and(cond)
        list_keys = [k for k, v in row.items() if isinstance(v, list)] if isinstance(row, dict) else []
        handled_ids = set()
        for lk in list_keys:
            item_conds = [c for c in conjuncts if _is_item_cond(c, lk)]
            if len(item_conds) > 1:
                items = row[lk]
                matched_item = False
                for item in items:
                    sub_env = {lk: [item]}
                    if all(_eval_cond(c, sub_env) for c in item_conds):
                        matched_item = True
                        break
                if not matched_item:
                    return False
                for c in item_conds:
                    handled_ids.add(id(c))
        for c in conjuncts:
            if id(c) not in handled_ids:
                if not _eval_cond(c, row):
                    return False
        return True
    if isinstance(cond, Not):
        return not _eval_cond(cond.inner, row)
    if isinstance(cond, Compare):
        vals = _get_path_values(row, cond.path)
        return any(_compare_values(v, cond.op, cond.value) for v in vals)
    if isinstance(cond, In):
        vals = _get_path_values(row, cond.path)
        for v in vals:
            if v is not None:
                for target in cond.values:
                    if _compare_values(v, "=", target):
                        return True
        return False
    if isinstance(cond, IsNull):
        vals = _get_path_values(row, cond.path)
        return any(v is None for v in vals)
    if isinstance(cond, IsNotNull):
        vals = _get_path_values(row, cond.path)
        return any(v is not None for v in vals)
    if isinstance(cond, IsMissing):
        return not any(_field_present(row, cond.path))
    if isinstance(cond, IsPresent):
        return any(_field_present(row, cond.path))
    raise EvalError(f"Unknown condition type: {type(cond).__name__}")


def _collect_aggregate_values(row: Any, agg_path: List[str], cond: Optional[Cond]) -> List[Any]:
    """
    Extracts values for an aggregate from a row.
    If agg_path traverses a list of objects, only elements satisfying
    element-level conditions in cond are accumulated.
    """
    # Check if agg_path starts with a list column
    top_key = agg_path[0]
    if isinstance(row, dict) and isinstance(row.get(top_key), list):
        # List projection
        items = row[top_key]
        sub_path = agg_path[1:]
        res = []
        for item in items:
            # If cond applies to this item, test item-level conditions
            item_matches = True
            if cond:
                try:
                    # Test if item satisfies cond directly
                    item_matches = _eval_cond(cond, {top_key: [item]})
                except EvalError:
                    # Condition references fields outside this item
                    item_matches = True
            if item_matches:
                res.extend(_get_path_values(item, sub_path))
        return res
    return _get_path_values(row, agg_path)


MAX_DATASET_ROWS = 1_000_000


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

find_id_column = _find_id_column


_EXACT = decimal.Context(prec=60)


def _as_written(x: Any) -> decimal.Decimal:
    """A number as the decimal it prints as: 0.1 is 0.1, and 1e308 is 10**308 (not the float's binary value)."""
    return decimal.Decimal(x) if isinstance(x, int) else decimal.Decimal(repr(x))


def _plain(d: decimal.Decimal) -> str:
    """A finite Decimal in plain digits, without exponent or trailing zeros: 2E+2 -> "200", 0.30 -> "0.3"."""
    text = format(d, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _exact_sum(values: List[Any]) -> Any:
    """Sum without floating-point drift. Ints add as Python ints (exact); otherwise each value adds as the decimal it
    prints as, so 0.1 + 0.2 is 0.3. The result is a float when a float holds the total exactly, else an int for a
    whole total, else its decimal digits as a string (for example "10000000000000000.5"), as in the other SDKs."""
    if all(isinstance(v, int) for v in values):
        return sum(values)
    total = sum((_as_written(v) for v in values), decimal.Decimal(0))
    f = float(total)
    if math.isfinite(f) and decimal.Decimal(repr(f)) == total:
        return f  # a float total stays a float (1.5 + 2.5 is 4.0)
    if total == total.to_integral_value():
        return int(total)  # a whole total too large for a float to hold exactly
    return _plain(total)


def _exact_avg(values: List[Any]) -> float:
    """The mean from the exact total, rounded once."""
    total = sum((_as_written(v) for v in values), decimal.Decimal(0))
    return float(_EXACT.divide(total, decimal.Decimal(len(values))))


def _success_res(value: Any, matched_rows: int, row_refs: List[Any], row_refs_capped: bool) -> Dict[str, Any]:
    return {
        "ok": True,
        "value": value,
        "matched_rows": matched_rows,
        "row_refs": row_refs,
        "row_refs_capped": row_refs_capped,
        "error": None
    }


def _fail_res(error: str) -> Dict[str, Any]:
    return {
        "ok": False,
        "value": None,
        "matched_rows": 0,
        "row_refs": [],
        "row_refs_capped": False,
        "error": error
    }


ROW_REFS_CAP = 1000


def run_compute(expr: str, data: Any, with_refs: bool = False) -> Dict[str, Any]:
    """
    Safely parses and evaluates a query expression over data.
    Returns: {"ok": bool, "value": number | None, "matched_rows": int, "row_refs": list, "row_refs_capped": bool, "error": str | None}

    ``row_refs`` (the ID, or else the index, of up to 1,000 rows that passed the filter) is filled only when
    ``with_refs`` is true: finding the ID column costs a pass over the data, so plain compute skips it.
    """
    if not isinstance(data, list):
        if isinstance(data, dict):
            data = [data]
        else:
            return _fail_res("Data must be a list of records")

    if len(data) > MAX_DATASET_ROWS:
        return _fail_res("Dataset exceeds maximum limit of 1,000,000 rows")

    if not isinstance(expr, str) or len(expr) > 2000:
        return _fail_res("Expression too long")

    try:
        query = parse_expression(expr)
    except ParseError as e:
        err_msg = str(e)
        if err_msg in ("Expression too long", "Expression nested too deeply"):
            return _fail_res(err_msg)
        return _fail_res(f"Parse error: {err_msg}")
    except Exception as e:
        return _fail_res(f"Parse error: {str(e)}")

    _resolve_query(query, data)

    return _evaluate(query, data, with_refs)


def _evaluate(query: Query, data: List[Any], with_refs: bool = False) -> Dict[str, Any]:
    if isinstance(query.agg, Ratio):
        return _evaluate_ratio(query.agg, data, with_refs)
    try:
        agg_name = query.agg.name

        # Empty data handling
        if not data:
            if agg_name in ("count", "count_distinct", "sum"):
                return _success_res(0, 0, [], False)
            if agg_name in ("avg", "min", "max", "median"):
                return _success_res(None, 0, [], False)
            if agg_name == "group_by":
                g = query.agg
                many = g.rank_all or g.having is not None or (g.limit or 1) > 1
                return _success_res([] if many else None, 0, [], False)

        # Validate all referenced paths against dataset
        paths_to_validate = []
        if isinstance(query.agg, GroupBy):
            paths_to_validate.append(query.agg.group_path)
            if query.agg.agg.path:
                paths_to_validate.append(query.agg.agg.path)
        else:
            if query.agg.path:
                paths_to_validate.append(query.agg.path)
        if query.cond:
            paths_to_validate.extend(_get_cond_paths(query.cond))
        for p in paths_to_validate:
            _validate_path(p, data)

        # Filter matching rows and collect row identifiers
        if query.cond is None:
            matching_rows = data
        else:
            matching_rows = [row for row in data if _eval_cond(query.cond, row)]
        matched_rows = len(matching_rows)
        row_refs: List[Any] = []
        if with_refs:
            id_col = _find_id_column(data)
            for idx, row in enumerate(data):
                if len(row_refs) >= ROW_REFS_CAP:
                    break
                if query.cond is None or _eval_cond(query.cond, row):
                    row_refs.append(row[id_col] if id_col is not None and isinstance(row, dict) and id_col in row else idx)
        row_refs_capped = with_refs and matched_rows > ROW_REFS_CAP

        if agg_name == "count":
            return _success_res(matched_rows, matched_rows, row_refs, row_refs_capped)

        if agg_name == "count_distinct":
            agg_path = query.agg.path
            if not agg_path:
                return _fail_res("count distinct requires column path")
            unique_vals = set()
            for r in matching_rows:
                vals = _collect_aggregate_values(r, agg_path, query.cond)
                for v in vals:
                    if v is not None:
                        if isinstance(v, float) and v.is_integer():
                            v = int(v)
                        unique_vals.add((type(v), v))
            return _success_res(len(unique_vals), matched_rows, row_refs, row_refs_capped)

        if isinstance(query.agg, GroupBy):
            groups: Dict[Any, List[Any]] = {}
            for r in matching_rows:
                g_vals = _get_path_values(r, query.agg.group_path)
                for g_val in g_vals:
                    if g_val is not None:
                        if g_val not in groups:
                            groups[g_val] = []
                        groups[g_val].append(r)

            if not groups:
                return _success_res(None, matched_rows, row_refs, row_refs_capped)

            sub_agg_name = query.agg.agg.name
            sub_agg_path = query.agg.agg.path
            group_scores = []

            for g_idx, (g_key, g_rows) in enumerate(groups.items()):
                if sub_agg_name == "count":
                    score = float(len(g_rows))
                else:
                    vals = []
                    for r in g_rows:
                        row_vals = _collect_aggregate_values(r, sub_agg_path, query.cond)
                        for v in row_vals:
                            if v is not None:
                                if not isinstance(v, (int, float)) or isinstance(v, bool):
                                    return _fail_res(f"Non-numeric value in {sub_agg_name}: {v}")
                                vals.append(v)
                    # Groups rank by their exact totals, rounded once (the built-in sum() of floats is only
                    # compensated from Python 3.12, so 1e14 + 0.001 - 1e14 could lose to 0.0005 before it)
                    finite = all(math.isfinite(x) for x in vals)
                    if not vals:
                        score = 0.0 if sub_agg_name == "sum" else None
                    elif sub_agg_name == "sum":
                        score = float(_exact_sum(vals)) if finite else math.fsum(vals)
                    elif sub_agg_name == "avg":
                        score = _exact_avg(vals) if finite else math.fsum(vals) / len(vals)

                if score is not None:
                    group_scores.append((score, g_idx, g_key))

            g = query.agg
            if g.having is not None:
                op, bound = g.having
                keys = [k for (score, _i, k) in group_scores if _compare_values(score, op, bound)]
                return _success_res(keys, matched_rows, row_refs, row_refs_capped)
            if g.rank_all:
                ordered = sorted(group_scores, key=lambda item: (-item[0], item[1]))
                return _success_res([k for (_s, _i, k) in ordered], matched_rows, row_refs, row_refs_capped)
            if g.limit and g.limit > 1:
                sign = -1 if g.order == "top" else 1
                ordered = sorted(group_scores, key=lambda item: (sign * item[0], item[1]))
                if len(ordered) > g.limit and ordered[g.limit - 1][0] == ordered[g.limit][0]:
                    tied = [str(k) for (sc, _i, k) in ordered if sc == ordered[g.limit - 1][0]]
                    return _fail_res(f"Tie at position {g.limit} between groups: {', '.join(tied)}")
                return _success_res([k for (_s, _i, k) in ordered[: g.limit]], matched_rows, row_refs, row_refs_capped)

            if not group_scores:
                return _success_res(None, matched_rows, row_refs, row_refs_capped)

            if query.agg.order == "top":
                group_scores.sort(key=lambda item: -item[0])
            else:
                group_scores.sort(key=lambda item: item[0])

            winning_score = group_scores[0][0]
            tied = [item for item in group_scores if item[0] == winning_score]
            if len(tied) > 1:
                tied_sorted = sorted(tied, key=lambda item: item[1])
                tied_keys_str = ", ".join(str(item[2]) for item in tied_sorted)
                return _fail_res(f"Tie between groups: {tied_keys_str}")

            return _success_res(group_scores[0][2], matched_rows, row_refs, row_refs_capped)

        # Gather values for numeric aggregates
        agg_path = query.agg.path
        if not agg_path:
            return _fail_res(f"Aggregate '{agg_name}' requires path")

        values = []
        for r in matching_rows:
            vals = _collect_aggregate_values(r, agg_path, query.cond)
            for v in vals:
                if v is not None:
                    if isinstance(v, str) and agg_name in ("min", "max"):
                        values.append(v)   # text and ISO timestamps compare as text
                        continue
                    if not isinstance(v, (int, float)) or isinstance(v, bool):
                        return _fail_res(f"Non-numeric value in {agg_name}: {v}")
                    values.append(v)
        if values and agg_name in ("min", "max"):
            n_text = sum(isinstance(v, str) for v in values)
            if 0 < n_text < len(values):
                return _fail_res(f"Mixed text and numbers in {agg_name}")

        if any(isinstance(v, float) and not math.isfinite(v) for v in values):
            return _fail_res(f"Value out of range in {agg_name}: a value is not a finite number")
        if agg_name == "sum":
            res = _exact_sum(values) if values else 0
            return _success_res(res, matched_rows, row_refs, row_refs_capped)
        if agg_name == "avg":
            if not values:
                return _success_res(None, matched_rows, row_refs, row_refs_capped)
            avg = _exact_avg(values)
            if not math.isfinite(avg):
                return _fail_res("Value out of range in avg: the result is not a finite number")
            return _success_res(avg, matched_rows, row_refs, row_refs_capped)
        if agg_name == "min":
            if not values:
                return _success_res(None, matched_rows, row_refs, row_refs_capped)
            return _success_res(min(values), matched_rows, row_refs, row_refs_capped)
        if agg_name == "max":
            if not values:
                return _success_res(None, matched_rows, row_refs, row_refs_capped)
            return _success_res(max(values), matched_rows, row_refs, row_refs_capped)
        if agg_name == "median":
            if not values:
                return _success_res(None, matched_rows, row_refs, row_refs_capped)
            ordered = sorted(values)
            mid = len(ordered) // 2
            med = ordered[mid] if len(ordered) % 2 else ordered[mid - 1] / 2 + ordered[mid] / 2
            return _success_res(med, matched_rows, row_refs, row_refs_capped)

        return _fail_res(f"Unknown aggregate {agg_name}")

    except EvalError as e:
        return _fail_res(str(e))
    except Exception as e:
        return _fail_res(f"Evaluation error: {str(e)}")


def _evaluate_ratio(r: Ratio, data: List[Any], with_refs: bool = False) -> Dict[str, Any]:
    if r.den is None and getattr(r.num.agg, "name", None) != "count":
        # percent(A) divides by the row count, which only makes sense when A counts rows
        return _fail_res(f"{r.name} of {r.num.agg} needs a denominator, for example {r.name}({r.num}, {r.num.agg})")
    num = _evaluate(r.num, data, with_refs)
    if not num.get("ok"):
        return num
    if r.den is not None:
        den = _evaluate(r.den, data)
        if not den.get("ok"):
            return den
        den_value = den.get("value")
    else:
        den_value = len(data)
    num_value = num.get("value")
    for v in (num_value, den_value):
        if v is None or not isinstance(v, (int, float)) or isinstance(v, bool):
            return _fail_res(f"{r.name} needs numeric parts, got {v!r}")
    if den_value == 0:
        return _fail_res(f"{r.name}: the denominator is 0")
    value = num_value / den_value
    return _success_res(
        value * 100 if r.percent else value,
        num.get("matched_rows", 0),
        num.get("row_refs", []),
        num.get("row_refs_capped", False)
    )


# ---------------------------------------------------------------------------
# Independent check
#
# A second, deliberately simple evaluator. It shares only the parser with run_compute: conditions and
# aggregates are recomputed with plain loops over plain top-level fields. Anything it cannot recompute
# exactly (nested paths, list fields, group-by, values of mixed types) is "not checked", never "passed".
# ---------------------------------------------------------------------------

_NUM = (int, float)


def _is_num(v: Any) -> bool:
    return isinstance(v, _NUM) and not isinstance(v, bool)


class _NotCheckable(Exception):
    pass


def _flat(row: Any, path: List[str]) -> Any:
    if len(path) != 1 or not isinstance(row, dict):
        raise _NotCheckable("nested path")
    v = row.get(path[0])
    if isinstance(v, (list, dict)):
        raise _NotCheckable("list or object field")
    return v


def _same_kind(a: Any, b: Any) -> bool:
    return (_is_num(a) and _is_num(b)) or type(a) is type(b)


def _holds(c: Cond, row: Any) -> bool:
    if isinstance(c, And):
        return _holds(c.left, row) and _holds(c.right, row)
    if isinstance(c, Or):
        return _holds(c.left, row) or _holds(c.right, row)
    if isinstance(c, Not):
        return not _holds(c.inner, row)
    if isinstance(c, IsNull):
        return _flat(row, c.path) is None
    if isinstance(c, IsNotNull):
        return _flat(row, c.path) is not None
    if isinstance(c, IsMissing):
        if len(c.path) != 1 or not isinstance(row, dict):
            raise _NotCheckable("nested path")
        return c.path[0] not in row
    if isinstance(c, IsPresent):
        if len(c.path) != 1 or not isinstance(row, dict):
            raise _NotCheckable("nested path")
        return c.path[0] in row
    if isinstance(c, In):
        v = _flat(row, c.path)
        if v is None:
            return False
        for t in c.values:
            if t is not None and not _same_kind(v, t):
                raise _NotCheckable("mixed types")
            if v == t:
                return True
        return False
    if isinstance(c, Compare):
        v, t = _flat(row, c.path), c.value
        if v is None or t is None:
            if c.op == "=":
                return v is None and t is None
            if c.op == "!=":
                return not (v is None and t is None)
            return False
        if not _same_kind(v, t) or (isinstance(v, bool) and c.op not in ("=", "!=")):
            raise _NotCheckable("mixed types")
        return {"=": v == t, "!=": v != t, "<": v < t, "<=": v <= t, ">": v > t, ">=": v >= t}[c.op]
    raise _NotCheckable(type(c).__name__)


def _recompute(q: Query, data: List[Any]) -> Any:
    agg = q.agg
    if isinstance(agg, Ratio):
        num = _recompute(agg.num, data)
        den = _recompute(agg.den, data) if agg.den is not None else len(data)
        if not _is_num(num) or not _is_num(den) or den == 0:
            raise _NotCheckable("ratio part is not a number")
        return num / den * (100 if agg.percent else 1)
    if isinstance(agg, GroupBy) or not isinstance(agg, Agg):
        raise _NotCheckable("group-by")
    rows = [r for r in data if q.cond is None or _holds(q.cond, r)]
    if agg.name == "count":
        return len(rows)
    values = [_flat(r, agg.path) for r in rows]
    values = [v for v in values if v is not None]
    if agg.name == "count_distinct":
        if any(isinstance(v, bool) for v in values) and any(_is_num(v) for v in values):
            raise _NotCheckable("mixed types")
        return len({(("n", float(v)) if _is_num(v) else (type(v).__name__, v)) for v in values})
    if agg.name in ("min", "max") and values and all(isinstance(v, str) for v in values):
        return min(values) if agg.name == "min" else max(values)
    if any(not _is_num(v) for v in values):
        raise _NotCheckable("non-numeric values")
    if any(isinstance(v, float) and not math.isfinite(v) for v in values):
        raise _NotCheckable("value out of range")
    if agg.name == "sum":
        # whole numbers are recounted exactly (a float whole number as the integer it prints as), so a total past
        # 2**53 cannot agree with a rounded one
        if all(isinstance(v, int) or v.is_integer() for v in values):
            return sum(v if isinstance(v, int) else int(decimal.Decimal(repr(v))) for v in values)
        return math.fsum(values)
    if not values:
        return None
    if agg.name == "avg":
        return math.fsum(v / len(values) for v in values)  # divide first: no overflow
    if agg.name == "min":
        return min(values)
    if agg.name == "max":
        return max(values)
    if agg.name == "median":
        s, m = sorted(values), len(values) // 2
        return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2
    raise _NotCheckable(agg.name)


_WHOLE = re.compile(r"-?\d+")
_DECIMAL = re.compile(r"-?\d+(\.\d+)?")


def _close(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, str) or isinstance(b, str):
        # an exact total given as digits against a number: whole numbers must match exactly, decimals within tolerance
        text, num = (a, b) if isinstance(a, str) else (b, a)
        if _WHOLE.fullmatch(text):
            return (isinstance(num, int) or (isinstance(num, float) and num.is_integer())) and int(num) == int(text)
        if not _DECIMAL.fullmatch(text):
            return False
        a, b = float(text), num
    if isinstance(a, int) and isinstance(b, int):
        return a == b  # whole numbers: exact, so a rounded total is a mismatch
    if isinstance(a, int) != isinstance(b, int) and (abs(a) > 2**53 or abs(b) > 2**53):
        x, y = (a, b) if isinstance(a, int) else (b, a)
        return isinstance(y, float) and y.is_integer() and x == int(y)
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def verify_result(expr: str, data: Any, value: Any) -> str:
    """Recomputes ``expr`` over ``data`` independently of run_compute.

    Returns "passed", "mismatch: ..." or "not checked: <reason>" (for queries outside the simple
    evaluator: nested paths, list fields, group-by, mixed types)."""
    try:
        rows = data if isinstance(data, list) else [data] if isinstance(data, dict) else None
        if rows is None:
            return "not checked: data is not a list of records"
        q = parse_expression(expr)
        _resolve_query(q, rows)
        expected = _recompute(q, rows)
    except _NotCheckable as e:
        return f"not checked: {e}"
    except Exception as e:  # the check must never break ask()
        return f"not checked: {type(e).__name__}"
    if isinstance(value, bool) or (value is not None and not _is_num(value) and not isinstance(value, str)):
        return "not checked: non-numeric result"
    return "passed" if _close(value, expected) else f"mismatch: compute={value!r}, recount={expected!r}"


# ---------------------------------------------------------------------------
# Schema Card Generator
# ---------------------------------------------------------------------------

_ISO_TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$")


def generate_schema_card(data: Any) -> str:
    """Generates byte-identical schema card for tabular data."""
    if not isinstance(data, list) or not data:
        return "Table: 0 rows\nColumns:"

    n_rows = len(data)
    lines = [f"Table: {n_rows} rows", "Columns:"]

    def explore(obj: Any, prefix: str = "") -> List[str]:
        paths = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                p = f"{prefix}.{k}" if prefix else k
                if isinstance(v, dict):
                    paths.extend(explore(v, p))
                elif isinstance(v, list):
                    list_col = f"{p}[]"
                    paths.append(list_col)
                    if v and isinstance(v[0], dict):
                        paths.extend(explore(v[0], list_col))
                else:
                    paths.append(p)
        return paths

    cols = []
    seen = set()
    # Check first 50 rows to discover columns
    for r in data[:50]:
        for p in explore(r):
            if p not in seen:
                seen.add(p)
                cols.append(p)

    def get_single(r: Any, parts: List[str]) -> Any:
        if r is None or not parts:
            return r
        curr = parts[0]
        if curr.endswith("[]"):
            curr = curr[:-2]
        if isinstance(r, dict):
            return get_single(r.get(curr), parts[1:])
        return None

    def get_values(r: Any, parts: List[str]) -> List[Any]:
        if r is None or not parts:
            return []
        curr = parts[0]
        rest = parts[1:]
        if curr.endswith("[]"):
            base = curr[:-2]
            if isinstance(r, dict):
                v = r.get(base)
                if isinstance(v, list):
                    res = []
                    for item in v:
                        res.extend(get_values(item, rest) if rest else [item])
                    return res
            return []
        else:
            if isinstance(r, dict):
                val = r.get(curr)
                if not rest:
                    return [val] if val is not None else []
                return get_values(val, rest)
            return []

    for col in cols:
        missing_count = 0
        if col.endswith("[]"):
            base_parts = col[:-2].split(".")
            lens = []
            null_count = 0
            for r in data:
                v = get_single(r, base_parts)
                if v is None:
                    null_count += 1
                elif isinstance(v, list):
                    lens.append(len(v))
                else:
                    null_count += 1
            min_l = min(lens) if lens else 0
            max_l = max(lens) if lens else 0
            type_str = f"list of {min_l}..{max_l}"
            if null_count > 0:
                type_str += f", nulls: {null_count}"
            lines.append(f"- {col} ({type_str})")
            continue

        parts = col.split(".")
        vals = []
        for r in data:
            vals.extend(get_values(r, parts))

        # Check null count across top-level rows or list elements
        if "[]" in col:
            idx = col.index("[]")
            list_parts = col[:idx].split(".")
            sub_parts = col[idx + 3:].split(".") if idx + 3 < len(col) else []

            null_count = 0
            for r in data:
                curr_objs = [r]
                for p in list_parts:
                    next_objs = []
                    for obj in curr_objs:
                        if isinstance(obj, dict) and p in obj:
                            next_objs.append(obj[p])
                    curr_objs = next_objs
                for obj in curr_objs:
                    if isinstance(obj, list):
                        for item in obj:
                            item_vals = get_values(item, sub_parts)
                            if not item_vals or any(v is None for v in item_vals):
                                null_count += 1
        else:
            null_count = 0
            missing_count = 0
            for r in data:
                if not any(_field_present(r, parts)):
                    missing_count += 1   # the field is not there at all
                    continue
                row_vals = get_values(r, parts)
                if not row_vals or any(v is None for v in row_vals):
                    null_count += 1

        non_null_vals = [v for v in vals if v is not None]
        if not non_null_vals:
            col_type = "null"
            desc = "null [all null]"
        elif all(isinstance(v, bool) for v in non_null_vals):
            col_type = "boolean"
            distinct = sorted(list(set(non_null_vals)))
            desc = "[" + ", ".join("true" if v else "false" for v in distinct) + "]"
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null_vals):
            col_type = "number"
            min_v = min(non_null_vals)
            max_v = max(non_null_vals)
            def _fmt(n: Any) -> str:
                if isinstance(n, (int, float)):
                    if n == int(n):
                        return str(int(n))
                return str(n)
            seen_ex = set()
            examples = []
            for v in non_null_vals:
                fmt_v = _fmt(v)
                if fmt_v not in seen_ex:
                    seen_ex.add(fmt_v)
                    examples.append(fmt_v)
                    if len(examples) == 3:
                        break
            desc = f"{_fmt(min_v)}..{_fmt(max_v)} [e.g. {', '.join(examples)}]"
        else:
            col_type = "string"
            seen_ex = set()
            distinct = []
            for v in non_null_vals:
                s = str(v)
                if s not in seen_ex:
                    seen_ex.add(s)
                    distinct.append(s)
            if len(distinct) <= 30:
                sorted_d = sorted(distinct)
                desc = json.dumps(sorted_d)
            elif all(_ISO_TS.match(v) for v in distinct):
                desc = f"{len(distinct)} timestamps, {min(distinct)}..{max(distinct)}"
            else:
                examples = [json.dumps(s) for s in distinct[:3]]
                desc = f"{len(distinct)} values [e.g. {', '.join(examples)}]"

        type_desc = col_type
        if null_count > 0:
            type_desc += f", nulls: {null_count}"
        if "[]" not in col and missing_count > 0:
            type_desc += f", missing: {missing_count}"
        lines.append(f"- {col} ({type_desc}): {desc}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Prompt Formatter & Answer Parser
# ---------------------------------------------------------------------------

_ANSWER_FORMAT = re.compile(r"\s*(?:Respond|Reply|Answer) (?:with )?only[^.?!]*[.?!]?\s*$", re.IGNORECASE)


def _question_for_compute(question: Optional[str]) -> str:
    """The question without a trailing answer-format sentence ("Respond with only the number."):
    the compute prompt asks for an expression, and models obey the last instruction they read."""
    q = question.strip() if question else ""
    stripped = _ANSWER_FORMAT.sub("", q).strip()
    return stripped or q


def format_compute_prompt(question: str, data: Any, view: str = "schema") -> str:
    """
    Builds an LLM prompt for compute mode.
    view: 'schema' (default, schema card) or 'full' (full JDogo AUTO data block).
    """
    q_str = _question_for_compute(question)
    if view == "schema":
        card = generate_schema_card(data)
        return (
            f"{COMPUTE_INSTRUCTION}\n\n"
            f"Schema:\n{card}\n\n"
            f"Question: {q_str}"
        )
    elif view == "full":
        from ._ai import format_query_prompt
        # Full view uses the standard format prompt with instruction
        full_data_prompt = format_query_prompt("", data, mode="auto")
        # Strip trailing "Question: " if empty
        data_block = full_data_prompt.split("\n\nQuestion:")[0].strip()
        return (
            f"{COMPUTE_INSTRUCTION}\n\n"
            f"{data_block}\n\n"
            f"Question: {q_str}"
        )
    raise ValueError(f"Unknown view: {view}. Expected 'schema' or 'full'.")


def format_routing_prompt(question: str, data: Any) -> str:
    """
    Builds the standardized routing prompt with schema card.
    Matches the exact prompt tested in E7.
    """
    q_str = _question_for_compute(question)
    card = generate_schema_card(data)
    return f"{COMPUTE_ROUTING_INSTRUCTION}\n\n{card}\n\nQuestion: {q_str}"


def parse_compute_answer(text: Optional[str]) -> Optional[str]:
    """
    Extracts a compute query expression from model reply text.
    Accepts only if one whole line parses completely, after stripping
    code fences, leading label ('Expression:', 'Query:', 'Answer:'),
    surrounding backticks, and trailing period.
    Returns None if text contains NEED_ROWS or if no valid expression can be parsed.
    """
    if not text:
        return None

    if is_need_rows(text):
        return None

    cleaned = text.strip()

    # 1. Strip markdown code fences if present
    fence_m = re.search(r"```(?:[a-zA-Z0-9_]*\n)?(.*?)```", cleaned, re.DOTALL)
    if fence_m:
        cleaned = fence_m.group(1).strip()

    # 2. Check line by line
    for line in cleaned.splitlines():
        line = line.strip()
        if not line:
            continue
        # Strip leading label like "Expression:", "Query:", "Answer:", or "Compute:"
        line = re.sub(r"(?i)^(?:expression|query|answer|compute)\s*:\s*", "", line).strip()
        # Strip surrounding backticks if present
        if line.startswith("`") and line.endswith("`") and len(line) >= 2:
            line = line[1:-1].strip()
        # Strip trailing period if present
        if line.endswith("."):
            line = line[:-1].strip()
        if line.startswith("`") and line.endswith("`") and len(line) >= 2:
            line = line[1:-1].strip()

        if not line:
            continue

        try:
            parse_expression(line)
            return line
        except ParseError:
            pass

    return None
