"""
JDogo 2.0 Streaming Reader and Writer for Python.

Enables incremental processing of token chunks from LLM completions (SSE)
and streaming emission of tabular datasets row-by-row.
"""

from typing import Any, Dict, Iterator, List, Optional, TextIO
import io
from .doc import decode, encode, Field, Cursor, parse_specs, parse_fields

class JDogoStreamReader:
    """Incremental line-by-line reader for JDogo documents."""

    def __init__(self, stream: TextIO, max_depth: int = 64, max_collection: int = 100_000):
        self.stream = stream
        self.max_depth = max_depth
        self.max_collection = max_collection
        self.header_line: Optional[str] = None
        self.fields: Optional[List[Field]] = None
        self._parsed_header = False

    def _ensure_header(self):
        if self._parsed_header:
            return
        for line in self.stream:
            line = line.strip()
            if line:
                if not line.startswith("@"):
                    raise ValueError(f"Invalid JDogo header: {line}")
                self.header_line = line
                c = Cursor(line, self.max_depth, self.max_collection)
                c.p = 1
                self.fields = parse_specs(c)
                for f in self.fields:
                    f.prev = None
                    f.prev_val = None
                self._parsed_header = True
                break

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        self._ensure_header()
        if not self.fields:
            return
        for line in self.stream:
            line = line.strip()
            if not line:
                continue
            c = Cursor(line, self.max_depth, self.max_collection)
            row: Dict[str, Any] = {}
            parse_fields(c, self.fields, row, [False], False)
            yield row

class JDogoStreamWriter:
    """Incremental row-by-row writer for JDogo documents."""

    def __init__(self, stream: TextIO, auto_flush: bool = False):
        self.stream = stream
        self.auto_flush = auto_flush
        self.field_names: Optional[List[str]] = None
        self.prev_vals: Optional[List[Any]] = None
        self.header_written = False
        self.row_count = 0

    def write_header(self, *names: str):
        if self.header_written:
            raise RuntimeError("Header has already been written")
        self.field_names = list(names)
        self.prev_vals = [None] * len(self.field_names)
        self.stream.write("@" + ",".join(names))
        self.header_written = True
        if self.auto_flush:
            self.stream.flush()

    def write_row(self, row: Dict[str, Any]):
        if not self.header_written:
            self.write_header(*row.keys())
        self.stream.write("\n")
        parts = []
        for i, name in enumerate(self.field_names):
            val = row.get(name)
            if val is None and name not in row:
                parts.append("")
                continue
            if val is None:
                parts.append("~")
                self.prev_vals[i] = None
                continue
            if self.prev_vals[i] is not None and self.prev_vals[i] == val:
                parts.append("^")
                continue
            if isinstance(val, str):
                if any(c in val for c in (',', '[', ']', '{', '}', '"', '\\', ';')) or val in ('~', '^', 'true', 'false'):
                    escaped = val.replace('\\', '\\\\').replace('"', '\\"')
                    parts.append(f'"{escaped}"')
                else:
                    parts.append(val)
            elif isinstance(val, bool):
                parts.append("true" if val else "false")
            elif isinstance(val, (int, float)):
                parts.append(str(val))
            else:
                parts.append(encode(val))
            self.prev_vals[i] = val
        self.stream.write(",".join(parts))
        self.row_count += 1
        if self.auto_flush:
            self.stream.flush()

    def flush(self):
        self.stream.flush()
