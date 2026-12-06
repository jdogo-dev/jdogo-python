"""
JDogo 2.0 Streaming Reader and Writer for Python.

Enables incremental processing of token chunks from LLM completions (SSE)
and streaming emission of tabular datasets row-by-row.
"""

from typing import Any, Dict, Iterator, List, Optional, TextIO
import io
from ._doc import (decode, encode, Field, Cursor, parse_specs, parse_fields, write_key, write_inline,
                  same_value, is_repeat_shorter, DEFAULT_MAX_EXPANSION)
from ._errors import DecodeError, EncodeError, LimitError

_NO_VALUE = object()  # no previous value in this column yet

class JDogoStreamReader:
    """Reads a JDogo table row by row from a text stream, holding one row at a time.

    By default it reads any number of rows (memory stays flat however long the stream is) and holds each
    list in a row to 100,000 items. ``max_collection`` bounds both the rows and the items of one list,
    ``max_depth`` the nesting, and ``max_expansion`` the characters one row may copy from constants,
    dictionaries, prefixes, suffixes and ``^`` cells (spec 2.3.2 rule 8.2). Bad input raises
    ``DecodeError``, a limit ``LimitError``.
    """

    def __init__(self, stream: TextIO, max_depth: int = 64, max_collection: Optional[int] = None,
                 max_expansion: int = DEFAULT_MAX_EXPANSION):
        self.stream = stream
        self.max_depth = max_depth
        self.max_rows = max_collection  # None: any number of rows
        self.max_collection = 100_000 if max_collection is None else max_collection
        self.max_expansion = max_expansion
        self.header_line: Optional[str] = None
        self.fields: Optional[List[Field]] = None
        self._parsed_header = False

    def _ensure_header(self):
        if self._parsed_header:
            return
        for line in self.stream:
            # Only the line ending is removed: spaces at either end are part of keys and values.
            line = line.rstrip("\r\n").lstrip("\ufeff")
            if not line.strip(" \t"):
                continue
            if not line.startswith("@"):
                raise DecodeError(f"Invalid JDogo header: {line[:80]}")
            if line.startswith(("@=", "@{}", "@[]", "@:")):
                raise DecodeError("JDogoStreamReader reads tables ('@' headers) only; use jdogo.decode for this document")
            self.header_line = line
            c = Cursor(line, self.max_depth, self.max_collection)
            c.p = 1
            self.fields = parse_specs(c)
            if not c.eof():
                raise c.err("unexpected text after the header")
            for f in self.fields:
                f.prev = None
                f.prev_val = None
                f.prev_size = 0
            self._parsed_header = True
            break

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        self._ensure_header()
        if not self.fields:
            return
        count = 0
        for line in self.stream:
            line = line.rstrip("\r\n")
            if not line:
                continue  # encoders never write a blank row (they fall back to another form), so this is padding
            count += 1
            if self.max_rows is not None and count > self.max_rows:
                raise LimitError(f"Maximum collection size exceeded: {self.max_rows} rows")
            c = Cursor(line, self.max_depth, self.max_collection, self.max_expansion)
            row: Dict[str, Any] = {}
            parse_fields(c, self.fields, row, [False], False)
            if not c.eof():
                raise c.err("unexpected trailing data in row")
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
        if not names:
            raise EncodeError("a table needs at least one column")
        if len(set(names)) != len(names):
            raise EncodeError("column names must be unique")
        self.field_names = list(names)
        self._names = set(names)
        self.prev_vals = [_NO_VALUE] * len(self.field_names)
        self.stream.write("@" + ",".join(write_key(n) for n in names))
        self.header_written = True
        if self.auto_flush:
            self.stream.flush()

    def write_row(self, row: Dict[str, Any]):
        """Writes one row with the same cell rules as jdogo.encode, so jdogo.decode and every
        JDogoStreamReader read it back exactly. A key that is not a column is an error, not dropped."""
        if not self.header_written:
            self.write_header(*row.keys())
        extra = [k for k in row if k not in self._names]
        if extra:
            raise EncodeError(f"row has keys that are not columns: {extra[:5]}")
        parts = []
        for i, name in enumerate(self.field_names):
            if name not in row:
                parts.append("")  # an empty cell: the key is absent
                continue
            val = row[name]
            prev = self.prev_vals[i]
            if prev is not _NO_VALUE and val is not None and same_value(prev, val) and is_repeat_shorter(val):
                parts.append("^")
                continue
            parts.append(write_inline(val, False, False))
            self.prev_vals[i] = val
        line = ",".join(parts)
        if not line:
            # A one-column row without its key would be a blank line, which readers skip.
            raise EncodeError("a row with none of the columns cannot be written in a one-column table")
        self.stream.write("\n" + line)
        self.row_count += 1
        if self.auto_flush:
            self.stream.flush()

    def flush(self):
        self.stream.flush()
