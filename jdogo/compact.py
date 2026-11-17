"""
Compact format encoder and decoder for JDogo.
"""

from typing import Any, List, Dict, Union, Optional
import io
import re
from .doc import decode as doc_decode

DEFAULT_MAX_DEPTH = 64
DEFAULT_MAX_COLLECTION_SIZE = 100_000
DEFAULT_MAX_PAYLOAD_BYTES = 50 * 1024 * 1024

def escape_value(val: Any, depth: int = 1, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    if depth > max_depth:
        raise ValueError(f"Maximum recursion depth exceeded: {depth} > {max_depth}")
    if val is None:
        return "~"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, list):
        if not val:
            return "[]"
        items = [escape_value(x, depth + 1, max_depth) for x in val]
        return "[" + ",".join(items) + "]"
    if isinstance(val, dict):
        if not val:
            return "{}"
        items = [f"{k}={escape_value(v, depth + 1, max_depth)}" for k, v in val.items()]
        return "{" + ",".join(items) + "}"
    
    # String escaping
    s = str(val)
    if s == "":
        return '""'
    s = s.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "\\n").replace("\r", "\\r")
    return s

def unescape_value(token: str, depth: int = 1, max_depth: int = DEFAULT_MAX_DEPTH) -> Any:
    if depth > max_depth:
        raise ValueError(f"Maximum recursion depth exceeded: {depth} > {max_depth}")
    if token is None or token == "" or token == "~" or token == "null":
        return None
    if token == '""':
        return ""
    if token == "true":
        return True
    if token == "false":
        return False
    
    # Check if number
    try:
        if "." in token or "e" in token or "E" in token:
            return float(token)
        return int(token)
    except ValueError:
        pass
    
    # Check if array
    if token.startswith("[") and token.endswith("]"):
        inner = token[1:-1].strip()
        if not inner:
            return []
        parts = split_respecting_escapes(inner, ",")
        return [unescape_value(p.strip(), depth + 1, max_depth) for p in parts]
    
    # Check if map
    if token.startswith("{") and token.endswith("}"):
        inner = token[1:-1].strip()
        if not inner:
            return {}
        parts = split_respecting_escapes(inner, ",")
        result = {}
        for p in parts:
            if "=" in p:
                k, v = p.split("=", 1)
                result[k.strip()] = unescape_value(v.strip(), depth + 1, max_depth)
            else:
                result[p.strip()] = None
        return result

    # String unescaping
    out = []
    i = 0
    n = len(token)
    while i < n:
        c = token[i]
        if c == "\\" and i + 1 < n:
            nc = token[i + 1]
            if nc == "\\":
                out.append("\\")
            elif nc == "|":
                out.append("|")
            elif nc == "n":
                out.append("\n")
            elif nc == "r":
                out.append("\r")
            elif nc == ",":
                out.append(",")
            else:
                out.append(nc)
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)

def split_respecting_escapes(s: str, delim: str) -> List[str]:
    parts = []
    current = []
    escaped = False
    in_bracket = 0
    in_brace = 0
    
    for c in s:
        if escaped:
            current.append(c)
            escaped = False
            continue
        if c == "\\":
            current.append(c)
            escaped = True
            continue
        if c == "[":
            in_bracket += 1
        elif c == "]":
            in_bracket = max(0, in_bracket - 1)
        elif c == "{":
            in_brace += 1
        elif c == "}":
            in_brace = max(0, in_brace - 1)
        
        if c == delim and in_bracket == 0 and in_brace == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(c)
    parts.append("".join(current))
    return parts

def encode(obj: Any) -> str:
    """Encode an object into JDogo Compact format."""
    if obj is None:
        return "null"
    
    if isinstance(obj, list):
        if not obj:
            return "@empty[]"
        
        # Check first non-null
        first = next((x for x in obj if x is not None), None)
        if first is None:
            return f"@nulls[{len(obj)}]"
        
        if not isinstance(first, dict):
            # Scalar list
            items = [escape_value(x) for x in obj]
            return "[" + ",".join(items) + "]"
        
        # Collect distinct field names in stable order
        fields: List[str] = []
        field_set = set()
        for item in obj:
            if isinstance(item, dict):
                for k in item.keys():
                    if k not in field_set:
                        field_set.add(k)
                        fields.append(str(k))
        
        header = "@" + ",".join(fields)
        rows = [header]
        for item in obj:
            if item is None:
                rows.append("null")
            elif isinstance(item, dict):
                row_vals = [escape_value(item.get(k)) for k in fields]
                rows.append("|".join(row_vals))
            else:
                rows.append(escape_value(item))
        return "\n".join(rows)
    
    if isinstance(obj, dict):
        fields = list(str(k) for k in obj.keys())
        header = "@" + ",".join(fields)
        row = "|".join(escape_value(obj.get(k)) for k in fields)
        return header + "\n" + row

    return escape_value(obj)

def decode(
    text: str,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_collection_size: int = DEFAULT_MAX_COLLECTION_SIZE,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES
) -> Any:
    """Decode JDogo Compact text into Python objects."""
    if not text:
        return None
    if len(text.encode("utf-8")) > max_payload_bytes:
        raise ValueError(f"Payload size exceeds maximum allowed bytes: {max_payload_bytes}")
    s = text.strip()
    if s == "null" or s == "~":
        return None
    if s == "@empty[]":
        return []
    if s.startswith("@nulls[") and s.endswith("]"):
        try:
            count = int(s[7:-1])
            if count > max_collection_size:
                raise ValueError(f"Collection size exceeds maximum allowed items: {max_collection_size}")
            return [None] * count
        except ValueError:
            return []
    
    if not s.startswith("@"):
        # Could be scalar array or scalar value
        if s.startswith("[") and s.endswith("]"):
            inner = s[1:-1].strip()
            if not inner:
                return []
            parts = split_respecting_escapes(inner, ",")
            if len(parts) > max_collection_size:
                raise ValueError(f"Collection size exceeds maximum allowed items: {max_collection_size}")
            return [unescape_value(p.strip(), 1, max_depth) for p in parts]
        return unescape_value(s, 1, max_depth)
    
    lines = [line for line in s.splitlines() if line]
    if not lines:
        return None

    # Check if JDogo 2.0 DocCodec format (e.g. no pipe delimiter in rows)
    is_pipe_delimited = len(lines) > 1 and any("|" in line for line in lines[1:])
    if not is_pipe_delimited:
        try:
            return doc_decode(s, max_depth, max_collection_size)
        except Exception:
            pass

    header_line = lines[0]
    if not header_line.startswith("@"):
        return unescape_value(s, 1, max_depth)
    
    header_fields = [f.strip() for f in split_respecting_escapes(header_line[1:], ",")]
    
    rows = lines[1:]
    if len(rows) > max_collection_size:
        raise ValueError(f"Collection size exceeds maximum allowed rows: {max_collection_size}")
    if len(rows) == 1 and not lines[0].startswith("@@"):
        # Single object or 1-element list?
        # If input was single object, decode as dict. If decoded in array context, caller knows.
        # Following Java compact codec conventions:
        pass
    
    result = []
    for line in rows:
        if line == "null":
            result.append(None)
            continue
        vals = split_respecting_escapes(line, "|")
        item = {}
        for i, k in enumerate(header_fields):
            v_str = vals[i] if i < len(vals) else "~"
            item[k] = unescape_value(v_str)
        result.append(item)
    
    # If there was only 1 row and it's a single object representation, return dict if len == 1,
    # or return list if multiple. Let's return list if len > 1, or dict if single row.
    # To differentiate collection vs single object: if len(result) == 1:
    # Actually, in Java CompactFormatCodec, collection with 1 element produces 1 row.
    # But usually when decoding without a target class, returning list of dicts when header present,
    # or if single row return list or dict? Let's check:
    return result if len(result) > 1 or (len(result) == 1 and s.endswith("\n")) else (result[0] if len(result) == 1 else [])
