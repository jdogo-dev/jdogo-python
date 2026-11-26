"""
Typed format encoder and decoder for JDogo.
"""

from typing import Any, List, Dict, Optional
from .compact import (
    escape_value,
    unescape_value,
    split_respecting_escapes,
    DEFAULT_MAX_PAYLOAD_BYTES,
    DEFAULT_MAX_COLLECTION_SIZE
)

MAGIC_HEADER = "!JDOGO/2 @mode TYPED"

def infer_type(val: Any) -> str:
    if val is None:
        return "any"
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int32" if -2147483648 <= val <= 2147483647 else "int64"
    if isinstance(val, float):
        return "double"
    if isinstance(val, str):
        return "string"
    if isinstance(val, list):
        return "list"
    if isinstance(val, dict):
        return "map"
    return "string"

DOC_MARKER = "!JDOGO/2 @doc\n"


def encode(obj: Any) -> str:
    """Typed JDogo, as the Java SDK writes it: the '!JDOGO/2 @doc' line, then the JDogo document
    (jdogo.doc.encode), which keeps every JSON type exactly. Java, Python and TypeScript read it."""
    if obj is None:
        return "!JDOGO/2 @mode TYPED\nnull"  # as Java writes null
    from .doc import encode as doc_encode
    return DOC_MARKER + doc_encode(obj)


def _encode_v1(obj: Any) -> str:
    """The older typed layout ('@mode TYPED', '|'-separated rows). Kept for reference; it lost values
    such as strings containing '|' or ',' and empty objects, and Java does not read it."""
    """Encode an object into JDogo Typed format with explicit schema header."""
    if obj is None:
        return f"{MAGIC_HEADER}\nnull"

    if isinstance(obj, list):
        if not obj:
            return f"{MAGIC_HEADER} @list empty\n"
        
        first = next((x for x in obj if x is not None), None)
        if first is None:
            return f"{MAGIC_HEADER} @list nulls count={len(obj)}\n"
        
        if not isinstance(first, dict):
            # Scalar list
            t = infer_type(first)
            items = [escape_value(x) for x in obj]
            return f"{MAGIC_HEADER} @type list<{t}>\n[" + ",".join(items) + "]"
        
        # Collect distinct field names and types
        fields: Dict[str, str] = {}
        for item in obj:
            if isinstance(item, dict):
                for k, v in item.items():
                    if k not in fields or fields[k] == "any":
                        fields[str(k)] = infer_type(v)
        
        field_specs = [f"{k}:{t}" for k, t in fields.items()]
        header = f"{MAGIC_HEADER}\n@fields " + ",".join(field_specs)
        rows = [header]
        for item in obj:
            if item is None:
                rows.append("null")
            elif isinstance(item, dict):
                row_vals = [escape_value(item.get(k)) for k in fields.keys()]
                rows.append("|".join(row_vals))
            else:
                rows.append(escape_value(item))
        return "\n".join(rows)

    if isinstance(obj, dict):
        field_specs = [f"{k}:{infer_type(v)}" for k, v in obj.items()]
        header = f"{MAGIC_HEADER}\n@fields " + ",".join(field_specs)
        row = "|".join(escape_value(v) for v in obj.values())
        return header + "\n" + row

    t = infer_type(obj)
    return f"{MAGIC_HEADER} @type {t}\n" + escape_value(obj)

def decode(text: str, max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES, max_collection_size: int = DEFAULT_MAX_COLLECTION_SIZE) -> Any:
    """Decode typed JDogo: the '!JDOGO/2 @doc' form every SDK writes, or the older '@mode TYPED' layout."""
    if not text:
        return None
    if len(text.encode("utf-8")) > max_payload_bytes:
        raise ValueError(f"Payload size exceeds maximum allowed limit of {max_payload_bytes} bytes")
    for marker in (DOC_MARKER, "!JDOGO/2 @doc\r\n"):
        if text.startswith(marker):
            from .doc import decode as doc_decode
            return doc_decode(text[len(marker):], max_collection=max_collection_size)
    s = text.strip()
    if s.startswith(MAGIC_HEADER):
        s = s[len(MAGIC_HEADER):].strip()
    
    if s == "null" or s == "~":
        return None
    if s.startswith("@list empty"):
        return []
    if s.startswith("@list nulls"):
        match = s.split("count=")
        if len(match) > 1:
            try:
                count = int(match[1].split()[0])
                if count > max_collection_size:
                    raise ValueError(f"Collection size {count} exceeds maximum allowed limit of {max_collection_size}")
                return [None] * count
            except ValueError as e:
                if "exceeds" in str(e):
                    raise
                return []
        return []

    lines = [line for line in s.splitlines() if line]
    if not lines:
        return None
    
    # Check if type declaration on scalar or array
    if lines[0].startswith("@type "):
        rest = "\n".join(lines[1:]).strip()
        if rest.startswith("[") and rest.endswith("]"):
            inner = rest[1:-1].strip()
            if not inner:
                return []
            parts = split_respecting_escapes(inner, ",")
            if len(parts) > max_collection_size:
                raise ValueError(f"Collection size {len(parts)} exceeds maximum allowed limit of {max_collection_size}")
            return [unescape_value(p.strip()) for p in parts]
        return unescape_value(rest)

    if not lines[0].startswith("@fields "):
        return unescape_value(s)

    field_line = lines[0][len("@fields "):].strip()
    fields_with_types = [f.strip() for f in split_respecting_escapes(field_line, ",")]
    field_names = [f.split(":")[0].strip() if ":" in f else f for f in fields_with_types]

    rows = lines[1:]
    if len(rows) > max_collection_size:
        raise ValueError(f"Collection size {len(rows)} exceeds maximum allowed limit of {max_collection_size}")
    result = []
    for line in rows:
        if line == "null":
            result.append(None)
            continue
        vals = split_respecting_escapes(line, "|")
        item = {}
        for i, k in enumerate(field_names):
            v_str = vals[i] if i < len(vals) else "~"
            item[k] = unescape_value(v_str)
        result.append(item)

    return result if len(result) > 1 else (result[0] if len(result) == 1 else [])
