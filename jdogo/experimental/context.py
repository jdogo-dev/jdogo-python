"""Context sync: versioned snapshots, deltas and signed envelopes.

Send an agent's or service's state once as a snapshot, then only what changed as a delta. The text is
identical to the Java ``jdogo-context-core`` module, checked by ``context_vectors.json``::

    from jdogo.experimental import context

    v1 = context.create_snapshot("acme", "session-42", {"user": "ana", "step": 1})
    delta = context.diff(v1, {"user": "ana", "step": 2, "cart": ["sku-1"]})
    wire = context.encode_envelope(delta, "billing-svc", key)      # signed

    env = context.decode_envelope(wire)
    if not context.verify_signature(env, key):
        raise PermissionError("rejected context")
    v2 = context.apply(v1, context.ContextDelta.from_wire(env.payload))

Rules: values are JDogo inline values; keys and path parts that are not simple names are quoted; the
state hash is SHA-256 over ``key=value;`` sorted by the UTF-8 bytes of the key; reading checks the hash
and the closing ``@end``; IDs match ``[A-Za-z0-9][A-Za-z0-9._@-]{0,127}``.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from .._doc import decode as _doc_decode, write_inline as _write_inline

__all__ = [
    "ContextSnapshot", "ContextDelta", "DeltaMutation", "ContextEnvelope",
    "create_snapshot", "diff", "apply", "resolve",
    "encode_envelope", "decode_envelope", "verify_digest", "verify_signature",
    "sse_event", "encode_value", "decode_value", "split_path", "join_path",
]

_SIMPLE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$-]*\Z")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@-]{0,127}\Z")


# --------------------------------------------------------------------------- text rules

def _check_id(what: str, value: str) -> str:
    if not isinstance(value, str) or not _ID.match(value):
        raise ValueError(f"{what} must be 1-128 letters, digits or . _ @ - (starting with a letter or digit): {value!r}")
    return value


def encode_value(value: Any) -> str:
    """One value as JDogo inline text, readable on its own."""
    return _write_inline(value, False, True)


def decode_value(raw: str) -> Any:
    """Reads one inline value; text that is not valid JDogo (older writers) is kept as a string."""
    try:
        return _doc_decode(raw)
    except ValueError:
        return raw


def _quote(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def _encode_key(key: str) -> str:
    return key if _SIMPLE.match(key) else _quote(key)


def _closing_quote(s: str, i: int) -> int:
    j = i + 1
    while j < len(s):
        if s[j] == "\\":
            j += 2
            continue
        if s[j] == '"':
            return j
        j += 1
    raise ValueError(f"Unclosed quote: {s!r}")


def _decode_key(encoded: str) -> str:
    if not encoded.startswith('"'):
        return encoded
    v = _doc_decode(encoded)
    if not isinstance(v, str):
        raise ValueError(f"Bad quoted key: {encoded!r}")
    return v


def join_path(parts: List[str]) -> str:
    """A written path from its parts: ``["a", "b.c"]`` gives ``a."b.c"``."""
    return ".".join(_encode_key(p) for p in parts)


def split_path(path: str) -> List[str]:
    """The parts of a written path: ``a."b.c".d`` gives ``["a", "b.c", "d"]``."""
    if not path:
        raise ValueError("Empty path")
    parts, i, n = [], 0, len(path)
    while True:
        if path[i] == '"':
            end = _closing_quote(path, i)
            parts.append(_decode_key(path[i:end + 1]))
            i = end + 1
        else:
            dot = path.find(".", i)
            end = n if dot == -1 else dot
            if end == i:
                raise ValueError(f"Bad path: {path!r}")
            parts.append(path[i:end])
            i = end
        if i == n:
            return parts
        if path[i] != "." or i + 1 == n:
            raise ValueError(f"Bad path: {path!r}")
        i += 1


def _split_entry(line: str) -> Tuple[str, str]:
    i = 0
    while i < len(line):
        c = line[i]
        if c == '"':
            i = _closing_quote(line, i)
        elif c == "=":
            if i < 1:
                break
            return line[:i], line[i + 1:]
        i += 1
    raise ValueError(f"Expected key=value: {line!r}")


def _hash(entries: List[Tuple[str, str]]) -> str:
    body = "".join(f"{k}={v};" for k, v in sorted(entries, key=lambda e: e[0].encode("utf-8")))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _legacy_hash(entries: List[Tuple[str, str]]) -> str:
    # Java before 2.1: raw text sorted as UTF-16 strings
    body = "".join(f"{k}={v};" for k, v in sorted(entries, key=lambda e: e[0].encode("utf-16-be")))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _hash_state(state: Dict[str, Any]) -> str:
    return _hash([(_encode_key(k), encode_value(v)) for k, v in state.items()])


def _lines(wire: str) -> List[str]:
    if not wire:
        raise ValueError("Empty context text")
    return [ln[:-1] if ln.endswith("\r") else ln for ln in wire.split("\n")]


def _body(lines: List[str]) -> List[str]:
    for i in range(1, len(lines)):
        if lines[i] == "@end":
            return lines[1:i]
    raise ValueError("Context text is cut short: no @end line")


def _attr(header: str, name: str) -> Optional[str]:
    tokens = header.split(" ")
    for i in range(len(tokens) - 1):
        if tokens[i] == name:
            return tokens[i + 1]
    return None


def _int_attr(header: str, name: str) -> int:
    v = _attr(header, name)
    if v is None:
        raise ValueError(f"Missing {name} in: {header}")
    try:
        return int(v)
    except ValueError:
        raise ValueError(f"Bad {name} in: {header}") from None


# --------------------------------------------------------------------------- snapshots and deltas

@dataclass
class ContextSnapshot:
    context_id: str
    tenant_id: str
    version: int
    timestamp: int
    state: Dict[str, Any]
    state_hash: str = ""

    def __post_init__(self) -> None:
        _check_id("context_id", self.context_id)
        self.tenant_id = _check_id("tenant_id", self.tenant_id) if self.tenant_id is not None else "default"
        self.state = dict(self.state or {})
        if not self.state_hash:
            self.state_hash = _hash_state(self.state)

    def to_wire(self) -> str:
        out = [f"!JDOGO/2 @mode SNAPSHOT @context {self.context_id} @tenant {self.tenant_id} "
               f"@version {self.version} @time {self.timestamp} @hash {self.state_hash}"]
        out += [f"{_encode_key(k)}={encode_value(v)}" for k, v in self.state.items()]
        out.append("@end")
        return "\n".join(out)

    @classmethod
    def from_wire(cls, wire: str) -> "ContextSnapshot":
        lines = _lines(wire)
        header = lines[0]
        if not header.startswith("!JDOGO/2 @mode SNAPSHOT"):
            raise ValueError(f"Not a JDogo SNAPSHOT: {header}")
        entries = [_split_entry(ln) for ln in _body(lines)]
        state = {_decode_key(k): decode_value(v) for k, v in entries}
        declared = _attr(header, "@hash")
        if declared and declared.lower() not in (_hash(entries), _legacy_hash(entries)):
            raise ValueError(f"Snapshot {_attr(header, '@context')} v{_attr(header, '@version')} failed its state hash check")
        return cls(_attr(header, "@context"), _attr(header, "@tenant"), _int_attr(header, "@version"),
                   _int_attr(header, "@time"), state)


@dataclass(frozen=True)
class DeltaMutation:
    op: str          # "set", "add" or "remove"
    path: str        # written form, e.g. nested."k.1".v
    value: Any = None

    def to_wire(self) -> str:
        if self.op == "remove":
            return "-" + self.path
        return ("~" if self.op == "set" else "+") + self.path + "=" + encode_value(self.value)

    @classmethod
    def from_wire(cls, line: str) -> "DeltaMutation":
        if len(line) < 2 or line[0] not in "~+-":
            raise ValueError(f"Invalid delta line: {line!r}")
        rest = line[1:]
        if line[0] == "-":
            split_path(rest)
            return cls("remove", rest)
        path, raw = _split_entry(rest)
        split_path(path)
        return cls("set" if line[0] == "~" else "add", path, decode_value(raw))


@dataclass
class ContextDelta:
    context_id: str
    tenant_id: str
    base_version: int
    target_version: int
    mutations: List[DeltaMutation] = field(default_factory=list)

    def __post_init__(self) -> None:
        _check_id("context_id", self.context_id)
        self.tenant_id = _check_id("tenant_id", self.tenant_id) if self.tenant_id is not None else "default"

    def to_wire(self) -> str:
        out = [f"!JDOGO/2 @mode DELTA @context {self.context_id} @tenant {self.tenant_id} "
               f"@base {self.base_version} @version {self.target_version}"]
        out += [m.to_wire() for m in self.mutations]
        out.append("@end")
        return "\n".join(out)

    @classmethod
    def from_wire(cls, wire: str) -> "ContextDelta":
        lines = _lines(wire)
        header = lines[0]
        if not header.startswith("!JDOGO/2 @mode DELTA"):
            raise ValueError(f"Not a JDogo DELTA: {header}")
        muts = [DeltaMutation.from_wire(ln) for ln in _body(lines)]
        return cls(_attr(header, "@context"), _attr(header, "@tenant"), _int_attr(header, "@base"),
                   _int_attr(header, "@version"), muts)


# --------------------------------------------------------------------------- engine

def create_snapshot(tenant_id: str, context_id: str, state: Dict[str, Any], version: int = 1,
                    timestamp: Optional[int] = None) -> ContextSnapshot:
    return ContextSnapshot(context_id, tenant_id, version,
                           int(time.time() * 1000) if timestamp is None else timestamp, state)


def _diff_into(prefix: str, old: Dict[str, Any], new: Dict[str, Any], out: List[DeltaMutation]) -> None:
    for key, nv in new.items():
        path = _encode_key(key) if not prefix else prefix + "." + _encode_key(key)
        if key not in old:
            out.append(DeltaMutation("add", path, nv))
            continue
        ov = old[key]
        if isinstance(ov, dict) and isinstance(nv, dict):
            _diff_into(path, ov, nv, out)
        elif encode_value(ov) != encode_value(nv):
            out.append(DeltaMutation("set", path, nv))
    for key in old:
        if key not in new:
            out.append(DeltaMutation("remove", _encode_key(key) if not prefix else prefix + "." + _encode_key(key)))


def diff(base: ContextSnapshot, new_state: Dict[str, Any]) -> ContextDelta:
    """What changed from ``base`` to ``new_state``, as a delta to version ``base.version + 1``."""
    muts: List[DeltaMutation] = []
    _diff_into("", base.state, new_state or {}, muts)
    return ContextDelta(base.context_id, base.tenant_id, base.version, base.version + 1, muts)


def _deep_copy(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _deep_copy(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_deep_copy(x) for x in v]
    return v


def apply(base: ContextSnapshot, delta: ContextDelta) -> ContextSnapshot:
    """The next snapshot. Fails if the delta was made for another version or context."""
    if delta.base_version != base.version:
        raise ValueError(f"Delta base version mismatch: snapshot is v{base.version}, delta applies to v{delta.base_version}")
    if delta.context_id != base.context_id or delta.tenant_id != base.tenant_id:
        raise ValueError("Delta is for another context")
    state = _deep_copy(base.state)
    for m in delta.mutations:
        parts = split_path(m.path)
        cur = state
        for p in parts[:-1]:
            child = cur.get(p)
            if not isinstance(child, dict):
                child = {}
                cur[p] = child
            cur = child
        if m.op == "remove":
            cur.pop(parts[-1], None)
        else:
            cur[parts[-1]] = m.value
    return ContextSnapshot(base.context_id, base.tenant_id, delta.target_version, int(time.time() * 1000), state)


def resolve(snapshot: ContextSnapshot, path: str) -> Any:
    """The value at a written path such as ``cart`` or ``user.address.city``; None when absent."""
    cur: Any = snapshot.state
    for p in split_path(path[5:].strip() if path.startswith("@use ") else path):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(p)
    return cur


# --------------------------------------------------------------------------- envelopes

@dataclass
class ContextEnvelope:
    context_id: str
    tenant_id: str
    version: int
    digest_algorithm: str
    payload_digest: str
    issuer_id: Optional[str]
    signature_algorithm: Optional[str]
    signature: Optional[str]
    payload: str


def encode_envelope(item: Union[ContextSnapshot, ContextDelta], issuer_id: str,
                    key: Optional[Union[bytes, str]] = None) -> str:
    """Wraps a snapshot or delta with its SHA-256 digest and, given a key, an HMAC-SHA256 signature."""
    payload = item.to_wire()
    version = item.version if isinstance(item, ContextSnapshot) else item.target_version
    out = [f"!JDOGO/2 @mode ENVELOPE @context {item.context_id} @tenant {item.tenant_id} @version {version}",
           "@digest SHA-256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()]
    if key is not None:
        key_bytes = key.encode("utf-8") if isinstance(key, str) else key
        sig = base64.b64encode(hmac.new(key_bytes, payload.encode("utf-8"), hashlib.sha256).digest()).decode("ascii")
        out.append(f"@signature HMAC-SHA256:{issuer_id}:{sig}")
    out += ["---", payload]
    return "\n".join(out)


def decode_envelope(wire: str) -> ContextEnvelope:
    if not wire or not wire.strip():
        raise ValueError("Empty envelope")
    lines = _lines(wire)
    ctx, tenant, version = None, "default", 0
    dig_alg, digest, issuer, sig_alg, sig = "SHA-256", None, None, None, None
    payload_lines: Optional[List[str]] = None
    for ln in lines:
        if payload_lines is not None:
            payload_lines.append(ln)
        elif ln.strip() == "---":
            payload_lines = []
        elif ln.startswith("!JDOGO/"):
            tokens = ln.split()
            for i in range(1, len(tokens) - 1):
                if tokens[i] == "@context":
                    ctx = tokens[i + 1]
                elif tokens[i] == "@tenant":
                    tenant = tokens[i + 1]
                elif tokens[i] in ("@version", "@v"):
                    version = int(tokens[i + 1])
        elif ln.startswith("@digest"):
            parts = ln[len("@digest"):].strip().split(":", 1)
            if len(parts) == 2:
                dig_alg, digest = parts[0].strip(), parts[1].strip()
        elif ln.startswith("@signature"):
            content = ln[len("@signature"):].strip()
            first, last = content.find(":"), content.rfind(":")
            if 0 < first < last:
                sig_alg, issuer, sig = content[:first].strip(), content[first + 1:last].strip(), content[last + 1:].strip()
    if ctx is None:
        raise ValueError("Envelope missing @context")
    if digest is None:
        raise ValueError("Envelope missing @digest")
    return ContextEnvelope(ctx, tenant, version, dig_alg, digest, issuer, sig_alg, sig,
                           "\n".join(payload_lines or []))


def verify_digest(env: ContextEnvelope) -> bool:
    """True when the payload matches its digest (SHA-256 or SHA-512 only). Integrity, not identity."""
    alg = (env.digest_algorithm or "").upper()
    if alg not in ("SHA-256", "SHA-512") or not env.payload_digest:
        return False
    h = hashlib.sha256 if alg == "SHA-256" else hashlib.sha512
    return hmac.compare_digest(h(env.payload.encode("utf-8")).hexdigest(), env.payload_digest.lower())


def verify_signature(env: ContextEnvelope, key: Union[bytes, str]) -> bool:
    """True only for a valid HMAC-SHA256 signature under ``key`` whose header matches its payload.
    An unsigned envelope returns False: a receiver with a key never accepts a stripped signature."""
    if key is None:
        raise ValueError("key required; for integrity only, call verify_digest")
    key_bytes = key.encode("utf-8") if isinstance(key, str) else key
    if not verify_digest(env) or not env.signature or (env.signature_algorithm or "").upper() != "HMAC-SHA256":
        return False
    first = env.payload.split("\n", 1)[0]
    if not (first.startswith("!JDOGO/2 @mode SNAPSHOT") or first.startswith("!JDOGO/2 @mode DELTA")):
        return False
    if (_attr(first, "@context"), _attr(first, "@tenant"), _attr(first, "@version")) != \
            (env.context_id, env.tenant_id, str(env.version)):
        return False
    try:
        actual = base64.b64decode(env.signature, validate=True)
    except ValueError:
        return False
    return hmac.compare_digest(hmac.new(key_bytes, env.payload.encode("utf-8"), hashlib.sha256).digest(), actual)


def sse_event(item: Union[ContextSnapshot, ContextDelta]) -> str:
    """A ``text/event-stream`` frame for a snapshot or delta, as the Java SseEventFormatter writes it."""
    if isinstance(item, ContextSnapshot):
        kind, version = "SNAPSHOT_PUBLISHED", item.version
    else:
        kind, version = "DELTA_PUBLISHED", item.target_version
    data = "".join(f"data: {ln}\n" for ln in item.to_wire().split("\n"))
    return f"event: {kind}\nid: {item.tenant_id}:{item.context_id}:{version}\n{data}\n"


CONTEXT_MODEL_INSTRUCTION = (
    "Context: the SNAPSHOT lists the state, one field = value per line (objects in {}, lists in [], ~ inside them is "
    "null). Each DELTA after it is applied in order: 'add path = value' adds a field, 'set path = value' replaces it, "
    "'remove path' deletes it; a path names nested fields with dots, and null means the value is null.")


def format_for_model(items) -> str:
    """Snapshots and deltas for a model to read: the same content as the wire format, without the hashes, digests,
    tenant and timestamps a model never needs, and with operations as words. In the wire form '~' marks both a
    replacement and a null ('~eta=~'), which Claude Haiku 5.5 read as "unchanged" (benchmark run 2). Not a wire
    format: it cannot be decoded or verified."""
    out = []
    for it in items:
        if isinstance(it, ContextSnapshot):
            out.append(f"SNAPSHOT v{it.version}")
            for k, v in it.state.items():
                out.append(_encode_key(k) + " = " + ("null" if v is None else encode_value(v)))
        else:
            out.append(f"DELTA v{it.base_version} -> v{it.target_version}")
            for m in it.mutations:
                if m.op == "remove":
                    out.append(f"remove {m.path}")
                else:
                    out.append(f"{'add' if m.op == 'add' else 'set'} {m.path} = " + ("null" if m.value is None else encode_value(m.value)))
    return "\n".join(out)
