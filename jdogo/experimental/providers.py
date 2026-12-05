"""Tool results for the OpenAI and Anthropic SDKs, written as JDogo.

Run the tools a model asked for and get back the exact messages each SDK expects, with every result
compacted. Works with the SDK objects or plain dicts; no SDK is imported.

OpenAI (Chat Completions)::

    reply = client.chat.completions.create(model=..., messages=messages, tools=specs)
    msg = reply.choices[0].message
    messages.append(msg)
    messages += jdogo.experimental.providers.run_openai_tool_calls(msg, {"search_orders": search_orders})

Anthropic (Messages)::

    reply = client.messages.create(model=..., messages=messages, tools=specs)
    messages.append({"role": "assistant", "content": reply.content})
    messages.append(jdogo.experimental.providers.run_anthropic_tool_uses(reply.content, {"search_orders": search_orders}))

Put :data:`TOOL_FORMAT_NOTE` in the system prompt once, so the model knows how to read the results.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from .._doc import encode as _doc_encode

__all__ = [
    "TOOL_FORMAT_NOTE", "compact_result", "openai_tool_message", "anthropic_tool_result",
    "run_openai_tool_calls", "run_anthropic_tool_uses",
]

TOOL_FORMAT_NOTE = (
    "Tool results may be JDogo: a line starting with @ names the fields, and each line after it is one "
    "row of values in that order. ~ is null, an empty cell means the field is absent, ^ repeats the value "
    "above, and quoted text is a JSON string."
)


def compact_result(result: Any) -> str:
    """The tool result as text: strings pass through; other values become JDogo, or JSON when that is shorter."""
    if isinstance(result, str):
        return result
    text = _doc_encode(result)
    as_json = json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)
    return text if len(text) <= len(as_json) else as_json


def openai_tool_message(tool_call_id: str, result: Any) -> Dict[str, Any]:
    """A ``role: tool`` message for the Chat Completions API."""
    return {"role": "tool", "tool_call_id": tool_call_id, "content": compact_result(result)}


def anthropic_tool_result(tool_use_id: str, result: Any, is_error: bool = False) -> Dict[str, Any]:
    """A ``tool_result`` content block for the Messages API."""
    block: Dict[str, Any] = {"type": "tool_result", "tool_use_id": tool_use_id, "content": compact_result(result)}
    if is_error:
        block["is_error"] = True
    return block


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _call(tools: Mapping[str, Callable[..., Any]], name: str, args: Any) -> Any:
    fn = tools.get(name)
    if fn is None:
        raise KeyError(f"No tool named {name!r}")
    return fn(**args) if isinstance(args, dict) else fn(args)


def run_openai_tool_calls(message: Any, tools: Mapping[str, Callable[..., Any]]) -> List[Dict[str, Any]]:
    """Runs every tool call in an assistant message and returns one ``role: tool`` message per call.
    A failing tool returns its error as the content, so the model can recover."""
    out = []
    for call in _get(message, "tool_calls") or []:
        fn = _get(call, "function")
        name, raw = _get(fn, "name"), _get(fn, "arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
            result: Any = _call(tools, name, args)
        except Exception as e:  # the model sees the error and can retry
            result = f"Error: {type(e).__name__}: {e}"
        out.append(openai_tool_message(_get(call, "id"), result))
    return out


def run_anthropic_tool_uses(content: Iterable[Any], tools: Mapping[str, Callable[..., Any]]) -> Dict[str, Any]:
    """Runs every ``tool_use`` block and returns the user message that carries their ``tool_result`` blocks."""
    blocks = []
    for block in content or []:
        if _get(block, "type") != "tool_use":
            continue
        try:
            blocks.append(anthropic_tool_result(_get(block, "id"), _call(tools, _get(block, "name"), _get(block, "input") or {})))
        except Exception as e:
            blocks.append(anthropic_tool_result(_get(block, "id"), f"Error: {type(e).__name__}: {e}", is_error=True))
    return {"role": "user", "content": blocks}
