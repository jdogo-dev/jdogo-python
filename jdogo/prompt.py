"""Helpers for putting JDogo into prompts: the instruction a model needs for a given text, the
measured prompt layout, token counts, and wrappers for tool output and retrieved context.

Stability: beta. Names and signatures may change in a minor release; each change is in the
release notes. ``jdogo.optimize()`` covers the common case.
"""
from ._legible import (
    instruction_for,
    format_prompt,
    is_plain_table,
    encode_legible_keys_dense as encode_dense,
)
from ._optimizer import estimate_tokens, count_tokens
from ._ai import (
    STANDARD_JDOGO_SYSTEM_PROMPT,
    get_system_prompt_header,
    wrap_tool_output,
    compress_context,
)

__all__ = [
    "instruction_for",
    "format_prompt",
    "is_plain_table",
    "encode_dense",
    "estimate_tokens",
    "count_tokens",
    "STANDARD_JDOGO_SYSTEM_PROMPT",
    "get_system_prompt_header",
    "wrap_tool_output",
    "compress_context",
]
