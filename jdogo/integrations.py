"""JDogo in other frameworks: LangChain-style compressors and parsers, tool decorators,
FastAPI / Starlette middleware and Flask responses.

Stability: stable. Each integration follows its framework's own versions.
"""
from ._adapters import (
    JDogoDocumentCompressor as DocumentCompressor,
    JDogoOutputParser as OutputParser,
    jdogo_tool,
    wrap_tool_function,
)
from ._middleware import (
    APPLICATION_JDOGO,
    JDogoFastAPIMiddleware as FastAPIMiddleware,
    jdogo_flask_response as flask_response,
    jdogo_response as http_response,
    parse_jdogo_body as parse_body,
    format_jdogo_body as format_body,
)

__all__ = [
    "DocumentCompressor",
    "OutputParser",
    "jdogo_tool",
    "wrap_tool_function",
    "APPLICATION_JDOGO",
    "FastAPIMiddleware",
    "flask_response",
    "http_response",
    "parse_body",
    "format_body",
]
