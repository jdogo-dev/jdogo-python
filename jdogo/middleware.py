"""
Drop-in Web Framework Middleware & Response Helpers for JDogo.
Supports FastAPI / Starlette, Flask, and standard WSGI/ASGI applications.
"""

from typing import Any, Dict, Optional, Callable
import json
from .compact import encode as compact_encode, decode as compact_decode
from .typed import encode as typed_encode, decode as typed_decode
from .doc import encode as doc_encode, decode as doc_decode

APPLICATION_JDOGO = "application/jdogo"
APPLICATION_JDOGO_COMPACT = "application/jdogo+compact"
APPLICATION_JDOGO_TYPED = "application/jdogo+typed"

def is_jdogo_media_type(media_type: Optional[str]) -> bool:
    if not media_type:
        return False
    mt = media_type.lower()
    return (
        APPLICATION_JDOGO in mt
        or APPLICATION_JDOGO_COMPACT in mt
        or APPLICATION_JDOGO_TYPED in mt
    )

def parse_jdogo_body(body_bytes: bytes, content_type: Optional[str] = None) -> Any:
    text = body_bytes.decode("utf-8")
    if (content_type and "typed" in content_type) or text.strip().startswith("!JDOGO/2"):
        return typed_decode(text)
    # 2.x document first (it also reads plain JSON); the 1.x format is a fallback for old clients
    try:
        return doc_decode(text)
    except (ValueError, IndexError, KeyError, TypeError):
        return compact_decode(text)

def format_jdogo_body(data: Any, mode: str = "compact") -> str:
    if mode == "typed":
        return typed_encode(data)
    if mode == "v1":
        return compact_encode(data)  # the old 1.x format, for clients that cannot read 2.x yet
    return doc_encode(data)  # lossless 2.x document

def jdogo_response(data: Any, mode: str = "compact", status: int = 200) -> tuple:
    """
    Returns a tuple of (body_str, headers_dict, status_code)
    for manual framework integration.
    """
    body = format_jdogo_body(data, mode=mode)
    headers = {
        "Content-Type": f"{APPLICATION_JDOGO}; charset=utf-8",
        "Content-Length": str(len(body.encode("utf-8"))),
        "X-Serialized-By": "JDogo-2.0"
    }
    return body, headers, status

def jdogo_flask_response(data: Any, mode: str = "compact", status: int = 200, headers: Optional[Dict[str, str]] = None):
    """
    Creates a Flask Response object with JDogo serialization.
    """
    try:
        from flask import Response
    except ImportError:
        raise ImportError("Flask is not installed. Install via `pip install flask` to use jdogo_flask_response.")

    body = format_jdogo_body(data, mode=mode)
    res_headers = {
        "Content-Type": f"{APPLICATION_JDOGO}; charset=utf-8",
        "X-Serialized-By": "JDogo-2.0"
    }
    if headers:
        res_headers.update(headers)
    return Response(body, status=status, headers=res_headers)

try:
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request
    from starlette.responses import Response

    class JDogoFastAPIMiddleware(BaseHTTPMiddleware):
        """
        FastAPI / Starlette middleware for JDogo content negotiation:
        1. If incoming request has Content-Type: application/jdogo, parses body into request.state.jdogo_data.
        2. If client sends Accept: application/jdogo and response is JSON, encodes JSON payload into JDogo.
        """
        def __init__(self, app, default_mode: str = "compact"):
            super().__init__(app)
            self.default_mode = default_mode

        async def dispatch(self, request: Request, call_next: Callable):
            content_type = request.headers.get("content-type", "")
            if is_jdogo_media_type(content_type):
                body = await request.body()
                request.state.jdogo_data = parse_jdogo_body(body, content_type)

            response = await call_next(request)

            accept_header = request.headers.get("accept", "")
            if is_jdogo_media_type(accept_header):
                res_content_type = response.headers.get("content-type", "")
                if "application/json" in res_content_type:
                    # Consume response body
                    body_bytes = b""
                    async for chunk in response.body_iterator:
                        body_bytes += chunk
                    try:
                        data = json.loads(body_bytes.decode("utf-8"))
                        mode = "typed" if "typed" in accept_header else self.default_mode
                        jdogo_str = format_jdogo_body(data, mode=mode)
                        encoded_bytes = jdogo_str.encode("utf-8")
                        return Response(
                            content=encoded_bytes,
                            status_code=response.status_code,
                            headers={
                                "content-type": f"{APPLICATION_JDOGO}; charset=utf-8",
                                "content-length": str(len(encoded_bytes)),
                                "x-serialized-by": "JDogo-2.0"
                            }
                        )
                    except Exception:
                        # Fallback to original response on parsing error
                        return Response(
                            content=body_bytes,
                            status_code=response.status_code,
                            headers=dict(response.headers)
                        )

            return response

except ImportError:
    # Starlette not installed; define stub
    class JDogoFastAPIMiddleware:  # type: ignore
        def __init__(self, *args, **kwargs):
            raise ImportError("FastAPI / Starlette is not installed. Install via `pip install fastapi starlette`.")
