"""One System One POST per logical request, with request-scoped observations."""

from __future__ import annotations

import base64
import http.client
import json
import re
import socket
import time
from dataclasses import dataclass
from threading import TIMEOUT_MAX
from typing import Any, Protocol
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from .schema import recognized_protocol, strict_json_loads


@dataclass
class TransportResponse:
    body: Any = None
    http_status: int | None = None
    elapsed_seconds: float | None = None
    error: dict | None = None


class EvalTransport(Protocol):
    def health(self) -> dict: ...
    def post_systemone(self, payload: dict) -> TransportResponse: ...


def http_status_error(status):
    if status is None or status == 200:
        return None
    if status == 422:
        kind = "http_422"
    elif 500 <= status < 600:
        kind = "http_5xx"
    else:
        kind = "http_other"
    return {"kind": kind, "message": f"endpoint returned HTTP {status}"}


def _health_sources(probe):
    if not isinstance(probe, dict) or probe.get("error"):
        return []
    metadata = probe.get("metadata", probe)
    if not isinstance(metadata, dict):
        return []
    sources = [metadata]
    for key in ("metadata", "capabilities", "server"):
        if isinstance(metadata.get(key), dict):
            sources.append(metadata[key])
    return sources


def protocol_from_health(probe):
    """A model ID or list of supported modalities does not identify the protocol."""
    sources = _health_sources(probe)
    for source in sources:
        for key in ("prompt_protocol", "protocol", "backend"):
            value = recognized_protocol(source.get(key))
            if value == "rsijev_xattn_v1" and any(
                d.get("vision") is False or d.get("supports_images") is False
                for d in sources
            ):
                return "rsijev_text"
            if value is not None:
                return value
    return None


def media_capabilities_from_health(probe) -> tuple[bool | None, bool | None]:
    """Collect image and video declarations separately, honoring explicit denials."""
    images, videos = [], []
    for source in _health_sources(probe):
        if source.get("vision") is False:
            images.append(False)
        for key, flags in (("supports_images", images), ("supports_video", videos)):
            if type(source.get(key)) is bool:
                flags.append(source[key])
        modalities = source.get("modalities", source.get("input_modalities"))
        if (
            isinstance(modalities, list)
            and modalities
            and all(isinstance(m, str) for m in modalities)
        ):
            images.append("image" in modalities)
            videos.append("video" in modalities)
    return all(images) if images else None, all(videos) if videos else None


class HttpSystemOneTransport:
    """Thread-safe client. Each call owns its connection and reads the reply once."""

    def __init__(self, url, timeout=60, headers=None):
        parts = urlsplit(url)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.query
            or parts.fragment
            or re.search(r"[\x00-\x20\x7f]", url)
        ):
            raise ValueError("expected an HTTP(S) base URL without a query or fragment")
        # Accessing .port validates the URL's port even before the first probe.
        self._host = parts.hostname
        self._port = parts.port
        self._connection = (
            http.client.HTTPSConnection
            if parts.scheme == "https"
            else http.client.HTTPConnection
        )
        self._path = quote(parts.path.rstrip("/"), safe="/%:@!$&'()*+,;=-._~")
        self.cleaned_base_url = urlunsplit(
            (parts.scheme, parts.netloc.rsplit("@", 1)[-1], self._path, "", "")
        )
        if type(timeout) not in (int, float) or not 0 < timeout <= TIMEOUT_MAX:
            raise ValueError(
                "timeout must be positive, finite and supported by the system clock"
            )
        self._timeout = timeout
        self._headers = dict(headers or {})
        for key, value in self._headers.items():
            if not re.fullmatch(r"[!#$%&'*+\-.^_\x60|~A-Za-z0-9]+", key):
                raise ValueError("invalid HTTP header name")
            if not isinstance(value, str) or re.search(
                r"[\x00-\x08\x0a-\x1f\x7f]", value
            ):
                raise ValueError("invalid HTTP header value")
            try:
                value.encode("latin1")
            except UnicodeEncodeError as error:
                raise ValueError(
                    "HTTP header value must be Latin-1 encodable"
                ) from error
        lower = {name.lower() for name in self._headers}
        if parts.username is not None and "authorization" not in lower:
            credentials = unquote(parts.username) + ":" + unquote(parts.password or "")
            token = base64.b64encode(credentials.encode()).decode("ascii")
            self._headers["Authorization"] = "Basic " + token

    def _request(self, method, path, encoded=None):
        conn = self._connection(self._host, self._port, timeout=self._timeout)
        headers = self._headers.copy()
        if encoded is not None:
            headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}
            headers["Content-Type"] = "application/json"
        status = None
        body = None
        error = None
        started = time.monotonic()
        try:
            conn.request(method, self._path + path, body=encoded, headers=headers)
            response = conn.getresponse()
            status = response.status
            with response:
                body = response.read()
        except (TimeoutError, socket.timeout):
            error = {"kind": "timeout", "message": "HTTP operation timed out"}
        except (OSError, http.client.HTTPException) as exc:
            error = {"kind": "connection_error", "message": type(exc).__name__}
        finally:
            elapsed = time.monotonic() - started
            conn.close()
        if error is None:
            error = http_status_error(status)
        result = TransportResponse(
            http_status=status, elapsed_seconds=elapsed, error=error
        )
        if body:
            try:
                result.body = strict_json_loads(body.decode("utf-8"))
            except (ValueError, RecursionError):
                if error is None:
                    result.error = {
                        "kind": "malformed_response",
                        "message": "invalid or duplicate-key response JSON",
                    }
        return result

    def health(self) -> dict:
        result = self._request("GET", "/health")
        return {
            "http_status": result.http_status,
            "metadata": result.body,
            "error": result.error,
        }

    def post_systemone(self, payload: dict) -> TransportResponse:
        encoded = json.dumps(
            payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
        result = self._request("POST", "/v1/systemone", encoded)
        if result.error is None and not isinstance(result.body, dict):
            result.error = {
                "kind": "malformed_response",
                "message": "expected a JSON object",
            }
        return result
