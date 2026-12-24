# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Anthropic errors as the installed SDK raises them, over an in-memory transport."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import pytest
from appinfra.log import Logger

from llm_infer.client import Factory, FallbackClient, LLMClient, LLMRouter
from llm_infer.client.backends.providers.anthropic import AnthropicBackend
from llm_infer.client.errors import (
    BackendRequestError,
    BackendTimeoutError,
    BackendUnavailableError,
)
from llm_infer.client.types import ChatRequest, ChatResponse

pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")

_MESSAGES = [{"role": "user", "content": "hi"}]
_ALL_PATHS = ["chat", "chat_stream", "chat_async", "chat_stream_async"]
_STREAM_PATHS = ["chat_stream", "chat_stream_async"]


@pytest.fixture
def mock_lg() -> Logger:
    """A logger that records nothing."""
    return MagicMock(spec=Logger)


@pytest.fixture
def make_backend(
    mock_lg: Logger, monkeypatch: pytest.MonkeyPatch
) -> Callable[[Callable[[Any], Any]], AnthropicBackend]:
    """Build a backend whose real SDK clients are answered by a handler."""

    def make(handler: Callable[[Any], Any]) -> AnthropicBackend:
        backend = AnthropicBackend(
            lg=mock_lg, name="test", default_model="claude-opus-5-5", api_key="k"
        )
        async_client = backend._new_async_client()
        for client in (backend._client, async_client):
            monkeypatch.setattr(client, "max_retries", 0)
            transport = httpx2.MockTransport(handler)
            monkeypatch.setattr(client._client, "_transport", transport)
            # A proxy from the environment has its own transport, tried first
            monkeypatch.setattr(client._client, "_mounts", {})
        monkeypatch.setattr(backend, "_get_async_client", lambda: async_client)
        return backend

    return make


def _call(backend: AnthropicBackend, path: str) -> None:
    """Send one request through the named method and read the whole reply."""
    request = ChatRequest(messages=_MESSAGES)

    async def stream_async() -> None:
        async for _ in backend.chat_stream_async(request):
            pass

    if path == "chat":
        backend.chat(request)
    elif path == "chat_stream":
        list(backend.chat_stream(request))
    elif path == "chat_async":
        asyncio.run(backend.chat_async(request))
    else:
        asyncio.run(stream_async())


def _raising(error: str) -> Callable[[Any], Any]:
    """A handler that fails every request with the named httpx2 error."""

    def handler(request: Any) -> Any:
        raise getattr(httpx2, error)("boom", request=request)

    return handler


def _error_event(error_type: str) -> Callable[[Any], Any]:
    """A handler that opens a stream with HTTP 200, then sends an error event."""
    body = {"type": "error", "error": {"type": error_type, "message": "boom"}}

    def handler(request: Any) -> Any:
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"event: error\ndata: {json.dumps(body)}\n\n",
        )

    return handler


@pytest.mark.parametrize("path", _ALL_PATHS)
def test_timeout_is_a_timeout(make_backend: Any, path: str) -> None:
    """A client timeout is not reported as a failed connection."""
    # The SDK may have sent the request more than once
    with pytest.raises(BackendTimeoutError, match="per attempt"):
        _call(make_backend(_raising("ReadTimeout")), path)


@pytest.mark.parametrize("path", _ALL_PATHS)
def test_failed_connection_is_unavailable(make_backend: Any, path: str) -> None:
    """A refused connection is reported as an unavailable backend."""
    with pytest.raises(BackendUnavailableError):
        _call(make_backend(_raising("ConnectError")), path)


@pytest.mark.parametrize("path", _STREAM_PATHS)
@pytest.mark.parametrize(
    ("error_type", "status_code"),
    [
        ("invalid_request_error", 400),
        ("rate_limit_error", 429),
        ("api_error", 500),
        ("timeout_error", 504),
        ("overloaded_error", 529),
        ("error_type_added_later", None),
    ],
)
def test_stream_error_event_status(
    make_backend: Any, path: str, error_type: str, status_code: int | None
) -> None:
    """An error event has the status of its type, not the stream's 200."""
    with pytest.raises(BackendRequestError) as exc_info:
        _call(make_backend(_error_event(error_type)), path)
    assert exc_info.value.status_code == status_code


@pytest.mark.parametrize("path", _ALL_PATHS)
@pytest.mark.parametrize("status_code", [301, 503])
def test_http_error_keeps_its_status(
    make_backend: Any, path: str, status_code: int
) -> None:
    """An HTTP error keeps its own status, whatever type its body names."""
    body = {"type": "error", "error": {"type": "overloaded_error", "message": "boom"}}
    backend = make_backend(lambda request: httpx2.Response(status_code, json=body))
    with pytest.raises(BackendRequestError) as exc_info:
        _call(backend, path)
    assert exc_info.value.status_code == status_code


def test_overloaded_stream_moves_to_the_next_model(
    make_backend: Any, mock_lg: Logger
) -> None:
    """A stream that opens with an overload error is served by the next model."""
    overloaded = LLMClient(mock_lg, make_backend(_error_event("overloaded_error")))
    reply = ChatResponse(content="ok", model="m", provider="scripted")
    clients = {"anthropic": overloaded, "next": Factory(mock_lg).scripted([reply])}
    client = FallbackClient(
        mock_lg,
        LLMRouter(mock_lg, clients, "anthropic"),
        {"m@anthropic": "m@next"},
    )
    assert "".join(client.chat_stream(_MESSAGES, model="m@anthropic")) == "ok"
