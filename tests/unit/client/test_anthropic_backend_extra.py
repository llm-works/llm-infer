# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Additional Anthropic backend tests covering chat methods, streaming, errors.

Existing test_anthropic_backend.py covers _convert_messages, _prepare_request,
structured output, and from_config. This file fills in:
- chat() / chat_async() / chat_stream() / chat_stream_async() success paths
- _handle_errors exception translation
- _process_stream_event branches
- _StreamState
- _parse_response variants
- close() / aclose()
- last_response / extended thinking
"""

from __future__ import annotations

import asyncio
import copy
import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from appinfra.log import Logger

from llm_infer.client import Factory, FallbackClient, LLMClient, LLMRouter
from llm_infer.client.backends.providers.scripted import ScriptedBackend
from llm_infer.client.errors import (
    BackendRequestError,
    BackendTimeoutError,
    BackendUnavailableError,
)
from llm_infer.client.types import ChatRequest
from llm_infer.schemas.openai import FinishReason


@pytest.fixture
def mock_lg() -> Logger:
    return MagicMock(spec=Logger)


@pytest.fixture
def mock_anthropic() -> Any:
    """Create mock anthropic module with Anthropic and AsyncAnthropic."""
    mock_module = MagicMock()
    mock_module.Anthropic.return_value = MagicMock()
    mock_module.AsyncAnthropic.return_value = MagicMock()
    mock_module.APIConnectionError = type(
        "APIConnectionError", (Exception,), {"message": "conn"}
    )
    # A subclass of APIConnectionError, as in the SDK
    mock_module.APITimeoutError = type(
        "APITimeoutError", (mock_module.APIConnectionError,), {"message": "timeout"}
    )
    mock_module.APIStatusError = type(
        "APIStatusError",
        (Exception,),
        {"message": "boom", "status_code": 500},
    )
    return mock_module


def _make_backend(mock_anthropic: Any, mock_lg: Logger) -> Any:
    """Create AnthropicBackend with mocked anthropic SDK."""
    with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
        from llm_infer.client.backends.providers.anthropic import AnthropicBackend

        return AnthropicBackend(lg=mock_lg, name="test", api_key="test-key")


def _content_block(block_type: str, **fields: Any) -> Any:
    """Create a mock content block."""
    block = MagicMock()
    block.type = block_type
    for k, v in fields.items():
        setattr(block, k, v)
    return block


def _mock_response(
    *,
    content: list[Any] | None = None,
    stop_reason: str | None = "end_turn",
    usage_input: int = 5,
    usage_output: int = 3,
    model: str = "claude-test",
) -> Any:
    response = MagicMock()
    response.content = content or [_content_block("text", text="hello")]
    response.stop_reason = stop_reason
    response.model = model
    usage = MagicMock()
    usage.input_tokens = usage_input
    usage.output_tokens = usage_output
    response.usage = usage
    return response


# ---------------------------------------------------------------------------
# last_response property
# ---------------------------------------------------------------------------


def test_last_response_initially_none(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    assert backend.last_response is None


# ---------------------------------------------------------------------------
# chat() sync
# ---------------------------------------------------------------------------


def test_chat_success(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    backend._client.messages.create.return_value = _mock_response()
    request = ChatRequest(messages=[{"role": "user", "content": "hi"}])
    result = backend.chat(request)
    assert result.content == "hello"
    assert result.usage.prompt_tokens == 5
    assert result.usage.completion_tokens == 3
    assert backend.last_response is result


def test_chat_with_tool_calls(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    tool_block = _content_block("tool_use", id="tc1", name="my_func", input={"a": 1})
    backend._client.messages.create.return_value = _mock_response(
        content=[tool_block], stop_reason="tool_use"
    )
    request = ChatRequest(messages=[{"role": "user", "content": "hi"}])
    result = backend.chat(request)
    assert result.tool_calls is not None
    assert result.tool_calls[0].function.name == "my_func"
    assert result.finish_reason == FinishReason.TOOL_CALLS


def test_chat_with_thinking(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    blocks = [
        _content_block("thinking", thinking="reasoning"),
        _content_block("text", text="answer"),
    ]
    backend._client.messages.create.return_value = _mock_response(content=blocks)
    request = ChatRequest(messages=[{"role": "user", "content": "hi"}])
    result = backend.chat(request)
    assert result.content == "answer"
    assert result.reasoning == "reasoning"


@pytest.mark.parametrize(
    ("level", "effort"),
    [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),
    ],
)
def test_chat_reasoning_level_runs_adaptive_thinking(
    mock_anthropic: Any, mock_lg: Logger, level: str, effort: str
) -> None:
    """A reasoning level turns on adaptive thinking at the matching effort."""
    backend = _make_backend(mock_anthropic, mock_lg)
    backend._client.messages.create.return_value = _mock_response()
    request = ChatRequest(
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort=level,  # type: ignore[arg-type]
    )
    backend.chat(request)

    call_kwargs = backend._client.messages.create.call_args[1]
    assert call_kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert call_kwargs["output_config"] == {"effort": effort}


def test_chat_reasoning_effort_none_disables_thinking(
    mock_anthropic: Any, mock_lg: Logger
) -> None:
    """'none' turns thinking off and sets no effort."""
    backend = _make_backend(mock_anthropic, mock_lg)
    backend._client.messages.create.return_value = _mock_response()
    request = ChatRequest(
        messages=[{"role": "user", "content": "hi"}], reasoning_effort="none"
    )
    backend.chat(request)

    call_kwargs = backend._client.messages.create.call_args[1]
    assert call_kwargs["thinking"] == {"type": "disabled"}
    assert "output_config" not in call_kwargs


def test_chat_no_reasoning_level_sends_no_thinking(
    mock_anthropic: Any, mock_lg: Logger
) -> None:
    """Without a level the model's own default applies."""
    backend = _make_backend(mock_anthropic, mock_lg)
    backend._client.messages.create.return_value = _mock_response()
    backend.chat(ChatRequest(messages=[{"role": "user", "content": "hi"}]))

    call_kwargs = backend._client.messages.create.call_args[1]
    assert "thinking" not in call_kwargs
    assert "output_config" not in call_kwargs


def test_chat_sampling_keys_not_sent(mock_anthropic: Any, mock_lg: Logger) -> None:
    """temperature, top_p and top_k never reach the SDK, from any source."""
    backend = _make_backend(mock_anthropic, mock_lg)
    backend._client.messages.create.return_value = _mock_response()
    extra = {"top_p": 0.9, "extra_body": {"top_k": 5, "foo": 1}}
    before = copy.deepcopy(extra)
    request = ChatRequest(
        messages=[{"role": "user", "content": "hi"}], temperature=0.2, extra=extra
    )
    backend.chat(request)

    call_kwargs = backend._client.messages.create.call_args[1]
    assert not {"temperature", "top_p", "top_k"} & call_kwargs.keys()
    assert call_kwargs["extra_body"] == {"foo": 1}
    assert extra == before


def test_api_key_header_default_uses_sdk_client(
    mock_anthropic: Any, mock_lg: Logger
) -> None:
    """By default the SDK builds its own HTTP client (bearer key)."""
    _make_backend(mock_anthropic, mock_lg)
    assert "http_client" not in mock_anthropic.Anthropic.call_args[1]


def _moved_headers(auth: Any, authorization: str) -> dict[str, str]:
    """The credential headers a request with this Authorization leaves auth with."""
    httpx2 = pytest.importorskip("httpx2")
    request = httpx2.Request(
        "POST",
        "https://gateway.example/v1/messages",
        headers={"Authorization": authorization},
    )
    result = auth(request)
    return {
        k: v for k, v in result.headers.items() if k in ("authorization", "x-api-key")
    }


def test_api_key_header_x_api_key_installs_auth_hook(
    mock_anthropic: Any, mock_lg: Logger
) -> None:
    """x-api-key gives both clients an HTTP client that moves the backend's key."""
    with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
        from llm_infer.client.backends.providers.anthropic import AnthropicBackend

        backend = AnthropicBackend(
            lg=mock_lg, name="test", api_key="k", api_key_header="x-api-key"
        )
        backend._new_async_client()

    for http_client_cls in (
        mock_anthropic.DefaultHttpxClient,
        mock_anthropic.DefaultAsyncHttpxClient,
    ):
        kwargs = http_client_cls.call_args[1]
        assert kwargs["follow_redirects"] is False
        assert _moved_headers(kwargs["auth"], "Bearer k") == {"x-api-key": "k"}
    assert "http_client" in mock_anthropic.Anthropic.call_args[1]
    assert "http_client" in mock_anthropic.AsyncAnthropic.call_args[1]


def test_api_key_header_x_api_key_uses_env_key(
    mock_anthropic: Any, mock_lg: Logger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without an api_key, the key the SDK reads from the environment is moved."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
        from llm_infer.client.backends.providers.anthropic import AnthropicBackend

        AnthropicBackend(lg=mock_lg, name="test", api_key_header="x-api-key")

    auth = mock_anthropic.DefaultHttpxClient.call_args[1]["auth"]
    assert _moved_headers(auth, "Bearer env-key") == {"x-api-key": "env-key"}


def test_api_key_header_x_api_key_needs_a_key(
    mock_anthropic: Any, mock_lg: Logger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """x-api-key with no API key from config or environment fails at construction."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
        from llm_infer.client.backends.providers.anthropic import AnthropicBackend

        with pytest.raises(ValueError, match="x-api-key"):
            AnthropicBackend(lg=mock_lg, name="test", api_key_header="x-api-key")


def test_api_key_header_x_api_key_does_not_follow_redirects(mock_lg: Logger) -> None:
    """A redirect must not carry the moved key to another host: none is followed."""
    pytest.importorskip("anthropic")
    from llm_infer.client.backends.providers.anthropic import AnthropicBackend

    backend = AnthropicBackend(
        lg=mock_lg, name="test", api_key="k", api_key_header="x-api-key"
    )
    async_client = backend._new_async_client()

    assert backend._client._client.follow_redirects is False
    assert async_client._client.follow_redirects is False
    backend.close()
    asyncio.run(async_client.close())


@pytest.mark.parametrize(
    ("api_key", "env_key"),
    [("sk-1\n", None), (" sk-1", None), ("\tsk-1 ", None), (None, " sk-1\n")],
)
def test_api_key_header_x_api_key_sends_trimmed_key(
    mock_lg: Logger,
    monkeypatch: pytest.MonkeyPatch,
    api_key: str | None,
    env_key: str | None,
) -> None:
    """A key with whitespace at its ends, configured or from the env, goes in X-Api-Key."""
    if env_key is None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    else:
        monkeypatch.setenv("ANTHROPIC_API_KEY", env_key)
    pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    from llm_infer.client.backends.providers.anthropic import AnthropicBackend

    sent: list[Any] = []

    def handler(request: Any) -> Any:
        sent.append(request.headers)
        message = {
            "id": "m1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        return httpx2.Response(200, json=message)

    backend = AnthropicBackend(
        lg=mock_lg,
        name="test",
        default_model="claude-opus-5-5",
        api_key=api_key,
        api_key_header="x-api-key",
    )
    backend._client._client._transport = httpx2.MockTransport(handler)
    # A proxy from the environment has its own transport, tried first
    backend._client._client._mounts = {}
    backend.chat(ChatRequest(messages=[{"role": "user", "content": "hi"}]))
    backend.close()

    assert sent[0].get("x-api-key") == "sk-1"
    assert "authorization" not in sent[0]


@pytest.mark.parametrize(
    ("header", "hooked"),
    [("X-Api-Key", True), ("x-api-key", True), ("Authorization", False)],
)
def test_api_key_header_any_case(
    mock_anthropic: Any, mock_lg: Logger, header: str, hooked: bool
) -> None:
    """The header name is accepted in any case, as HTTP treats it."""
    with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
        from llm_infer.client.backends.providers.anthropic import AnthropicBackend

        AnthropicBackend(
            lg=mock_lg,
            name="test",
            api_key="k",
            api_key_header=header,
        )

    assert ("http_client" in mock_anthropic.Anthropic.call_args[1]) is hooked


def test_api_key_header_rejects_unknown(mock_anthropic: Any, mock_lg: Logger) -> None:
    with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
        from llm_infer.client.backends.providers.anthropic import AnthropicBackend

        with pytest.raises(ValueError, match="api_key_header"):
            AnthropicBackend(
                lg=mock_lg,
                name="test",
                api_key="k",
                api_key_header="bearer",
            )


@pytest.mark.parametrize(
    ("authorization", "expected"),
    [
        ("Bearer sk-1", {"x-api-key": "sk-1"}),
        ("Bearer other-token", {"authorization": "Bearer other-token"}),
        ("Basic abc", {"authorization": "Basic abc"}),
    ],
)
def test_x_api_key_auth_moves_only_its_key(
    authorization: str, expected: dict[str, str]
) -> None:
    """Only Bearer <the backend's key> moves to X-Api-Key; any other credential stays."""
    from llm_infer.client.backends.providers.anthropic import _x_api_key_auth

    assert _moved_headers(_x_api_key_auth("sk-1"), authorization) == expected


@pytest.mark.parametrize(
    ("typed", "extra", "thinks"),
    [
        (None, {"reasoning_effort": "high"}, True),
        (None, {"extra_body": {"reasoning_effort": "high", "x": 1}}, True),
        ("none", {"reasoning_effort": "high"}, False),
        ("high", {"reasoning_effort": "none"}, True),
    ],
)
def test_chat_reasoning_effort_from_extra(
    mock_anthropic: Any,
    mock_lg: Logger,
    typed: str | None,
    extra: dict[str, Any],
    thinks: bool,
) -> None:
    """A typed level wins; otherwise extra's applies, and the key is not sent on."""
    backend = _make_backend(mock_anthropic, mock_lg)
    backend._client.messages.create.return_value = _mock_response()
    before = copy.deepcopy(extra)
    request = ChatRequest(
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort=typed,  # type: ignore[arg-type]
        max_tokens=4096,
        extra=extra,
    )
    backend.chat(request)

    call_kwargs = backend._client.messages.create.call_args[1]
    assert (call_kwargs["thinking"]["type"] == "adaptive") is thinks
    assert "reasoning_effort" not in call_kwargs
    assert "reasoning_effort" not in call_kwargs.get("extra_body", {})
    assert extra == before  # the caller's dicts are not changed


_NAME_SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}}}
_JSON_FORMAT = {"type": "json_schema", "json_schema": {"schema": _NAME_SCHEMA}}


def test_refused_schema_ends_fallback_chain(
    mock_anthropic: Any, mock_lg: Logger
) -> None:
    """A schema Anthropic refuses is raised; the chain does not route around it."""
    factory = Factory(mock_lg)
    down = factory.scripted([BackendUnavailableError("down")])
    anthropic = LLMClient(mock_lg, _make_backend(mock_anthropic, mock_lg))
    last = factory.scripted()
    clients = {"down": down, "anthropic": anthropic, "last": last}
    client = FallbackClient(
        mock_lg,
        LLMRouter(mock_lg, clients, "down"),
        {"m@down": "m@anthropic", "m@anthropic": "m@last"},
    )
    open_schema = {"type": "object", "additionalProperties": {"type": "integer"}}
    response_format = {"type": "json_schema", "json_schema": {"schema": open_schema}}

    with pytest.raises(ValueError, match="keys it does not list"):
        client.chat(
            [{"role": "user", "content": "hi"}],
            model="m@down",
            response_format=response_format,
        )

    assert isinstance(last.backend, ScriptedBackend)
    assert last.backend.requests == []


@pytest.mark.parametrize(
    "extra_body",
    [
        {"foo": 1},
        {"foo": 1, "response_format": _JSON_FORMAT},
    ],
)
def test_chat_extra_body_fields_reach_sdk(
    mock_anthropic: Any, mock_lg: Logger, extra_body: dict[str, Any]
) -> None:
    """extra_body fields other than response_format are sent on."""
    backend = _make_backend(mock_anthropic, mock_lg)
    backend._client.messages.create.return_value = _mock_response()
    request = ChatRequest(
        messages=[{"role": "user", "content": "hi"}],
        extra={"extra_body": extra_body},
    )
    backend.chat(request)

    call_kwargs = backend._client.messages.create.call_args[1]
    assert call_kwargs["extra_body"] == {"foo": 1}


def test_chat_stream_key_not_forwarded(mock_anthropic: Any, mock_lg: Logger) -> None:
    """stream, top-level or in extra_body, never overrides the method's response mode."""
    backend = _make_backend(mock_anthropic, mock_lg)
    backend._client.messages.create.return_value = _mock_response()
    request = ChatRequest(
        messages=[{"role": "user", "content": "hi"}],
        extra={"stream": True, "extra_body": {"stream": True, "foo": 1}},
    )
    backend.chat(request)

    call_kwargs = backend._client.messages.create.call_args[1]
    assert "stream" not in call_kwargs
    assert call_kwargs["extra_body"] == {"foo": 1}


def test_chat_extra_body_left_unchanged(mock_anthropic: Any, mock_lg: Logger) -> None:
    """Taking response_format out of extra_body leaves the caller's dict alone."""
    backend = _make_backend(mock_anthropic, mock_lg)
    backend._client.messages.create.return_value = _mock_response()
    extra = {"extra_body": {"foo": 1, "response_format": _JSON_FORMAT}}
    before = copy.deepcopy(extra)
    request = ChatRequest(messages=[{"role": "user", "content": "hi"}], extra=extra)
    backend.chat(request)

    assert extra == before


def test_chat_output_config_in_extra_body_merges(
    mock_anthropic: Any, mock_lg: Logger
) -> None:
    """An output_config in extra_body joins the computed effort and format."""
    backend = _make_backend(mock_anthropic, mock_lg)
    mock_anthropic.transform_schema = lambda s: s
    backend._client.messages.create.return_value = _mock_response()
    extra = {"response_format": _JSON_FORMAT, "extra_body": {"output_config": {"x": 1}}}
    request = ChatRequest(
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="high",
        extra=extra,
    )
    backend.chat(request)

    call_kwargs = backend._client.messages.create.call_args[1]
    assert call_kwargs["output_config"] == {
        "x": 1,
        "effort": "high",
        "format": {"type": "json_schema", "schema": _NAME_SCHEMA},
    }
    assert "extra_body" not in call_kwargs


@pytest.mark.parametrize(
    ("level", "sent"),
    [
        ("high", {"type": "adaptive", "display": "summarized"}),
        (None, {"type": "custom"}),
    ],
)
def test_chat_thinking_in_extra_body_same_rule(
    mock_anthropic: Any, mock_lg: Logger, level: str | None, sent: dict[str, Any]
) -> None:
    """A level wins over the caller's thinking; without one, the caller's is sent."""
    backend = _make_backend(mock_anthropic, mock_lg)
    backend._client.messages.create.return_value = _mock_response()
    request = ChatRequest(
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort=level,  # type: ignore[arg-type]
        extra={"extra_body": {"thinking": {"type": "custom"}}},
    )
    backend.chat(request)

    call_kwargs = backend._client.messages.create.call_args[1]
    assert call_kwargs["thinking"] == sent
    assert "extra_body" not in call_kwargs


def test_chat_adapter_param_ignored(mock_anthropic: Any, mock_lg: Logger) -> None:
    """Adapter param is silently ignored for Anthropic."""
    backend = _make_backend(mock_anthropic, mock_lg)
    backend._client.messages.create.return_value = _mock_response()
    # Should not raise even though Anthropic doesn't support adapters
    request = ChatRequest(
        messages=[{"role": "user", "content": "hi"}], adapter="my-adapter"
    )
    result = backend.chat(request)
    assert result.content == "hello"


def test_chat_propagates_connection_error(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    backend._client.messages.create.side_effect = mock_anthropic.APIConnectionError(
        "boom"
    )
    request = ChatRequest(messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(BackendUnavailableError):
        backend.chat(request)


def test_chat_propagates_timeout_error(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    backend._client.messages.create.side_effect = mock_anthropic.APITimeoutError(
        "timeout"
    )
    request = ChatRequest(messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(BackendTimeoutError):
        backend.chat(request)


def test_chat_propagates_status_error(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    err = mock_anthropic.APIStatusError("boom")
    err.message = "boom"
    err.status_code = 503
    backend._client.messages.create.side_effect = err
    request = ChatRequest(messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(BackendRequestError) as exc_info:
        backend.chat(request)
    assert exc_info.value.status_code == 503


# ---------------------------------------------------------------------------
# chat_async()
# ---------------------------------------------------------------------------


def test_chat_async_success(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)

    async def fake_create(**kwargs: Any) -> Any:
        return _mock_response()

    async_client = mock_anthropic.AsyncAnthropic.return_value
    async_client.messages.create = fake_create

    request = ChatRequest(messages=[{"role": "user", "content": "hi"}])
    result = asyncio.run(backend.chat_async(request))
    assert result.content == "hello"


def test_chat_async_propagates_connection_error(
    mock_anthropic: Any, mock_lg: Logger
) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)

    async def fake_create(**kwargs: Any) -> Any:
        raise mock_anthropic.APIConnectionError("boom")

    async_client = mock_anthropic.AsyncAnthropic.return_value
    async_client.messages.create = fake_create

    request = ChatRequest(messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(BackendUnavailableError):
        asyncio.run(backend.chat_async(request))


def test_chat_async_propagates_timeout(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)

    async def fake_create(**kwargs: Any) -> Any:
        raise mock_anthropic.APITimeoutError("timeout")

    async_client = mock_anthropic.AsyncAnthropic.return_value
    async_client.messages.create = fake_create

    request = ChatRequest(messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(BackendTimeoutError):
        asyncio.run(backend.chat_async(request))


def test_chat_async_propagates_status_error(
    mock_anthropic: Any, mock_lg: Logger
) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)

    async def fake_create(**kwargs: Any) -> Any:
        err = mock_anthropic.APIStatusError("boom")
        err.message = "bad"
        err.status_code = 500
        raise err

    async_client = mock_anthropic.AsyncAnthropic.return_value
    async_client.messages.create = fake_create

    request = ChatRequest(messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(BackendRequestError):
        asyncio.run(backend.chat_async(request))


# ---------------------------------------------------------------------------
# Streaming - sync
# ---------------------------------------------------------------------------


class _FakeSyncStream:
    """Mock sync stream supporting the context manager + iteration protocol."""

    def __init__(self, events: list[Any], final_message: Any) -> None:
        self._events = events
        self._final_message = final_message

    def __enter__(self) -> _FakeSyncStream:
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def __iter__(self) -> Any:
        return iter(self._events)

    def get_final_message(self) -> Any:
        return self._final_message


def _delta_event(text: str) -> Any:
    event = MagicMock()
    event.type = "content_block_delta"
    delta = MagicMock()
    delta.type = "text_delta"
    delta.text = text
    event.delta = delta
    return event


def test_chat_stream_yields_text(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    events = [_delta_event("hello "), _delta_event("world")]
    final = _mock_response(stop_reason="end_turn")
    backend._client.messages.stream.return_value = _FakeSyncStream(events, final)

    request = ChatRequest(messages=[{"role": "user", "content": "hi"}])
    tokens = list(backend.chat_stream(request))
    assert tokens == ["hello ", "world"]
    assert backend.last_response is not None
    assert backend.last_response.content == "hello world"


def test_chat_stream_structured_output(mock_anthropic: Any, mock_lg: Logger) -> None:
    """Streaming sends output_config.format and returns the JSON text as content."""
    backend = _make_backend(mock_anthropic, mock_lg)
    mock_anthropic.transform_schema = lambda s: s
    events = [_delta_event('{"name": '), _delta_event('"Al"}')]
    final = _mock_response(stop_reason="end_turn")
    backend._client.messages.stream.return_value = _FakeSyncStream(events, final)

    request = ChatRequest(
        messages=[{"role": "user", "content": "hi"}],
        extra={"response_format": _JSON_FORMAT},
    )
    list(backend.chat_stream(request))

    stream_kwargs = backend._client.messages.stream.call_args[1]
    assert stream_kwargs["output_config"]["format"]["type"] == "json_schema"
    assert "tool_choice" not in stream_kwargs
    assert backend.last_response is not None
    assert backend.last_response.content == '{"name": "Al"}'
    assert backend.last_response.finish_reason == FinishReason.STOP


# ---------------------------------------------------------------------------
# Streaming - async
# ---------------------------------------------------------------------------


class _FakeAsyncStream:
    def __init__(self, events: list[Any], final_message: Any) -> None:
        self._events = events
        self._final_message = final_message

    async def __aenter__(self) -> _FakeAsyncStream:
        return self

    async def __aexit__(self, *args: Any) -> None:
        pass

    def __aiter__(self) -> _FakeAsyncStream:
        self._idx = 0
        return self

    async def __anext__(self) -> Any:
        if self._idx >= len(self._events):
            raise StopAsyncIteration
        event = self._events[self._idx]
        self._idx += 1
        return event

    async def get_final_message(self) -> Any:
        return self._final_message


def test_chat_stream_async_yields_text(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    events = [_delta_event("hi"), _delta_event(" there")]
    final = _mock_response(stop_reason="end_turn")
    async_client = mock_anthropic.AsyncAnthropic.return_value
    async_client.messages.stream.return_value = _FakeAsyncStream(events, final)

    request = ChatRequest(messages=[{"role": "user", "content": "hi"}])

    async def collect() -> list[str]:
        return [t async for t in backend.chat_stream_async(request)]

    tokens = asyncio.run(collect())
    assert tokens == ["hi", " there"]


# ---------------------------------------------------------------------------
# _process_stream_event branches
# ---------------------------------------------------------------------------


def test_process_stream_event_text_delta(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    from llm_infer.client.backends.providers.anthropic import _StreamState

    state = _StreamState()
    token = backend._process_stream_event(_delta_event("hi"), state)
    assert token == "hi"
    assert state.content_parts == ["hi"]


def test_process_stream_event_thinking_delta(
    mock_anthropic: Any, mock_lg: Logger
) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    from llm_infer.client.backends.providers.anthropic import _StreamState

    event = MagicMock()
    event.type = "content_block_delta"
    delta = MagicMock()
    delta.type = "thinking_delta"
    delta.thinking = "reasoning"
    event.delta = delta

    state = _StreamState()
    token = backend._process_stream_event(event, state)
    assert token is None
    assert state.thinking_parts == ["reasoning"]


def test_process_stream_event_no_delta(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    from llm_infer.client.backends.providers.anthropic import _StreamState

    event = MagicMock()
    event.type = "content_block_delta"
    event.delta = None

    state = _StreamState()
    assert backend._process_stream_event(event, state) is None


def test_process_stream_event_block_stop_tool_use(
    mock_anthropic: Any, mock_lg: Logger
) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    from llm_infer.client.backends.providers.anthropic import _StreamState

    event = MagicMock()
    event.type = "content_block_stop"
    block = MagicMock()
    block.type = "tool_use"
    block.id = "tc1"
    block.name = "my_func"
    block.input = {"x": 1}
    event.content_block = block

    state = _StreamState()
    backend._process_stream_event(event, state)
    assert len(state.tool_calls) == 1
    assert state.tool_calls[0].function.name == "my_func"


def test_process_stream_event_message_delta_usage(
    mock_anthropic: Any, mock_lg: Logger
) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    from llm_infer.client.backends.providers.anthropic import _StreamState

    event = MagicMock()
    event.type = "message_delta"
    usage = MagicMock()
    usage.input_tokens = 5
    usage.output_tokens = 3
    event.usage = usage

    state = _StreamState()
    backend._process_stream_event(event, state)
    assert state.usage is not None
    assert state.usage.prompt_tokens == 5


def test_process_stream_event_message_delta_no_usage(
    mock_anthropic: Any, mock_lg: Logger
) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    from llm_infer.client.backends.providers.anthropic import _StreamState

    event = MagicMock()
    event.type = "message_delta"
    event.usage = None

    state = _StreamState()
    backend._process_stream_event(event, state)
    assert state.usage is None


# ---------------------------------------------------------------------------
# _create_usage
# ---------------------------------------------------------------------------


def test_create_usage_none(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    assert backend._create_usage(None) is None


def test_create_usage_present(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    usage = MagicMock()
    usage.input_tokens = 10
    usage.output_tokens = 5
    result = backend._create_usage(usage)
    assert result is not None
    assert result.prompt_tokens == 10
    assert result.total_tokens == 15


def test_create_usage_message_delta_none_input(
    mock_anthropic: Any, mock_lg: Logger
) -> None:
    """Test _create_usage handles MessageDeltaUsage where input_tokens is None."""
    backend = _make_backend(mock_anthropic, mock_lg)
    usage = MagicMock()
    usage.input_tokens = None
    usage.output_tokens = 42
    result = backend._create_usage(usage)
    assert result is not None
    assert result.prompt_tokens == 0
    assert result.completion_tokens == 42
    assert result.total_tokens == 42


# ---------------------------------------------------------------------------
# _create_tool_call
# ---------------------------------------------------------------------------


def test_create_tool_call_dict_input(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    block = MagicMock()
    block.id = "tc1"
    block.name = "f"
    block.input = {"arg": 1}
    tc = backend._create_tool_call(block)
    assert tc.id == "tc1"
    assert tc.function.name == "f"
    # Dict input gets serialized to JSON string
    assert json.loads(tc.function.arguments) == {"arg": 1}


def test_create_tool_call_string_input(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    block = MagicMock()
    block.id = "tc1"
    block.name = "f"
    block.input = '{"already": "json"}'
    tc = backend._create_tool_call(block)
    assert tc.function.arguments == '{"already": "json"}'


# ---------------------------------------------------------------------------
# _StreamState.to_response
# ---------------------------------------------------------------------------


def test_stream_state_to_response_basic(mock_anthropic: Any, mock_lg: Logger) -> None:
    _make_backend(mock_anthropic, mock_lg)
    from llm_infer.client.backends.providers.anthropic import _StreamState

    state = _StreamState()
    state.content_parts = ["hello ", "world"]
    state.thinking_parts = ["reasoning"]
    state.finish_reason = FinishReason.STOP

    resp = state.to_response("test-model")
    assert resp.content == "hello world"
    assert resp.reasoning == "reasoning"
    assert resp.model == "test-model"


def test_stream_state_to_response_no_thinking(
    mock_anthropic: Any, mock_lg: Logger
) -> None:
    _make_backend(mock_anthropic, mock_lg)
    from llm_infer.client.backends.providers.anthropic import _StreamState

    state = _StreamState()
    state.content_parts = ["text"]
    resp = state.to_response("model")
    assert resp.reasoning is None


# ---------------------------------------------------------------------------
# close() / aclose() / _get_async_client
# ---------------------------------------------------------------------------


def test_close_calls_client_close(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    backend.close()
    backend._client.close.assert_called_once()


def test_aclose_no_async_client(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    asyncio.run(backend.aclose())
    backend._client.close.assert_called_once()


def test_aclose_with_async_client(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)

    async def fake_close() -> None:
        return None

    async def run() -> None:
        # Trigger async client creation on this loop
        backend._get_async_client().close = fake_close
        await backend.aclose()

    asyncio.run(run())
    backend._client.close.assert_called_once()
    assert len(backend._async_clients) == 0  # Reset after close


def test_get_async_client_lazy_init(mock_anthropic: Any, mock_lg: Logger) -> None:
    backend = _make_backend(mock_anthropic, mock_lg)
    assert len(backend._async_clients) == 0

    async def run() -> None:
        client = backend._get_async_client()
        assert client is not None
        # Subsequent call returns same instance
        assert backend._get_async_client() is client

    asyncio.run(run())
