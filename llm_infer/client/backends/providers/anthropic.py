# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Anthropic Claude backend implementation.

This backend uses the official Anthropic Python SDK to interact with Claude
models. It requires the anthropic package to be installed:

    pip install 'llm-infer[anthropic]'

Key differences from OpenAI-compatible backends:
- System messages are passed as a separate parameter, not in messages
- Reasoning uses adaptive thinking, its level the API's effort
- response_format becomes the API's structured output (output_config.format)
- temperature, top_p and top_k are not sent: the API rejects them
- Tool calling uses Anthropic's native format
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Generator,
    Iterator,
)
from contextlib import asynccontextmanager, contextmanager
from typing import TYPE_CHECKING, Any, Literal

from appinfra import Envelope
from appinfra.log import Logger

from ....schemas.openai import (
    ChatCompletionUsage,
    FinishReason,
    FunctionCall,
    PromptTokensDetails,
    ToolCall,
)
from ...errors import (
    BackendRequestError,
    BackendTimeoutError,
    BackendUnavailableError,
)
from ...types import ChatRequest, ChatResponse, ResponseHolder
from ..base import Backend
from ..context import BackendContext
from ..loop_clients import LoopClients
from ..mixins import AsyncRequestTrackingMixin
from ..provider import Provider

if TYPE_CHECKING:
    import anthropic
    import httpx2

ApiKeyHeader = Literal["authorization", "x-api-key"]

# API version 2026-10-21 rejects these on every model, even at their defaults
_SAMPLING_KEYS = ("temperature", "top_p", "top_k")

# The HTTP status the API documents for each error type
_ERROR_TYPE_STATUS: dict[str, int] = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "conflict_error": 409,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "timeout_error": 504,
    "overloaded_error": 529,
}


def _error_status(error: anthropic.APIStatusError) -> int | None:
    """The HTTP status of an error; None for a stream error of an unknown type."""
    if error.status_code >= 400:
        return error.status_code
    # An error event in a stream: the response had already started with a 200
    return _ERROR_TYPE_STATUS.get(error.type or "")


async def _close_async(client: anthropic.AsyncAnthropic) -> None:
    """Close an async client of one event loop."""
    await client.close()


def _x_api_key_auth(key: str) -> Callable[[httpx2.Request], httpx2.Request]:
    """An httpx2 auth that moves ``Bearer <key>``, and no other credential, to X-Api-Key."""
    bearer = f"Bearer {key}"

    def auth(request: httpx2.Request) -> httpx2.Request:
        if request.headers.get("Authorization") == bearer:
            del request.headers["Authorization"]
            request.headers["X-Api-Key"] = key
        return request

    return auth


class AnthropicBackend(AsyncRequestTrackingMixin, Backend):
    """Backend for Anthropic Claude API.

    This backend uses the official Anthropic SDK. It translates between
    the common Backend interface and Anthropic's native API format.

    Requires: pip install 'llm-infer[anthropic]'

    Example:
        # Sync usage
        with AnthropicBackend(api_key="sk-ant-...") as backend:
            response = backend.chat([{"role": "user", "content": "Hello"}])
            print(response.content)

        # Async streaming
        async with AnthropicBackend() as backend:
            async for token in backend.chat_stream_async(messages):
                print(token, end="")

    Note:
        - System messages should be passed via the `system` parameter,
          not in the messages list.
        - adapter is not supported (Anthropic-specific feature).
        - reasoning_effort "none" turns thinking off; any other level turns on
          adaptive thinking at that effort ("minimal" runs as "low").
    """

    def __init__(
        self,
        lg: Logger,
        name: str,
        ctx: BackendContext | None = None,
        default_model: str | None = None,
        api_key: str | Envelope | None = None,
        base_url: str | None = None,
        max_tokens: int = 4096,
        api_key_header: str = "authorization",
    ) -> None:
        """Initialize the backend.

        Args:
            lg: Logger instance.
            name: Backend name (for discovery/routing).
            ctx: Backend context with rate limiter, backoff, and timeouts.
            default_model: Default model if not specified per-request.
            api_key: API key (``str`` or ``Envelope``) for authentication.
                Stored internally as ``Envelope`` and revealed only when
                constructing the underlying Anthropic SDK client. ``None``
                lets the SDK fall back to the ``ANTHROPIC_API_KEY`` env var.
            base_url: Base URL override (for proxies).
            max_tokens: Default max tokens for responses.
            api_key_header: Header the key is sent in, any case: ``authorization``
                (``Bearer``, the SDK's) or ``x-api-key``, for a gateway at
                ``base_url`` that reads only that one.
        """
        header = _parse_api_key_header(api_key_header)
        super().__init__(lg, name, ctx, default_model)
        try:
            import anthropic as anthropic_module
        except ImportError as e:
            raise ImportError(
                "anthropic package not installed. "
                "Install with: pip install 'llm-infer[anthropic]'"
            ) from e

        self._anthropic = anthropic_module
        self._max_tokens = max_tokens
        self._last_response: ChatResponse | None = None
        self._api_key = Envelope.optional(api_key)
        self._base_url = base_url
        self._api_key_header = header

        # Sync client created eagerly. Reveal only at the SDK ctor call.
        self._client: anthropic.Anthropic = anthropic_module.Anthropic(
            base_url=base_url,
            timeout=self._ctx.request_timeout,
            **self._client_kwargs(anthropic_module.DefaultHttpxClient),
        )
        self._async_clients = LoopClients(lg, self._new_async_client, _close_async)
        self._init_async_tracking()

    @property
    def last_response(self) -> ChatResponse | None:
        """Last response with usage stats."""
        return self._last_response

    @property
    def provider(self) -> str:
        """Provider for this backend (always anthropic)."""
        return Provider.ANTHROPIC.value

    # =========================================================================
    # Sync methods
    # =========================================================================

    def chat(self, request: ChatRequest) -> ChatResponse:
        """Send a non-streaming chat completion request (sync)."""
        request_kwargs = self._prepare_request(request)
        with self._handle_errors():
            response = self._client.messages.create(**request_kwargs)
        result = self._parse_response(response, request.model or self.default_model)
        self._last_response = result
        return result

    def chat_stream(
        self, request: ChatRequest, holder: ResponseHolder | None = None
    ) -> Iterator[str]:
        """Send a streaming chat completion request (sync)."""
        request_kwargs = self._prepare_request(request)
        state = _StreamState()
        with (
            self._handle_errors(),
            self._client.messages.stream(**request_kwargs) as stream,
        ):
            for event in stream:
                token = self._process_stream_event(event, state)
                if token:
                    yield token
            self._finalize_stream_state(state, stream.get_final_message())
        response = state.to_response(request.model or self.default_model, self.provider)
        self._last_response = response
        if holder is not None:
            holder.value = response

    # =========================================================================
    # Async methods
    # =========================================================================

    async def chat_async(self, request: ChatRequest) -> ChatResponse:
        """Send a non-streaming chat completion request (async)."""
        request_kwargs = self._prepare_request(request)
        self._acquire_async_request()
        try:
            client = self._get_async_client()
            async with self._handle_errors_async():
                response = await client.messages.create(**request_kwargs)
            result = self._parse_response(response, request.model or self.default_model)
            self._last_response = result
            return result
        finally:
            self._release_async_request()

    async def chat_stream_async(
        self, request: ChatRequest, holder: ResponseHolder | None = None
    ) -> AsyncIterator[str]:
        """Send a streaming chat completion request (async)."""
        request_kwargs = self._prepare_request(request)
        state = _StreamState()
        self._acquire_async_request()
        try:
            client = self._get_async_client()
            async with (
                self._handle_errors_async(),
                client.messages.stream(**request_kwargs) as stream,
            ):
                async for event in stream:
                    token = self._process_stream_event(event, state)
                    if token:
                        yield token
                self._finalize_stream_state(state, await stream.get_final_message())
            response = state.to_response(
                request.model or self.default_model, self.provider
            )
            self._last_response = response
            if holder is not None:
                holder.value = response
        finally:
            self._release_async_request()

    # =========================================================================
    # Resource management
    # =========================================================================

    def _revealed_api_key(self) -> str | None:
        """Reveal the stored api_key for SDK client construction."""
        return self._api_key.reveal() if self._api_key is not None else None

    def _get_async_client(self) -> anthropic.AsyncAnthropic:
        """The running event loop's async client, created on its first use."""
        return self._async_clients.get()

    def _new_async_client(self) -> anthropic.AsyncAnthropic:
        """Build an async client. Reveal only at the SDK ctor call."""
        return self._anthropic.AsyncAnthropic(
            base_url=self._base_url,
            timeout=self._ctx.request_timeout,
            **self._client_kwargs(self._anthropic.DefaultAsyncHttpxClient),
        )

    def _client_kwargs(self, http_client_cls: Any) -> dict[str, Any]:
        """SDK client kwargs for the key: sent in X-Api-Key, when configured to.

        Raises:
            ValueError: x-api-key with no API key, configured or in the environment.
        """
        if self._api_key_header == "authorization":
            return {"api_key": self._revealed_api_key()}
        # One trimmed key for both the SDK and the hook, so the header the SDK builds is
        # exactly the "Bearer <key>" the hook moves
        key = (
            self._revealed_api_key() or os.environ.get("ANTHROPIC_API_KEY") or ""
        ).strip()
        if not key:
            raise ValueError(
                "api_key_header x-api-key needs an API key (api_key or ANTHROPIC_API_KEY)"
            )
        # Redirects keep X-Api-Key across origins (only Authorization is dropped), and the
        # Messages API never redirects: following none keeps the key on the configured host.
        http_client = http_client_cls(auth=_x_api_key_auth(key), follow_redirects=False)
        return {"api_key": key, "http_client": http_client}

    def close(self) -> None:
        """Close sync client."""
        self._client.close()

    async def aclose(self) -> None:
        """Close all clients (sync and async).

        Waits for any in-flight async requests to complete before closing.
        New requests will fail immediately once close is requested. Async
        clients of other event loops are closed as ``LoopClients.aclose``
        describes.
        """
        await self._drain_async_requests()
        self._client.close()
        await self._async_clients.aclose()

    @contextmanager
    def _handle_errors(self) -> Generator[None, None, None]:
        """Context manager to translate Anthropic exceptions to backend errors."""
        if self._ctx.rate_limiter is not None:
            self._ctx.rate_limiter.next()
        try:
            yield
        # First: a subclass of APIConnectionError
        except self._anthropic.APITimeoutError as e:
            raise BackendTimeoutError(
                f"Request timed out after {self._ctx.request_timeout}s"
            ) from e
        except self._anthropic.APIConnectionError as e:
            raise BackendUnavailableError("Failed to connect to Anthropic API") from e
        except self._anthropic.APIStatusError as e:
            raise BackendRequestError(
                f"Anthropic API error: {e.message}", status_code=_error_status(e)
            ) from e

    @asynccontextmanager
    async def _handle_errors_async(self) -> AsyncGenerator[None, None]:
        """Async context manager to translate Anthropic exceptions to backend errors."""
        if self._ctx.rate_limiter is not None:
            await asyncio.to_thread(self._ctx.rate_limiter.next)
        try:
            yield
        # First: a subclass of APIConnectionError
        except self._anthropic.APITimeoutError as e:
            raise BackendTimeoutError(
                f"Request timed out after {self._ctx.request_timeout}s"
            ) from e
        except self._anthropic.APIConnectionError as e:
            raise BackendUnavailableError("Failed to connect to Anthropic API") from e
        except self._anthropic.APIStatusError as e:
            raise BackendRequestError(
                f"Anthropic API error: {e.message}", status_code=_error_status(e)
            ) from e

    # =========================================================================
    # Request preparation
    # =========================================================================

    def _prepare_request(self, request: ChatRequest) -> dict[str, Any]:
        """Prepare request kwargs for Anthropic API.

        ChatRequest.temperature is not sent, nor are sampling keys in extra.

        Raises:
            ValueError: If response_format asks for what the API can't produce.
        """
        request_kwargs: dict[str, Any] = {
            "model": request.model or self.default_model,
            "messages": self._convert_messages(request.messages),
            "max_tokens": request.max_tokens or self._max_tokens,
        }
        if request.system:
            request_kwargs["system"] = self._make_cached_system(request.system)
        if request.tools:
            request_kwargs["tools"] = self._convert_tools_with_cache(request.tools)
        if request.tool_choice:
            self._apply_tool_choice(request_kwargs, request.tool_choice)
        self._apply_extra(request_kwargs, request)
        return request_kwargs

    def _apply_extra(
        self, request_kwargs: dict[str, Any], request: ChatRequest
    ) -> None:
        """Add extra, reasoning and response_format to the request kwargs."""
        extra = dict(request.extra) if request.extra else {}
        effort = _resolve_reasoning_effort(request.reasoning_effort, extra)
        output_format = self._output_format(_take_extra_key(extra, "response_format"))
        # The method (chat or chat_stream) picks the response mode, not stream
        for key in (*_SAMPLING_KEYS, "stream"):
            _take_extra_key(extra, key)
        # Taken from both places so extra_body can't replace what is built below
        thinking = _take_extra_key(extra, "thinking")
        output_config = dict(_take_extra_key(extra, "output_config") or {})

        request_kwargs.update({k: v for k, v in extra.items() if v is not None})
        if thinking is not None:
            request_kwargs["thinking"] = thinking
        _apply_reasoning(request_kwargs, output_config, effort)
        if output_format is not None:
            output_config["format"] = output_format
        if output_config:
            request_kwargs["output_config"] = output_config

    def _convert_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert messages to Anthropic format.

        Consecutive tool messages are merged into a single user message with
        multiple tool_result content blocks, as required by Anthropic's API.
        """
        result: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "")
            if role == "system":
                continue  # System messages passed via system param
            converted = self._convert_single_message(msg)
            if converted:
                # Merge consecutive user messages containing tool_result blocks
                if (
                    result
                    and converted["role"] == "user"
                    and result[-1]["role"] == "user"
                    and isinstance(converted.get("content"), list)
                    and isinstance(result[-1].get("content"), list)
                    and all(
                        b.get("type") == "tool_result" for b in converted["content"]
                    )
                    and all(
                        b.get("type") == "tool_result" for b in result[-1]["content"]
                    )
                ):
                    result[-1]["content"].extend(converted["content"])
                else:
                    result.append(converted)
        return result

    def _convert_single_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Convert a single message to Anthropic format."""
        role = msg.get("role", "")
        content = msg.get("content", "")

        if role == "tool":
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.get("tool_call_id", ""),
                        "content": content,
                    }
                ],
            }
        if role == "assistant" and msg.get("tool_calls"):
            return self._convert_assistant_with_tools(msg, content)
        return {"role": role, "content": content}

    def _convert_assistant_with_tools(
        self, msg: dict[str, Any], content: str
    ) -> dict[str, Any]:
        """Convert assistant message with tool calls."""
        content_blocks: list[dict[str, Any]] = []
        if content:
            content_blocks.append({"type": "text", "text": content})
        for tc in msg["tool_calls"]:
            # Parse arguments from JSON string to dict for Anthropic
            args_raw = tc.get("function", {}).get("arguments", "{}")
            args_parsed: dict[str, Any]
            if args_raw is None:
                args_parsed = {}
            elif isinstance(args_raw, str):
                try:
                    args_parsed = json.loads(args_raw) if args_raw else {}
                except json.JSONDecodeError:
                    args_parsed = {}
            else:
                args_parsed = args_raw
            content_blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.get("id", ""),
                    "name": tc.get("function", {}).get("name", ""),
                    "input": args_parsed,
                }
            )
        return {"role": "assistant", "content": content_blocks}

    def _convert_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert OpenAI-style tools to Anthropic format."""
        result = []
        for tool in tools:
            if tool.get("type") == "function":
                func = tool.get("function", {})
                result.append(
                    {
                        "name": func.get("name", ""),
                        "description": func.get("description", ""),
                        "input_schema": func.get("parameters", {}),
                    }
                )
        return result

    def _make_cached_system(self, system: str) -> list[dict[str, Any]]:
        """Convert system prompt to content block list with cache_control."""
        return [
            {
                "type": "text",
                "text": system,
                "cache_control": {"type": "ephemeral"},
            }
        ]

    def _convert_tools_with_cache(
        self, tools: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Convert tools to Anthropic format with cache_control on last tool."""
        result = self._convert_tools(tools)
        if result:
            result[-1]["cache_control"] = {"type": "ephemeral"}
        return result

    def _apply_tool_choice(
        self, request_kwargs: dict[str, Any], tool_choice: str | dict[str, Any]
    ) -> None:
        """Apply tool_choice to request kwargs."""
        if tool_choice == "auto":
            request_kwargs["tool_choice"] = {"type": "auto"}
        elif tool_choice == "none":
            request_kwargs.pop("tools", None)
        elif tool_choice == "required":
            request_kwargs["tool_choice"] = {"type": "any"}
        elif isinstance(tool_choice, dict) and "function" in tool_choice:
            request_kwargs["tool_choice"] = {
                "type": "tool",
                "name": tool_choice["function"].get("name", ""),
            }

    def _output_format(
        self, response_format: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Map an OpenAI-style response_format to output_config.format.

        The schema goes through the SDK's transform_schema, which closes every
        object (additionalProperties: false) and moves the constraints the API
        doesn't enforce into descriptions. The schema is always enforced: the
        API has no non-strict mode, so ``strict`` is ignored, and ``name`` is not
        sent.

        Raises:
            ValueError: For json_object, or json_schema without a schema or with
                an object that allows keys it does not list.
        """
        format_type = (response_format or {}).get("type", "text")
        if format_type == "text":
            return None
        if format_type != "json_schema":
            raise ValueError(
                f"response_format type {format_type!r} is not supported by "
                "Anthropic; use json_schema with a schema"
            )
        schema = (response_format or {}).get("json_schema", {}).get("schema")
        if not schema:
            raise ValueError("response_format json_schema needs a schema")
        if open_objects := list(_find_open_objects(schema)):
            raise ValueError(
                "response_format schema has an object that allows keys it does not "
                "list, which Anthropic would leave out of the reply, at "
                f"{', '.join(open_objects)}; list the keys, or use an array of "
                "key/value objects"
            )
        return {
            "type": "json_schema",
            "schema": self._anthropic.transform_schema(schema),
        }

    # =========================================================================
    # Response parsing
    # =========================================================================

    def _parse_response(self, response: Any, model: str | None) -> ChatResponse:
        """Parse Anthropic response to ChatResponse."""
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for block in response.content:
            self._parse_content_block(block, content_parts, thinking_parts, tool_calls)

        finish_reason = self._map_stop_reason(response.stop_reason)

        raw = None
        if hasattr(response, "model_dump"):
            raw = response.model_dump()

        return ChatResponse(
            content="".join(content_parts),
            usage=self._create_usage(getattr(response, "usage", None)),
            finish_reason=finish_reason,
            model=response.model or model,
            provider=self.provider,
            raw=raw,
            reasoning="".join(thinking_parts) if thinking_parts else None,
            tool_calls=tool_calls or None,
        )

    def _parse_content_block(
        self,
        block: Any,
        content_parts: list[str],
        thinking_parts: list[str],
        tool_calls: list[ToolCall],
    ) -> None:
        """Append a response content block to the part it belongs to."""
        if block.type == "text":
            content_parts.append(block.text)
        elif block.type == "thinking":
            thinking_parts.append(block.thinking)
        elif block.type == "tool_use":
            tool_calls.append(self._create_tool_call(block))

    def _create_tool_call(self, block: Any) -> ToolCall:
        """Create a ToolCall from an Anthropic tool_use block."""
        return ToolCall(
            id=block.id,
            type="function",
            function=FunctionCall(
                name=block.name,
                arguments=block.input
                if isinstance(block.input, str)
                else json.dumps(block.input),
            ),
        )

    def _create_usage(self, usage: Any) -> ChatCompletionUsage | None:
        """Create ChatCompletionUsage from Anthropic usage."""
        if usage is None:
            return None

        prompt_details = None
        cache_read = getattr(usage, "cache_read_input_tokens", None)
        if isinstance(cache_read, int) and cache_read > 0:
            prompt_details = PromptTokensDetails(cached_tokens=cache_read)

        input_tokens = getattr(usage, "input_tokens", None) or 0
        output_tokens = getattr(usage, "output_tokens", None) or 0

        return ChatCompletionUsage(
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            prompt_tokens_details=prompt_details,
        )

    # =========================================================================
    # Stream processing
    # =========================================================================

    def _process_stream_event(self, event: Any, state: _StreamState) -> str | None:
        """Process a single stream event, returning text delta if present."""
        event_type = getattr(event, "type", None)

        if event_type == "content_block_delta":
            return self._process_delta(event, state)
        if event_type == "content_block_stop":
            self._process_block_stop(event, state)
        elif event_type == "message_delta":
            # Capture usage from message_delta events (authoritative source)
            usage = getattr(event, "usage", None)
            if usage:
                state.usage = self._create_usage(usage)
        return None

    def _process_delta(self, event: Any, state: _StreamState) -> str | None:
        """Process a content_block_delta event."""
        delta = getattr(event, "delta", None)
        if not delta:
            return None

        delta_type = getattr(delta, "type", None)
        if delta_type == "text_delta":
            text = getattr(delta, "text", "")
            state.content_parts.append(text)
            return text
        if delta_type == "thinking_delta":
            state.thinking_parts.append(getattr(delta, "thinking", ""))
        return None

    def _process_block_stop(self, event: Any, state: _StreamState) -> None:
        """Process a content_block_stop event."""
        block = getattr(event, "content_block", None)
        if block and getattr(block, "type", None) == "tool_use":
            state.tool_calls.append(self._create_tool_call(block))

    def _finalize_stream_state(self, state: _StreamState, final_message: Any) -> None:
        """Finalize stream state with usage and finish reason."""
        if final_message:
            # Prefer usage from message_delta events (already captured in state.usage)
            # Fall back to final_message.usage only if not captured during streaming
            if state.usage is None:
                state.usage = self._create_usage(getattr(final_message, "usage", None))
            state.finish_reason = self._map_stop_reason(final_message.stop_reason)
            if hasattr(final_message, "model_dump"):
                state.raw = final_message.model_dump()

    def _map_stop_reason(self, stop_reason: str | None) -> FinishReason | str | None:
        """Map Anthropic stop_reason to FinishReason; unknown values pass through."""
        if stop_reason is None:
            return None
        mapping = {
            "end_turn": FinishReason.STOP,
            "stop_sequence": FinishReason.STOP,
            "max_tokens": FinishReason.LENGTH,
            "tool_use": FinishReason.TOOL_CALLS,
        }
        return mapping.get(stop_reason, stop_reason)


def _parse_api_key_header(value: str) -> ApiKeyHeader:
    """The api_key_header setting, in any case, as its lowercase name.

    Raises:
        ValueError: Neither authorization nor x-api-key.
    """
    header = value.lower()
    if header == "x-api-key":
        return "x-api-key"
    if header == "authorization":
        return "authorization"
    raise ValueError(
        "api_key_header must be 'authorization' or 'x-api-key' (any case), "
        f"got {value!r}"
    )


def _take_extra_key(extra: dict[str, Any], key: str) -> Any:
    """Remove key from extra and its extra_body; return its value, top level first.

    The SDK gets neither copy. A top-level key wins over one in extra_body, as
    on OpenAI-compatible backends; the caller's extra_body is never changed.
    """
    value = extra.pop(key, None)
    body = extra.get("extra_body")
    if isinstance(body, dict) and key in body:
        body = dict(body)
        nested = body.pop(key)
        if body:
            extra["extra_body"] = body
        else:
            del extra["extra_body"]
        if value is None:
            value = nested
    return value


def _find_open_objects(schema: Any, at: str = "#") -> Iterator[str]:
    """Yield the place in schema of each open object transform_schema would close."""
    if not isinstance(schema, dict):
        return
    if _is_open_object(schema):
        yield at
    # the keywords transform_schema recurses into; it turns others into description text
    for key in ("$defs", "properties"):
        for name, sub in (schema.get(key) or {}).items():
            yield from _find_open_objects(sub, f"{at}/{key}/{name}")
    for key in ("anyOf", "oneOf", "allOf"):
        for i, sub in enumerate(schema.get(key) or []):
            yield from _find_open_objects(sub, f"{at}/{key}/{i}")
    yield from _find_open_objects(schema.get("items"), f"{at}/items")


def _is_open_object(schema: dict[str, Any]) -> bool:
    """Whether schema is an object that asks for keys it does not list."""
    types = schema.get("type")
    if "object" not in (types if isinstance(types, list) else [types]):
        return False
    if schema.get("patternProperties"):
        return True
    additional = schema.get("additionalProperties")
    if additional is None:
        # JSON Schema's default allows more keys, but a schema with properties
        # that says nothing (any plain Pydantic model) does not ask for them
        return "properties" not in schema
    return additional is not False


def _resolve_reasoning_effort(typed: str | None, extra: dict[str, Any]) -> Any:
    """Return the request's level: typed if set, else extra's; remove it from extra."""
    effort = _take_extra_key(extra, "reasoning_effort")
    return typed if typed is not None else effort


def _apply_reasoning(
    request_kwargs: dict[str, Any], output_config: dict[str, Any], effort: Any
) -> None:
    """Set thinking and output_config.effort for a reasoning level.

    "none" turns thinking off, which models that always think reject. Other
    levels run adaptive thinking with a summary returned, so the response
    carries reasoning; the API has no "minimal", so it runs as "low".
    """
    if effort is None:
        return
    if effort == "none":
        request_kwargs["thinking"] = {"type": "disabled"}
        return
    request_kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
    output_config["effort"] = "low" if effort == "minimal" else effort


class _StreamState:
    """Accumulates state while processing stream events."""

    def __init__(self) -> None:
        self.content_parts: list[str] = []
        self.thinking_parts: list[str] = []
        self.tool_calls: list[ToolCall] = []
        self.usage: ChatCompletionUsage | None = None
        self.finish_reason: FinishReason | str | None = None
        self.raw: dict[str, Any] | None = None

    def to_response(
        self, model: str | None, provider: str | None = None
    ) -> ChatResponse:
        """Convert accumulated state to ChatResponse."""
        return ChatResponse(
            content="".join(self.content_parts),
            usage=self.usage,
            finish_reason=self.finish_reason,
            model=model,
            provider=provider,
            raw=self.raw,
            reasoning="".join(self.thinking_parts) if self.thinking_parts else None,
            tool_calls=self.tool_calls or None,
        )
