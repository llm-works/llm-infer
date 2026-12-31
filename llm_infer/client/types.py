# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Type definitions for the LLM client.

This module defines the request/response types for the client, including
llm-infer specific extensions like tool calls and adapter info.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..schemas.openai import (
    ChatCompletionUsage,
    FinishReason,
    ReasoningEffort,
    ToolCall,
)
from .backends.provider import Provider

__all__ = [
    "AdapterInfo",
    "ChatRequest",
    "ChatResponse",
    "ChatStream",
    "ChatStreamSync",
    "LLMCallbacks",
    "Provider",
    "ResponseHolder",
    "SendContext",
    "SendResult",
]


@runtime_checkable
class ChatStream(Protocol):
    """Protocol for async chat streams with response access.

    Any async iterable that yields string tokens and provides a `response`
    property satisfies this protocol. Use in type hints for streaming APIs.

    Example:
        async def process(stream: ChatStream) -> None:
            async for token in stream:
                print(token, end="")
            print(f"Tokens: {stream.response.usage.total_tokens}")
    """

    def __aiter__(self) -> ChatStream: ...
    async def __anext__(self) -> str: ...

    @property
    def response(self) -> ChatResponse | None:
        """The ChatResponse after stream completes. None while streaming."""
        ...


@runtime_checkable
class ChatStreamSync(Protocol):
    """Protocol for sync chat streams with response access.

    Any iterable that yields string tokens and provides a `response`
    property satisfies this protocol. Use in type hints for streaming APIs.

    Example:
        def process(stream: ChatStreamSync) -> None:
            for token in stream:
                print(token, end="")
            print(f"Tokens: {stream.response.usage.total_tokens}")
    """

    def __iter__(self) -> ChatStreamSync: ...
    def __next__(self) -> str: ...

    @property
    def response(self) -> ChatResponse | None:
        """The ChatResponse after stream completes. None while streaming."""
        ...


def _gen_req_id() -> str:
    """Generate an 8-char request ID for log correlation."""
    return uuid.uuid4().hex[:8]


@dataclass
class ChatRequest:
    """Request for a chat completion.

    Captures the parameters sent to a chat endpoint. Used for logging,
    debugging, and strategy inspection.

    Attributes:
        messages: List of chat messages.
        model: Model to use.
        system: System prompt.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens to generate.
        tools: Tool definitions for function calling.
        tool_choice: Control tool use.
        reasoning_effort: Reasoning level; "none" turns reasoning off.
        adapter: LoRA adapter name.
        extra: Backend-specific parameters.
        context: User-provided context passed to callbacks (cost tracking, tracing).
        id: Framework-assigned request ID for log correlation.
    """

    messages: list[dict[str, Any]]
    model: str | None = None
    system: str | None = None
    temperature: float = 1.0
    max_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    reasoning_effort: ReasoningEffort | None = None
    adapter: str | None = None
    extra: dict[str, Any] | None = None
    context: dict[str, Any] | None = None
    # Assigned by the framework for log correlation. Do not set manually.
    id: str = field(default_factory=_gen_req_id)


@dataclass
class AdapterInfo:
    """LoRA adapter information for a completion request.

    Tracks which adapter was requested, which was actually used by the
    inference engine, and metadata for verification.

    Attributes:
        requested: The adapter name the client requested.
        actual: The adapter name the engine actually used (from response).
        fallback: True if actual != requested (adapter wasn't available).
        mtime: ISO-8601 modification time of the adapter weights file.
        md5: First 12 chars of MD5 hash of the adapter weights file.
    """

    requested: str | None = None
    actual: str | None = None
    fallback: bool = False
    mtime: str | None = None
    md5: str | None = None


@dataclass
class ChatResponse:
    """Response from a chat completion request.

    This dataclass represents the response from any backend, providing a
    unified interface regardless of whether the backend is OpenAI-compatible
    or Anthropic.

    Attributes:
        content: The generated text content. May be empty if only tool_calls
            are present.
        usage: Token usage statistics (prompt, completion, total).
        finish_reason: Why generation stopped. ``FinishReason`` for known
            values, raw ``str`` for unmapped provider values (e.g. Gemini's
            ``"function_call_filter: ..."``), ``None`` when absent.
        model: The model that generated the response.
        provider: Backend/provider that generated the response (see Provider enum).
        raw: Raw response from the provider API. Contains provider-specific
            fields not normalized into the standard response (e.g., cost_in_usd_ticks).
        headers: Lowercased HTTP response headers, when the backend captured
            them. Useful for provider signals carried out of band — e.g.
            Vertex's ``x-gemini-service-tier`` indicating which tier actually
            served the request (may differ from the requested tier under
            capacity pressure).
        request: The originating ``ChatRequest`` (backreference, mirrors
            ``httpx.Response.request``). Populated by ``LLMClient`` before
            the response is returned or surfaced to ``on_response``. Enables
            callers of ``chat_async``/``chat_stream_async`` to correlate a
            response back to its ``ChatRequest.id`` without side-channel
            state. Backends leave it ``None``; the client fills it in.
            Note: ``ChatRequest.messages`` may be large — callers that hold
            responses long-term should copy out what they need if the memory
            is a concern.
        reasoning: The model's reasoning, separated from content. Only present
            when reasoning is on and the backend returns it.

    llm-infer Extensions:
        tool_calls: List of tool/function calls made by the model. Present
            when the model invokes tools during generation.
        adapter: LoRA adapter info including requested/actual adapter and
            verification metadata. Only present if adapter was requested.
    """

    content: str
    usage: ChatCompletionUsage | None = None
    finish_reason: FinishReason | str | None = None
    model: str | None = None
    provider: str | None = None
    raw: dict[str, Any] | None = None
    headers: dict[str, str] | None = None
    request: ChatRequest | None = None
    reasoning: str | None = None
    # llm-infer extensions
    tool_calls: list[ToolCall] | None = field(default=None)
    adapter: AdapterInfo | None = None

    def has_tool_calls(self) -> bool:
        """Check if the response contains tool calls."""
        return self.tool_calls is not None and len(self.tool_calls) > 0


# Callback type aliases
LLMRequestCallback = Callable[["ChatRequest", int], None]
LLMResponseCallback = Callable[["ChatRequest", "ChatResponse"], None]
LLMErrorCallback = Callable[["ChatRequest", Exception], None]
LLMRetryCallback = Callable[["ChatRequest", Exception, int, float], None]


@dataclass
class SendContext:
    """Context passed to on_before_send/on_after_send callbacks.

    Provides visibility into the HTTP-level request lifecycle, including
    retry state and timing. Unlike on_request (which fires at retry-loop
    entry), these callbacks fire at the actual HTTP send.

    Attributes:
        attempt: Attempt number (1 = first, 2+ = retry).
        retry_reason: Why this attempt is a retry. None for first attempt.
            Values: "rate_limit", "overloaded", "server_error", "unavailable",
            "no_status" (failed without a status code).
        delay_seconds: Backoff delay before this attempt. None for first attempt.
        model: Model being requested. For "auto", on_before_send gets "auto" at
            first and the previous attempt's model on a retry.
        backend: Backend name handling the request.
        req_id: Request ID for log correlation.
    """

    attempt: int
    retry_reason: str | None
    delay_seconds: float | None
    model: str | None
    backend: str
    req_id: str | None


@dataclass
class SendResult:
    """Result passed to on_after_send callback.

    Attributes:
        status_code: HTTP status code, or None if the failure has none (connection,
            timeout, unreadable reply, unknown error in a stream).
        error: Exception if the request failed, None on success.
        elapsed_ms: Time from send to response headers (or error), the lookup of
            the model "auto" included.
    """

    status_code: int | None
    error: Exception | None
    elapsed_ms: float


BeforeSendCallback = Callable[[SendContext], None]
AfterSendCallback = Callable[[SendContext, SendResult], None]


@dataclass
class LLMCallbacks:
    """Callbacks for LLM request lifecycle events.

    Configure callbacks to observe request/response flow for cost tracking,
    logging, tracing, or metrics collection.

    Retry-loop level (fires once per retry-loop entry, before backoff):
        on_request: Called before each request attempt. Args: (request, retry).
            retry is 0 for first attempt, 1+ for retries after transient errors.
        on_response: Called after successful response. Args: (request, response).
            For streaming, fires after stream completes. ``response.request`` is
            the same object as the ``request`` argument — the pair is passed
            positionally for symmetry with ``on_request``/``on_error``.
        on_retry: Called on a transient error that will be retried, before the
            backoff sleep. Args: (request, exception, attempt, delay_seconds).
            ``attempt`` is the upcoming retry index (1-based), matching the
            ``retry`` argument the following ``on_request`` fires with.
            ``exception`` is the raw exception object — the callback owns the
            formatting decision (useful for logging full 429/quota bodies past
            the truncated internal warning). Not fired on terminal errors;
            those still route through ``on_error``.
        on_error: Called after failed request. Args: (request, exception).

    HTTP level (fires at actual send, after any backoff delay):
        on_before_send: Called immediately before HTTP request. Args: (SendContext).
            Includes retry_reason and delay_seconds for visibility into backoff.
        on_after_send: Called after HTTP response/error. Args: (SendContext, SendResult).
            Includes status_code, error, and elapsed_ms.
    """

    on_request: LLMRequestCallback | None = None
    on_response: LLMResponseCallback | None = None
    on_error: LLMErrorCallback | None = None
    on_retry: LLMRetryCallback | None = None
    on_before_send: BeforeSendCallback | None = None
    on_after_send: AfterSendCallback | None = None


class _ChatStream:
    """Internal async streaming wrapper. Implements ChatStream protocol."""

    def __init__(
        self, inner: AsyncIterator[str], response_holder: ResponseHolder
    ) -> None:
        self._inner = inner
        self._holder = response_holder

    def __aiter__(self) -> _ChatStream:
        return self

    async def __anext__(self) -> str:
        return await self._inner.__anext__()

    @property
    def response(self) -> ChatResponse | None:
        return self._holder.value


class _ChatStreamSync:
    """Internal sync streaming wrapper. Implements ChatStreamSync protocol."""

    def __init__(self, inner: Iterator[str], response_holder: ResponseHolder) -> None:
        self._inner = inner
        self._holder = response_holder

    def __iter__(self) -> _ChatStreamSync:
        return self

    def __next__(self) -> str:
        return next(self._inner)

    @property
    def response(self) -> ChatResponse | None:
        """The ChatResponse after stream completes. None while streaming."""
        return self._holder.value


class ResponseHolder:
    """Mutable container for capturing response during iteration.

    Used by router streams where the response comes from different backends
    depending on fallback behavior.
    """

    __slots__ = ("value",)

    def __init__(self) -> None:
        self.value: ChatResponse | None = None
