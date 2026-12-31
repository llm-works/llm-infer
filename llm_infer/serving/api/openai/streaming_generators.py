# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Streaming response generators using Template Method pattern."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import TYPE_CHECKING, Any

from appinfra.log import Logger

from ....response.parsers.think import ThinkStreamSeparator
from ....schemas.openai import AdapterInfoResponse, FinishReason, Role
from ..cancel import send_cancel
from ..errors import GAVE_UP_ERRORS, IPC_ERRORS, SHUTDOWN_ERRORS, SHUTDOWN_MESSAGE
from .streaming import (
    create_chat_chunk,
    create_completion_chunk,
    format_sse_done,
    format_sse_error,
    format_sse_event,
)

if TYPE_CHECKING:
    from ...dispatch.types import Request as InternalRequest


def _map_finish_reason(reason: FinishReason | None) -> FinishReason:
    """Map the final chunk's finish reason to the reported one (None -> STOP).

    Failed generations never reach this: the engine loop fails them, and the
    stream raises ResponseError, reported as an SSE error event.
    """
    return reason or FinishReason.STOP


def _extract_adapter_info(chunk: Any) -> AdapterInfoResponse | None:
    """Extract adapter info from a stream chunk."""
    chunk_adapter = getattr(chunk, "adapter", None)
    if chunk_adapter is None:
        return None
    return AdapterInfoResponse(
        requested=chunk_adapter.requested,
        actual=chunk_adapter.actual,
        fallback=chunk_adapter.fallback,
        mtime=chunk_adapter.mtime,
        md5=chunk_adapter.md5,
    )


class StreamingGenerator(ABC):
    """Abstract base for SSE streaming generators.

    Template Method pattern: defines the streaming algorithm skeleton,
    with subclasses providing chunk creation specifics.
    """

    def __init__(self, lg: Logger, request_id: str, model: str, ipc: Any):
        self._lg = lg
        self.request_id = request_id
        self.model = model
        self.ipc = ipc
        self.created = int(time.time())

    def create_header_chunk(self) -> str | None:
        """Create optional header chunk before streaming tokens.

        Override in subclasses that need a header (e.g., chat role announcement).
        Returns None if no header is needed.
        """
        return None

    @abstractmethod
    def create_delta_chunk(self, token: str, reasoning: str) -> str:
        """Create SSE event for a token and the reasoning the engine sent with it.

        Never called with both empty. Returns SSE-formatted string, or empty
        string if there is nothing to send yet (e.g., the reasoning separator
        waits for a complete tag).
        """

    @abstractmethod
    def create_final_chunk(
        self,
        finish_reason: FinishReason,
        tool_calls: list[dict[str, Any]] | None = None,
        adapter: AdapterInfoResponse | None = None,
    ) -> str:
        """Create SSE event for the final chunk with finish reason."""

    def _handle_ipc_error(self, e: Exception) -> tuple[str, str]:
        """Handle an IPC failure: log and return error SSE events.

        Covers timeouts, a client reading too slowly, the server shutting down,
        and ResponseError, raised when the engine side fails the request.
        """
        is_timeout = isinstance(e, TimeoutError)
        self._lg.warning(
            "IPC timeout" if is_timeout else "stream failed",
            extra={"request_id": self.request_id, "exception": e},
        )
        code = "timeout" if is_timeout else "error"
        message = SHUTDOWN_MESSAGE if isinstance(e, SHUTDOWN_ERRORS) else str(e)
        return format_sse_error(message, code=code), format_sse_done()

    def _adjust_finish_reason(
        self, finish_reason: FinishReason, completion_tokens: int | None
    ) -> FinishReason:
        """Adjust finish_reason based on token count. Override in subclasses."""
        return finish_reason

    async def stream(self, internal_request: InternalRequest) -> AsyncIterator[str]:
        """Template method: execute the streaming algorithm."""
        if header := self.create_header_chunk():
            yield header

        final: Any = None
        try:
            # aclosing: a client gone mid-stream ends its request at once
            async with aclosing(self.ipc.stream(internal_request)) as chunks:
                async for chunk in chunks:  # ends after the final chunk
                    if chunk.is_final:
                        final = chunk
                    elif (chunk.token or chunk.reasoning) and (
                        event := self.create_delta_chunk(chunk.token, chunk.reasoning)
                    ):
                        yield event
        except (asyncio.CancelledError, GeneratorExit):
            # Client disconnected: Starlette cancels or closes this stream
            send_cancel(self._lg, self.ipc, internal_request.id)
            raise
        except IPC_ERRORS as e:
            if isinstance(e, GAVE_UP_ERRORS):
                send_cancel(self._lg, self.ipc, internal_request.id)
            for event in self._handle_ipc_error(e):
                yield event
            return

        yield self._final_event(final)
        yield format_sse_done()

    def _final_event(self, final: Any) -> str:
        """Final SSE chunk from the engine's final chunk (None: stream just ended)."""
        if final is None:
            stop = self._adjust_finish_reason(FinishReason.STOP, None)
            return self.create_final_chunk(stop, None, None)
        finish_reason = self._adjust_finish_reason(
            _map_finish_reason(final.finish_reason),
            getattr(final, "completion_tokens", None),
        )
        return self.create_final_chunk(
            finish_reason,
            getattr(final, "tool_calls", None),
            _extract_adapter_info(final),
        )


class ChatStreamingGenerator(StreamingGenerator):
    """Streaming generator for chat completions.

    Reasoning the engine sent apart from its tokens streams as
    ``delta.reasoning``. With a separator (reasoning on), reasoning in tags in
    the tokens does too; the rest goes out as ``delta.content``.
    """

    def __init__(
        self,
        lg: Logger,
        request_id: str,
        model: str,
        ipc: Any,
        separator: ThinkStreamSeparator | None = None,
        effective_max_tokens: int | None = None,
    ):
        super().__init__(lg, request_id, model, ipc)
        self._separator = separator
        self._effective_max_tokens = effective_max_tokens

    def _adjust_finish_reason(
        self, finish_reason: FinishReason, completion_tokens: int | None
    ) -> FinishReason:
        """Override finish_reason if max tokens was reached.

        Ensures streaming path uses same logic as non-streaming path: length
        wins over tool_calls (matching determine_finish_reason).
        """
        if (
            self._effective_max_tokens is not None
            and completion_tokens is not None
            and completion_tokens >= self._effective_max_tokens
        ):
            return FinishReason.LENGTH
        return finish_reason

    def create_header_chunk(self) -> str:
        """Create role announcement chunk."""
        chunk = create_chat_chunk(
            request_id=self.request_id,
            model=self.model,
            created=self.created,
            role=Role.ASSISTANT,
        )
        return format_sse_event(chunk.model_dump_json())

    def create_delta_chunk(self, token: str, reasoning: str) -> str:
        """Create delta chunk for chat, reasoning in its own field."""
        content = token
        if self._separator and token:
            tagged, content = self._separator.process(token)
            reasoning += tagged
        if not reasoning and not content:  # held back by the separator
            return ""
        chunk = create_chat_chunk(
            request_id=self.request_id,
            model=self.model,
            created=self.created,
            content=content or None,
            reasoning=reasoning or None,
        )
        return format_sse_event(chunk.model_dump_json())

    def create_final_chunk(
        self,
        finish_reason: FinishReason,
        tool_calls: list[dict[str, Any]] | None = None,
        adapter: AdapterInfoResponse | None = None,
    ) -> str:
        """Create final chunk for chat."""
        reasoning, content = self._separator.flush() if self._separator else ("", "")
        chunk = create_chat_chunk(
            request_id=self.request_id,
            model=self.model,
            created=self.created,
            content=content or None,
            reasoning=reasoning or None,
            finish_reason=finish_reason,
            tool_calls=tool_calls,
            adapter=adapter,
        )
        return format_sse_event(chunk.model_dump_json(exclude_none=True))


class CompletionStreamingGenerator(StreamingGenerator):
    """Streaming generator for legacy completions."""

    def create_delta_chunk(self, token: str, reasoning: str) -> str:
        """Create text chunk for completion; completions carry no reasoning."""
        if not token:  # a reasoning-only chunk: dropped, completions have no field
            return ""
        chunk = create_completion_chunk(
            request_id=self.request_id,
            model=self.model,
            created=self.created,
            text=token,
        )
        return format_sse_event(chunk.model_dump_json())

    def create_final_chunk(
        self,
        finish_reason: FinishReason,
        tool_calls: list[dict[str, Any]] | None = None,
        adapter: AdapterInfoResponse | None = None,
    ) -> str:
        """Create final chunk for completion.

        Note: Legacy completions don't support tool calls, so tool_calls is ignored.
        """
        chunk = create_completion_chunk(
            request_id=self.request_id,
            model=self.model,
            created=self.created,
            text="",
            finish_reason=finish_reason,
            adapter=adapter,
        )
        return format_sse_event(chunk.model_dump_json(exclude_none=True))
