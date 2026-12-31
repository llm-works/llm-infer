# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Unit tests for serving/api/openai/streaming_generators.py."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from appinfra.log import Logger
from appinfra.runtime import BacklogError, ChanClosedError, StoppedError

from llm_infer.response.parsers.think import ThinkStreamSeparator
from llm_infer.schemas.openai import FinishReason
from llm_infer.serving.api.openai import streaming_generators
from llm_infer.serving.api.openai.streaming_generators import (
    ChatStreamingGenerator,
    CompletionStreamingGenerator,
    StreamingGenerator,
    _extract_adapter_info,
    _map_finish_reason,
)
from llm_infer.serving.dispatch.types import (
    Request as InternalRequest,
)
from llm_infer.serving.dispatch.types import (
    ResponseAdapterInfo,
    ResponseError,
    StreamChunk,
)

# ---------------------------------------------------------------------------
# _map_finish_reason
# ---------------------------------------------------------------------------


class TestMapFinishReason:
    def test_passes_reason_through(self) -> None:
        assert _map_finish_reason(FinishReason.LENGTH) == FinishReason.LENGTH
        assert _map_finish_reason(FinishReason.TOOL_CALLS) == FinishReason.TOOL_CALLS

    def test_none_reports_stop(self) -> None:
        assert _map_finish_reason(None) == FinishReason.STOP


# ---------------------------------------------------------------------------
# _extract_adapter_info
# ---------------------------------------------------------------------------


class TestExtractAdapterInfo:
    def test_no_adapter(self) -> None:
        chunk = MagicMock(spec=[])
        assert _extract_adapter_info(chunk) is None

    def test_adapter_none(self) -> None:
        chunk = MagicMock()
        chunk.adapter = None
        assert _extract_adapter_info(chunk) is None

    def test_adapter_present(self) -> None:
        chunk = MagicMock()
        chunk.adapter = ResponseAdapterInfo(
            requested="x", actual="x", fallback=False, mtime="t", md5="m"
        )
        result = _extract_adapter_info(chunk)
        assert result is not None
        assert result.requested == "x"


# ---------------------------------------------------------------------------
# Stub IPC for streaming
# ---------------------------------------------------------------------------


class _StubIPC:
    def __init__(
        self,
        chunks: list[StreamChunk] | None = None,
        raise_exc: Exception | None = None,
    ) -> None:
        self.chunks = chunks or []
        self.raise_exc = raise_exc

    def stream(self, request: Any, timeout: float | None = None) -> Any:
        chunks = self.chunks
        raise_exc = self.raise_exc

        async def _gen() -> Any:
            if raise_exc is not None:
                raise raise_exc
            for c in chunks:
                yield c

        return _gen()


def _request() -> InternalRequest:
    return InternalRequest(id="r1", prompt="hi", max_tokens=100)


async def _collect(generator: Any) -> list[str]:
    return [chunk async for chunk in generator]


def _separator() -> ThinkStreamSeparator:
    return ThinkStreamSeparator(["<think>", "<thinking>"], ["</think>", "</thinking>"])


def _joined(events: list[str], field: str) -> str:
    """Join one delta field over the stream's data events."""
    parts = []
    for event in events:
        data = event.removeprefix("data: ").strip()
        if not data or data == "[DONE]":
            continue
        delta = json.loads(data)["choices"][0]["delta"]
        parts.append(delta.get(field) or "")
    return "".join(parts)


def _final_finish_reason(events: list[str]) -> str:
    """Return finish_reason from the last data event before [DONE]."""
    payload = json.loads(events[-2].removeprefix("data: ").strip())
    reason: str = payload["choices"][0]["finish_reason"]
    return reason


# ---------------------------------------------------------------------------
# StreamingGenerator base loop
# ---------------------------------------------------------------------------


class _EveryChunkGenerator(StreamingGenerator):
    """Formats every chunk it is given, empty or not: it skips nothing itself."""

    def create_delta_chunk(self, token: str, reasoning: str) -> str:
        return f"data: {token}|{reasoning}\n\n"

    def create_final_chunk(
        self,
        finish_reason: FinishReason,
        tool_calls: list[dict[str, Any]] | None = None,
        adapter: Any = None,
    ) -> str:
        return "data: final\n\n"


class TestStreamingGeneratorLoop:
    def test_empty_chunks_never_reach_the_subclass(self) -> None:
        chunks = [
            StreamChunk(id="r1", token="", reasoning=""),
            StreamChunk(id="r1", token="a", reasoning=""),
            StreamChunk(id="r1", token="", reasoning="b"),
            StreamChunk(id="r1", token="", is_final=True, finish_reason="stop"),
        ]
        gen = _EveryChunkGenerator(MagicMock(spec=Logger), "r1", "m", _StubIPC(chunks))
        result = asyncio.run(_collect(gen.stream(_request())))
        assert result[:3] == ["data: a|\n\n", "data: |b\n\n", "data: final\n\n"]


# ---------------------------------------------------------------------------
# ChatStreamingGenerator
# ---------------------------------------------------------------------------


class TestChatStreamingGenerator:
    def _make(
        self,
        chunks: list[StreamChunk] | None = None,
        raise_exc: Exception | None = None,
        separator: ThinkStreamSeparator | None = None,
        max_tokens: int | None = None,
    ) -> ChatStreamingGenerator:
        ipc = _StubIPC(chunks=chunks, raise_exc=raise_exc)
        lg = MagicMock(spec=Logger)
        return ChatStreamingGenerator(lg, "r1", "model", ipc, separator, max_tokens)

    def test_basic_stream(self) -> None:
        chunks = [
            StreamChunk(id="r1", token="hello"),
            StreamChunk(id="r1", token=" world"),
            StreamChunk(
                id="r1",
                token="",
                is_final=True,
                finish_reason="stop",
                prompt_tokens=2,
                completion_tokens=2,
            ),
        ]
        gen = self._make(chunks=chunks)
        result = asyncio.run(_collect(gen.stream(_request())))
        # role + 2 content + final + [DONE]
        assert len(result) == 5
        assert "[DONE]" in result[-1]
        assert "assistant" in result[0]

    def test_reasoning_streams_in_its_own_field(self) -> None:
        chunks = [
            StreamChunk(id="r1", token="<th"),  # a tag split across tokens
            StreamChunk(id="r1", token="inking>2+2, easy</thinking>"),
            StreamChunk(id="r1", token="4 is the answer"),
            StreamChunk(id="r1", token="", is_final=True, finish_reason="stop"),
        ]
        gen = self._make(chunks=chunks, separator=_separator())
        result = asyncio.run(_collect(gen.stream(_request())))
        assert _joined(result, "reasoning") == "2+2, easy"
        assert _joined(result, "content") == "4 is the answer"
        assert "<th" not in "".join(result)

    def test_without_separator_content_passes_as_generated(self) -> None:
        """Reasoning off: no splitting, the text goes out as the model wrote it."""
        chunks = [
            StreamChunk(id="r1", token="<think></think>4"),
            StreamChunk(id="r1", token="", is_final=True, finish_reason="stop"),
        ]
        gen = self._make(chunks=chunks)
        result = asyncio.run(_collect(gen.stream(_request())))
        assert _joined(result, "content") == "<think></think>4"
        assert _joined(result, "reasoning") == ""

    @pytest.mark.parametrize("with_separator", [True, False])
    def test_engine_reasoning_streams_in_its_own_field(
        self, with_separator: bool
    ) -> None:
        """Reasoning the engine sent apart goes out as is, reasoning on or off."""
        chunks = [
            StreamChunk(id="r1", token="", reasoning="2+2,"),
            StreamChunk(id="r1", token="", reasoning=" easy"),
            StreamChunk(id="r1", token="4"),
            StreamChunk(id="r1", token="", is_final=True, finish_reason="stop"),
        ]
        separator = _separator() if with_separator else None
        gen = self._make(chunks=chunks, separator=separator)
        result = asyncio.run(_collect(gen.stream(_request())))
        assert _joined(result, "reasoning") == "2+2, easy"
        assert _joined(result, "content") == "4"
        assert "<think>" not in "".join(result)

    def test_timeout_emits_error_event(self) -> None:
        gen = self._make(raise_exc=TimeoutError("ipc timeout"))
        result = asyncio.run(_collect(gen.stream(_request())))
        # Header chunk + error event + [DONE]
        error = json.loads(result[-2].removeprefix("data: ").strip())["error"]
        assert error["code"] == "timeout"
        assert "[DONE]" in result[-1]

    def test_closed_channel_emits_error_event(self) -> None:
        gen = self._make(raise_exc=ChanClosedError("closed"))
        result = asyncio.run(_collect(gen.stream(_request())))
        error = json.loads(result[-2].removeprefix("data: ").strip())["error"]
        assert error["code"] == "error"
        assert "[DONE]" in result[-1]

    def test_a_stream_stopped_by_server_shutdown_emits_error_event(self) -> None:
        gen = self._make(raise_exc=StoppedError("stopped"))
        result = asyncio.run(_collect(gen.stream(_request())))
        error = json.loads(result[-2].removeprefix("data: ").strip())["error"]
        assert error["code"] == "error"
        assert error["message"] == "Server shutting down"  # as blocking requests get
        assert "[DONE]" in result[-1]

    def test_a_client_reading_too_slowly_gets_an_error_event(self) -> None:
        gen = self._make(raise_exc=BacklogError("answer ended: 16 bytes unread"))
        result = asyncio.run(_collect(gen.stream(_request())))
        error = json.loads(result[-2].removeprefix("data: ").strip())["error"]
        assert error["code"] == "error"
        assert "unread" in error["message"]
        assert "[DONE]" in result[-1]

    @pytest.mark.parametrize("error", [TimeoutError("late"), BacklogError("unread")])
    def test_a_stream_given_up_on_is_cancelled(
        self, error: Exception, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The engine side is still generating for it."""
        send_cancel = MagicMock()
        monkeypatch.setattr(streaming_generators, "send_cancel", send_cancel)
        gen = self._make(raise_exc=error)
        asyncio.run(_collect(gen.stream(_request())))
        send_cancel.assert_called_once_with(gen._lg, gen.ipc, "r1")

    def test_failed_generation_emits_error_event(self) -> None:
        """A failed request is reported as an SSE error event."""
        failed = StreamChunk(id="r1", token="", is_final=True, error="bad adapter")
        gen = self._make(raise_exc=ResponseError(failed))  # as the engine loop fails it
        result = asyncio.run(_collect(gen.stream(_request())))
        error = json.loads(result[-2].removeprefix("data: ").strip())["error"]
        assert error["code"] == "error"
        assert "bad adapter" in error["message"]
        assert "[DONE]" in result[-1]

    def test_max_tokens_overrides_finish_reason(self) -> None:
        chunks = [
            StreamChunk(id="r1", token="hello"),
            StreamChunk(
                id="r1",
                token="",
                is_final=True,
                finish_reason="stop",
                completion_tokens=100,
            ),
        ]
        gen = self._make(chunks=chunks, max_tokens=100)
        result = asyncio.run(_collect(gen.stream(_request())))
        # Final chunk should have finish_reason=length
        # Find the chunk with finish_reason
        full = "".join(result)
        assert "length" in full

    def _tool_call_final(self, completion_tokens: int) -> list[StreamChunk]:
        return [
            StreamChunk(
                id="r1",
                token="",
                is_final=True,
                finish_reason="tool_calls",
                tool_calls=[
                    {"function": {"name": "f", "arguments": '{"a": '}, "id": "tc1"}
                ],
                completion_tokens=completion_tokens,
            ),
        ]

    def test_tool_calls_finish_reason_preserved_under_limit(self) -> None:
        gen = self._make(chunks=self._tool_call_final(50), max_tokens=100)
        result = asyncio.run(_collect(gen.stream(_request())))
        assert _final_finish_reason(result) == "tool_calls"

    def test_tool_calls_at_limit_reports_length(self) -> None:
        """Truncated tool-call arguments must not look like a complete call."""
        gen = self._make(chunks=self._tool_call_final(100), max_tokens=100)
        result = asyncio.run(_collect(gen.stream(_request())))
        assert _final_finish_reason(result) == "length"

    def test_empty_token_chunks_ignored(self) -> None:
        chunks = [
            StreamChunk(id="r1", token=""),  # Empty token, skipped
            StreamChunk(id="r1", token="hello"),
            StreamChunk(id="r1", token="", is_final=True, finish_reason="stop"),
        ]
        gen = self._make(chunks=chunks)
        result = asyncio.run(_collect(gen.stream(_request())))
        # role + 1 content (empty token skipped) + final + [DONE]
        assert len(result) == 4

    def test_create_delta_chunk_buffered_returns_empty(self) -> None:
        gen = self._make(separator=_separator())
        # A possible tag start is held back until the next token
        assert gen.create_delta_chunk("<th", "") == ""

    def test_final_chunk_flushes_held_back_reasoning(self) -> None:
        separator = _separator()
        separator.process("<think>short")  # held back: could be a tag start
        gen = self._make(separator=separator)
        result = gen.create_final_chunk(FinishReason.STOP)
        delta = json.loads(result.removeprefix("data: ").strip())["choices"][0]["delta"]
        assert delta["reasoning"] == "short"
        assert "content" not in delta


# ---------------------------------------------------------------------------
# CompletionStreamingGenerator
# ---------------------------------------------------------------------------


class TestCompletionStreamingGenerator:
    def _make(
        self,
        chunks: list[StreamChunk] | None = None,
        raise_exc: Exception | None = None,
    ) -> CompletionStreamingGenerator:
        ipc = _StubIPC(chunks=chunks, raise_exc=raise_exc)
        lg = MagicMock(spec=Logger)
        return CompletionStreamingGenerator(lg, "r1", "model", ipc)

    def test_basic_stream(self) -> None:
        chunks = [
            StreamChunk(id="r1", token="hello"),
            StreamChunk(id="r1", token="", is_final=True, finish_reason="stop"),
        ]
        gen = self._make(chunks=chunks)
        result = asyncio.run(_collect(gen.stream(_request())))
        # No header for legacy completion - 1 content + final + [DONE]
        assert len(result) == 3

    def test_no_header(self) -> None:
        """Legacy completions don't emit a header chunk."""
        gen = self._make(chunks=[])
        assert gen.create_header_chunk() is None

    def test_create_delta_chunk(self) -> None:
        gen = self._make()
        result = gen.create_delta_chunk("hello", "")
        assert "data:" in result
        assert "hello" in result

    def test_reasoning_is_dropped(self) -> None:
        """Completions have no reasoning field: reasoning-only chunks send nothing."""
        chunks = [
            StreamChunk(id="r1", token="", reasoning="thinking"),
            StreamChunk(id="r1", token="hello"),
            StreamChunk(id="r1", token="", is_final=True, finish_reason="stop"),
        ]
        gen = self._make(chunks=chunks)
        result = asyncio.run(_collect(gen.stream(_request())))
        assert len(result) == 3  # 1 content + final + [DONE]
        assert "thinking" not in "".join(result)

    def test_create_final_chunk(self) -> None:
        gen = self._make()
        result = gen.create_final_chunk(FinishReason.STOP)
        assert "data:" in result

    def test_timeout(self) -> None:
        gen = self._make(raise_exc=TimeoutError("timeout"))
        result = asyncio.run(_collect(gen.stream(_request())))
        assert "timeout" in result[-2]
        assert "[DONE]" in result[-1]
