# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Unit tests for serving/api/openai/router.py helpers; the endpoints are tested
in integration."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

import pytest

from llm_infer.schemas.openai import ChatCompletionRequest
from llm_infer.serving.api.openai import router
from llm_infer.serving.api.openai.router import (
    _build_adapter_fallback_headers,
    _build_adapter_info,
    _build_chat_response,
    _build_completion_response_obj,
    _build_completion_usage,
    _build_embedding_response,
    _convert_tool_calls,
    _create_model_info,
    _create_separator,
    _determine_chat_finish_reason,
    _extract_and_separate_thinking,
    _get_think_tags,
    _with_fallback_headers,
)
from llm_infer.serving.dispatch.types import (
    RequestStatus,
    ResponseAdapterInfo,
)
from llm_infer.serving.dispatch.types import (
    Response as InternalResponse,
)


def _completed_response(
    *,
    result: str = "hello",
    prompt_tokens: int = 5,
    completion_tokens: int = 3,
    tool_calls: Any = None,
    adapter: Any = None,
) -> InternalResponse:
    return InternalResponse(
        id="x",
        status=RequestStatus.COMPLETED,
        result=result,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tool_calls=tool_calls,
        adapter=adapter,
    )


# ---------------------------------------------------------------------------
# _build_completion_usage
# ---------------------------------------------------------------------------


def test_build_completion_usage() -> None:
    response = _completed_response(prompt_tokens=10, completion_tokens=5)
    usage = _build_completion_usage(response)
    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 5
    assert usage.total_tokens == 15


def test_build_completion_usage_none_tokens() -> None:
    response = InternalResponse(id="x", status=RequestStatus.COMPLETED)
    usage = _build_completion_usage(response)
    assert usage.prompt_tokens == 0
    assert usage.completion_tokens == 0
    assert usage.total_tokens == 0


# ---------------------------------------------------------------------------
# _create_separator / _get_think_tags
# ---------------------------------------------------------------------------


class TestSeparator:
    def test_no_model_config_uses_default_tags(self) -> None:
        """Same resolution as the blocking path: reasoning on, default tags."""
        separator = _create_separator(True, None)
        assert separator is not None
        reasoning, content = separator.process("<thinking>r</thinking>answer")
        rest_reasoning, rest_content = separator.flush()
        assert (reasoning + rest_reasoning, content + rest_content) == ("r", "answer")

    def test_no_model_config_reasoning_off(self) -> None:
        assert _create_separator(None, None) is None
        assert _create_separator(False, None) is None

    def test_think_disabled(self) -> None:
        cfg = MagicMock()
        cfg.think.default = False
        cfg.think.tags_open = ["<think>"]
        cfg.think.tags_close = ["</think>"]
        assert _create_separator(False, cfg) is None

    def test_think_enabled_uses_the_model_tags(self) -> None:
        cfg = MagicMock()
        cfg.think.default = True
        cfg.think.tags_open = ["<reason>"]
        cfg.think.tags_close = ["</reason>"]
        separator = _create_separator(True, cfg)
        assert separator is not None
        # the last tag-length of text is held back until the next token
        assert separator.process("<reason>r</reason>answer and more") == ("r", "answer")

    def test_get_think_tags_default(self) -> None:
        open_tags, close_tags = _get_think_tags(None)
        assert "<think>" in open_tags
        assert "</think>" in close_tags

    def test_get_think_tags_from_config(self) -> None:
        cfg = MagicMock()
        cfg.think.tags_open = ["<reason>"]
        cfg.think.tags_close = ["</reason>"]
        open_tags, close_tags = _get_think_tags(cfg)
        assert open_tags == ["<reason>"]
        assert close_tags == ["</reason>"]


# ---------------------------------------------------------------------------
# _extract_and_separate_thinking
# ---------------------------------------------------------------------------


class TestExtractAndSeparateThinking:
    def test_empty_text(self) -> None:
        thinking, content = _extract_and_separate_thinking("", True, None)
        assert thinking is None
        assert content == ""

    def test_no_model_config(self) -> None:
        thinking, content = _extract_and_separate_thinking("text", True, None)
        assert thinking is None
        assert content == "text"

    def test_think_disabled(self) -> None:
        cfg = MagicMock()
        cfg.think.default = False
        thinking, content = _extract_and_separate_thinking(
            "<think>r</think>answer", False, cfg
        )
        assert thinking is None

    def test_think_enabled_extracts(self) -> None:
        cfg = MagicMock()
        cfg.think.default = True
        cfg.think.tags_open = ["<think>"]
        cfg.think.tags_close = ["</think>"]
        thinking, content = _extract_and_separate_thinking(
            "<think>reasoning</think>answer", True, cfg
        )
        assert thinking == "reasoning"
        assert content == "answer"


# ---------------------------------------------------------------------------
# _convert_tool_calls
# ---------------------------------------------------------------------------


class TestConvertToolCalls:
    def test_none(self) -> None:
        assert _convert_tool_calls(None) is None

    def test_empty(self) -> None:
        assert _convert_tool_calls([]) is None

    def test_valid(self) -> None:
        result = _convert_tool_calls(
            [{"function": {"name": "f", "arguments": "{}"}, "id": "tc1"}]
        )
        assert result is not None
        assert len(result) == 1
        assert result[0].id == "tc1"

    def test_skip_malformed(self) -> None:
        result = _convert_tool_calls([{"function": {}}])
        assert result is None


# ---------------------------------------------------------------------------
# _build_chat_response
# ---------------------------------------------------------------------------


def test_build_chat_response() -> None:
    response = _completed_response(prompt_tokens=10, completion_tokens=5)
    chat = _build_chat_response("r1", "model", "hello", None, "stop", response)
    assert chat.id == "r1"
    assert chat.choices[0].message.content == "hello"


def test_build_chat_response_puts_reasoning_in_the_standard_field() -> None:
    response = _completed_response(prompt_tokens=10, completion_tokens=5)
    chat = _build_chat_response("r1", "model", "4", "2+2, easy", "stop", response)
    message = chat.choices[0].message.model_dump()
    assert message["reasoning"] == "2+2, easy"
    assert "thinking" not in message


# ---------------------------------------------------------------------------
# _handle_chat_non_streaming: reasoning from the engine and from tags
# ---------------------------------------------------------------------------


class TestChatNonStreamingReasoning:
    def _message(
        self,
        monkeypatch: pytest.MonkeyPatch,
        response: InternalResponse,
        effort: str | None,
    ) -> Any:
        async def submit(*_args: Any) -> InternalResponse:
            return response

        monkeypatch.setattr(router, "submit_inference", submit)
        body = ChatCompletionRequest(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort=effort,
        )
        chat = asyncio.run(
            router._handle_chat_non_streaming(
                MagicMock(), "r1", body, "m", MagicMock(), MagicMock()
            )
        )
        return chat.choices[0].message

    @pytest.mark.parametrize("effort", ["medium", "none", None])
    def test_engine_reasoning_passes_through(
        self, monkeypatch: pytest.MonkeyPatch, effort: str | None
    ) -> None:
        """The engine's own reasoning is never parsed and never lands in content."""
        response = _completed_response(result="4")
        response.reasoning = "2+2"
        message = self._message(monkeypatch, response, effort)
        assert (message.reasoning, message.content) == ("2+2", "4")

    def test_tags_in_the_result_still_split_with_reasoning_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        response = _completed_response(result="<think>2+2</think>4")
        message = self._message(monkeypatch, response, "medium")
        assert (message.reasoning, message.content) == ("2+2", "4")


# ---------------------------------------------------------------------------
# _determine_chat_finish_reason
# ---------------------------------------------------------------------------


class TestDetermineChatFinishReason:
    def _body(self, max_tokens: int | None = 100) -> Any:
        b = MagicMock()
        b.max_tokens = max_tokens
        b.max_completion_tokens = None
        return b

    def test_max_tokens_reached(self) -> None:
        response = MagicMock(completion_tokens=100)
        result = _determine_chat_finish_reason(response, self._body(100), False)
        assert result == "length"

    def test_eos(self) -> None:
        response = MagicMock(completion_tokens=50)
        result = _determine_chat_finish_reason(response, self._body(100), False)
        assert result == "stop"

    def test_tool_calls(self) -> None:
        response = MagicMock(completion_tokens=50)
        result = _determine_chat_finish_reason(response, self._body(100), True)
        assert result == "tool_calls"

    def test_tool_calls_at_limit_reports_length(self) -> None:
        response = MagicMock(completion_tokens=100)
        result = _determine_chat_finish_reason(response, self._body(100), True)
        assert result == "length"

    def test_uncapped_engine_length_reports_length(self) -> None:
        """No request cap: the engine's report is the only truncation signal."""
        response = MagicMock(completion_tokens=4000, finish_reason="length")
        result = _determine_chat_finish_reason(response, self._body(None), True)
        assert result == "length"

    def test_uncapped_engine_stop_reports_stop(self) -> None:
        response = MagicMock(completion_tokens=4000, finish_reason="stop")
        result = _determine_chat_finish_reason(response, self._body(None), False)
        assert result == "stop"


# ---------------------------------------------------------------------------
# _build_adapter_info / _build_adapter_fallback_headers / _with_fallback_headers
# ---------------------------------------------------------------------------


class TestAdapterInfoHelpers:
    def test_build_adapter_info_none(self) -> None:
        response = _completed_response()
        assert _build_adapter_info(response) is None

    def test_build_adapter_info_present(self) -> None:
        adapter = ResponseAdapterInfo(
            requested="x", actual="x", fallback=False, mtime="t", md5="m"
        )
        response = _completed_response(adapter=adapter)
        info = _build_adapter_info(response)
        assert info is not None
        assert info.requested == "x"

    def test_fallback_headers_none(self) -> None:
        response = _completed_response()
        assert _build_adapter_fallback_headers(response) == {}

    def test_fallback_headers_present(self) -> None:
        adapter = ResponseAdapterInfo(requested="x", fallback=True)
        response = _completed_response(adapter=adapter)
        headers = _build_adapter_fallback_headers(response)
        assert headers["X-Adapter-Fallback"] == "true"
        assert headers["X-Adapter-Requested"] == "x"

    def test_with_fallback_headers_no_fallback(self) -> None:
        from llm_infer.schemas.openai import ModelInfo

        m = ModelInfo(id="test", created=0, owned_by="local")
        response = _completed_response()
        result = _with_fallback_headers(m, response)
        assert result is m  # Same object

    def test_with_fallback_headers_with_fallback(self) -> None:
        from fastapi.responses import JSONResponse

        from llm_infer.schemas.openai import ModelInfo

        m = ModelInfo(id="test", created=0, owned_by="local")
        adapter = ResponseAdapterInfo(requested="x", fallback=True)
        response = _completed_response(adapter=adapter)
        result = _with_fallback_headers(m, response)
        assert isinstance(result, JSONResponse)


# ---------------------------------------------------------------------------
# _build_completion_response_obj
# ---------------------------------------------------------------------------


class TestBuildCompletionResponseObj:
    def _body(
        self, *, prompt: str = "hi", echo: bool = False, max_tokens: int = 100
    ) -> Any:
        b = MagicMock()
        b.prompt = prompt
        b.echo = echo
        b.max_tokens = max_tokens
        return b

    def test_basic(self) -> None:
        response = _completed_response(result="result")
        obj = _build_completion_response_obj("r1", self._body(), "model", response)
        assert obj.choices[0].text == "result"

    def test_with_echo(self) -> None:
        response = _completed_response(result="generated")
        obj = _build_completion_response_obj(
            "r1", self._body(prompt="prefix:", echo=True), "model", response
        )
        assert obj.choices[0].text == "prefix:generated"

    def test_with_echo_list_prompt(self) -> None:
        response = _completed_response(result="gen")
        obj = _build_completion_response_obj(
            "r1", self._body(prompt=["a", "b"], echo=True), "model", response
        )
        assert obj.choices[0].text == "agen"

    def test_max_tokens_reached(self) -> None:
        response = _completed_response(completion_tokens=100)
        obj = _build_completion_response_obj(
            "r1", self._body(max_tokens=100), "model", response
        )
        assert obj.choices[0].finish_reason == "length"


# ---------------------------------------------------------------------------
# _create_model_info
# ---------------------------------------------------------------------------


def test_create_model_info() -> None:
    m = _create_model_info("test-model")
    assert m.id == "test-model"
    assert m.owned_by == "local"


# ---------------------------------------------------------------------------
# _build_embedding_response
# ---------------------------------------------------------------------------


def test_build_embedding_response() -> None:
    response = MagicMock(embeddings=[[0.1, 0.2], [0.3, 0.4]], total_tokens=10)
    result = _build_embedding_response(response, "test-model")
    assert len(result.data) == 2
    assert result.data[0].embedding == [0.1, 0.2]
    assert result.usage.prompt_tokens == 10
    assert result.model == "test-model"


def test_build_embedding_response_empty() -> None:
    response = MagicMock(embeddings=None, total_tokens=0)
    result = _build_embedding_response(response, "test-model")
    assert result.data == []
