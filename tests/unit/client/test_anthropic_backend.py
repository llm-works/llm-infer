# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Unit tests for Anthropic backend."""

from typing import Annotated, Any
from unittest.mock import MagicMock, patch

import pytest
from appinfra import Envelope
from appinfra.log import Logger
from pydantic import BaseModel, ConfigDict, StringConstraints

from llm_infer.client import ChatRequest


@pytest.fixture
def mock_lg() -> Logger:
    """Create a mock logger for testing."""
    return MagicMock(spec=Logger)


class TestAnthropicBackendImport:
    """Test Anthropic backend import behavior."""

    def test_import_error_when_package_missing(self, mock_lg: Logger) -> None:
        """Test ImportError raised when anthropic package not installed."""
        with patch.dict("sys.modules", {"anthropic": None}):
            import importlib

            import llm_infer.client.backends.providers.anthropic as anthropic_backend

            importlib.reload(anthropic_backend)

            with pytest.raises(ImportError, match="anthropic"):
                anthropic_backend.AnthropicBackend(mock_lg, "test")


class TestAnthropicBackendMocked:
    """Test Anthropic backend with mocked SDK."""

    @pytest.fixture
    def mock_anthropic(self) -> Any:
        """Create mock anthropic module."""
        mock_module = MagicMock()
        mock_client = MagicMock()
        mock_async_client = MagicMock()

        mock_module.Anthropic.return_value = mock_client
        mock_module.AsyncAnthropic.return_value = mock_async_client

        mock_module.APIConnectionError = type(
            "APIConnectionError", (Exception,), {"message": "connection error"}
        )
        mock_module.APITimeoutError = type(
            "APITimeoutError", (Exception,), {"message": "timeout"}
        )
        mock_module.APIStatusError = type(
            "APIStatusError",
            (Exception,),
            {"message": "status error", "status_code": 400},
        )

        return mock_module

    def test_envelope_revealed_at_sdk_ctor(
        self, mock_lg: Logger, mock_anthropic: Any
    ) -> None:
        """Envelope api_key is revealed only inside the anthropic SDK call,
        stored as Envelope on the instance."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend(
                mock_lg, "anthropic", api_key=Envelope("sk-ant-secret")
            )
            try:
                # Reveal happens at Anthropic() ctor — verify the mock saw the
                # plain string, not the Envelope wrapper.
                assert mock_anthropic.Anthropic.call_args.kwargs["api_key"] == (
                    "sk-ant-secret"
                )
                # Storage stays Envelope — no plain str retained on the instance.
                assert isinstance(backend._api_key, Envelope)
                assert "sk-ant-secret" not in repr(backend._api_key)
            finally:
                backend.close()

    def test_plain_str_api_key_stored_as_envelope(
        self, mock_lg: Logger, mock_anthropic: Any
    ) -> None:
        """Backwards compat: plain str is coerced to Envelope on the instance."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend(mock_lg, "anthropic", api_key="sk-ant-plain")
            try:
                assert isinstance(backend._api_key, Envelope)
                assert mock_anthropic.Anthropic.call_args.kwargs["api_key"] == (
                    "sk-ant-plain"
                )
            finally:
                backend.close()

    def test_none_api_key_forwarded_as_none(
        self, mock_lg: Logger, mock_anthropic: Any
    ) -> None:
        """None must forward as None so the SDK can fall back to env var."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend(mock_lg, "anthropic", api_key=None)
            try:
                assert backend._api_key is None
                assert mock_anthropic.Anthropic.call_args.kwargs["api_key"] is None
            finally:
                backend.close()

    @pytest.mark.asyncio
    async def test_envelope_revealed_at_async_sdk_ctor(
        self, mock_lg: Logger, mock_anthropic: Any
    ) -> None:
        """Envelope api_key is revealed inside the async anthropic SDK call."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend(
                mock_lg, "anthropic", api_key=Envelope("sk-ant-async-secret")
            )
            try:
                backend._get_async_client()
                assert mock_anthropic.AsyncAnthropic.call_args.kwargs["api_key"] == (
                    "sk-ant-async-secret"
                )
            finally:
                backend.close()

    def test_convert_messages_filters_system(self, mock_anthropic: Any) -> None:
        """Test system messages are filtered from message list."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend.__new__(AnthropicBackend)
            backend._anthropic = mock_anthropic

            messages = [
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": "Hello"},
            ]
            result = backend._convert_messages(messages)

            assert len(result) == 1
            assert result[0]["role"] == "user"

    def test_convert_messages_handles_tool_response(self, mock_anthropic: Any) -> None:
        """Test tool response messages are converted to tool_result format."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend.__new__(AnthropicBackend)
            backend._anthropic = mock_anthropic

            messages = [
                {
                    "role": "tool",
                    "tool_call_id": "call_123",
                    "content": "The weather is sunny",
                },
            ]
            result = backend._convert_messages(messages)

            assert len(result) == 1
            assert result[0]["role"] == "user"
            assert result[0]["content"][0]["type"] == "tool_result"
            assert result[0]["content"][0]["tool_use_id"] == "call_123"

    def test_convert_messages_merges_consecutive_tool_results(
        self, mock_anthropic: Any
    ) -> None:
        """Test consecutive tool results are merged into single user message."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend.__new__(AnthropicBackend)
            backend._anthropic = mock_anthropic

            messages = [
                {"role": "user", "content": "Search for both"},
                {
                    "role": "assistant",
                    "content": "Searching...",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {"name": "search", "arguments": "{}"},
                        },
                        {
                            "id": "call_2",
                            "function": {"name": "search", "arguments": "{}"},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "Result 1"},
                {"role": "tool", "tool_call_id": "call_2", "content": "Result 2"},
            ]
            result = backend._convert_messages(messages)

            assert len(result) == 3
            tool_result_msg = result[2]
            assert tool_result_msg["role"] == "user"
            assert len(tool_result_msg["content"]) == 2
            assert tool_result_msg["content"][0]["tool_use_id"] == "call_1"
            assert tool_result_msg["content"][1]["tool_use_id"] == "call_2"

    def test_convert_assistant_with_tools_parses_arguments(
        self, mock_anthropic: Any
    ) -> None:
        """Test tool call arguments are parsed from JSON strings."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend.__new__(AnthropicBackend)
            backend._anthropic = mock_anthropic

            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "SF"}',
                        },
                    },
                    {
                        "id": "call_2",
                        "function": {
                            "name": "get_temp",
                            "arguments": "{bad json",
                        },
                    },
                ],
            }
            converted = backend._convert_single_message(msg)

            assert converted is not None
            tool_uses = [b for b in converted["content"] if b["type"] == "tool_use"]
            assert tool_uses[0]["input"] == {"city": "SF"}
            assert tool_uses[1]["input"] == {}

    def test_prepare_request_basic(self, mock_anthropic: Any) -> None:
        """Test basic request kwargs construction."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend.__new__(AnthropicBackend)
            backend._anthropic = mock_anthropic
            backend._default_model = "default-model"
            backend._max_tokens = 4096

            request = ChatRequest(
                messages=[{"role": "user", "content": "Hello"}],
                model="claude-3-opus",
                temperature=0.7,
                max_tokens=1000,
                system="Be helpful",
            )
            kwargs = backend._prepare_request(request)

            assert kwargs["model"] == "claude-3-opus"
            assert kwargs["max_tokens"] == 1000
            assert "temperature" not in kwargs  # the API rejects it
            # System prompt converted to content blocks with cache_control
            assert kwargs["system"] == [
                {
                    "type": "text",
                    "text": "Be helpful",
                    "cache_control": {"type": "ephemeral"},
                }
            ]

    def test_prepare_request_converts_tools(self, mock_anthropic: Any) -> None:
        """Test tools are converted to Anthropic format."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend.__new__(AnthropicBackend)
            backend._anthropic = mock_anthropic
            backend._default_model = "default-model"
            backend._max_tokens = 4096

            openai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]

            request = ChatRequest(
                messages=[],
                model="claude-3",
                temperature=1.0,
                max_tokens=100,
                tools=openai_tools,
            )
            kwargs = backend._prepare_request(request)

            assert "tools" in kwargs
            assert len(kwargs["tools"]) == 1
            assert kwargs["tools"][0]["name"] == "get_weather"
            assert kwargs["tools"][0]["description"] == "Get weather for a city"

    def test_prepare_request_tool_choice_auto(self, mock_anthropic: Any) -> None:
        """Test tool_choice auto is converted."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend.__new__(AnthropicBackend)
            backend._anthropic = mock_anthropic
            backend._default_model = "default-model"
            backend._max_tokens = 4096

            request = ChatRequest(
                messages=[],
                model="claude-3",
                temperature=1.0,
                max_tokens=100,
                tool_choice="auto",
            )
            kwargs = backend._prepare_request(request)

            assert kwargs["tool_choice"] == {"type": "auto"}

    def test_prepare_request_tool_choice_required(self, mock_anthropic: Any) -> None:
        """Test tool_choice required maps to any."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend.__new__(AnthropicBackend)
            backend._anthropic = mock_anthropic
            backend._default_model = "default-model"
            backend._max_tokens = 4096

            request = ChatRequest(
                messages=[],
                model="claude-3",
                temperature=1.0,
                max_tokens=100,
                tool_choice="required",
            )
            kwargs = backend._prepare_request(request)

            assert kwargs["tool_choice"] == {"type": "any"}

    def test_map_stop_reason(self, mock_anthropic: Any) -> None:
        """Test stop reason mapping."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend
            from llm_infer.schemas.openai import FinishReason

            backend = AnthropicBackend.__new__(AnthropicBackend)
            backend._anthropic = mock_anthropic

            assert backend._map_stop_reason("end_turn") == FinishReason.STOP
            assert backend._map_stop_reason("stop_sequence") == FinishReason.STOP
            assert backend._map_stop_reason("max_tokens") == FinishReason.LENGTH
            assert backend._map_stop_reason("tool_use") == FinishReason.TOOL_CALLS
            assert backend._map_stop_reason(None) is None
            assert backend._map_stop_reason("unknown") == "unknown"


class _Plain(BaseModel):
    """Every key listed; extra keys ignored, as by default."""

    name: str


class _NoFields(BaseModel):
    """No keys at all, so {} is its whole answer."""


class _ExtraForbidden(BaseModel):
    """Every key listed, others refused."""

    model_config = ConfigDict(extra="forbid")

    name: str


class _ExtraAllowed(BaseModel):
    """Keys beyond the listed one are kept."""

    model_config = ConfigDict(extra="allow")

    name: str


class _DictFields(BaseModel):
    """A dict field: its keys are not in the schema."""

    scores: dict[str, int]


class _ListOfDicts(BaseModel):
    """Dicts as the items of a list."""

    rows: list[dict[str, Any]]


class _PatternKeys(BaseModel):
    """A dict whose keys have a pattern (patternProperties)."""

    by_code: dict[Annotated[str, StringConstraints(pattern="^x")], int]


class _Nested(BaseModel):
    """Dicts in a referenced model and in an optional field."""

    inner: _DictFields
    tags: dict[str, str] | None


_OPEN = {
    "type": "object",
    "title": "open",
    "additionalProperties": {"type": "integer"},
}


def _closes_open_object(schema: Any) -> bool:
    """Whether a transformed schema holds _OPEN as an object closed to other keys."""
    if isinstance(schema, list):
        return any(_closes_open_object(sub) for sub in schema)
    if not isinstance(schema, dict):
        return False
    if schema.get("title") == "open" and schema.get("additionalProperties") is False:
        return True
    return any(_closes_open_object(sub) for sub in schema.values())


class TestAnthropicStructuredOutput:
    """Test structured output (response_format) handling."""

    @pytest.fixture
    def mock_anthropic(self) -> Any:
        """Create mock anthropic module."""
        mock_module = MagicMock()
        mock_client = MagicMock()
        mock_module.Anthropic.return_value = mock_client
        mock_module.APIConnectionError = type("APIConnectionError", (Exception,), {})
        mock_module.APITimeoutError = type("APITimeoutError", (Exception,), {})
        mock_module.APIStatusError = type("APIStatusError", (Exception,), {})
        return mock_module

    @staticmethod
    def _backend(mock_anthropic: Any) -> Any:
        """A backend with only what _prepare_request needs."""
        from llm_infer.client.backends.providers.anthropic import AnthropicBackend

        backend = AnthropicBackend.__new__(AnthropicBackend)
        backend._anthropic = mock_anthropic
        backend._default_model = "default-model"
        backend._max_tokens = 4096
        mock_anthropic.transform_schema = lambda s: {**s, "transformed": True}
        return backend

    @staticmethod
    def _prepare(backend: Any, extra: dict[str, Any], **fields: Any) -> dict[str, Any]:
        """Prepare a one-message request with the given extra."""
        request = ChatRequest(
            messages=[{"role": "user", "content": "Hello"}], extra=extra, **fields
        )
        return dict(backend._prepare_request(request))

    @pytest.mark.parametrize("response_format", [None, {"type": "text"}])
    def test_no_structured_output(
        self, mock_anthropic: Any, response_format: dict[str, Any] | None
    ) -> None:
        """No response_format, or text, sends no output format."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            backend = self._backend(mock_anthropic)
            kwargs = self._prepare(backend, {"response_format": response_format})

            assert "output_config" not in kwargs
            assert "response_format" not in kwargs

    def test_json_schema_becomes_output_format(self, mock_anthropic: Any) -> None:
        """json_schema is sent as output_config.format, through transform_schema."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            backend = self._backend(mock_anthropic)
            schema = {"type": "object", "properties": {"name": {"type": "string"}}}
            response_format = {
                "type": "json_schema",
                "json_schema": {"name": "person", "schema": schema},
            }
            kwargs = self._prepare(backend, {"response_format": response_format})

            assert kwargs["output_config"] == {
                "format": {
                    "type": "json_schema",
                    "schema": {**schema, "transformed": True},
                }
            }
            assert "response_format" not in kwargs
            assert "tool_choice" not in kwargs
            assert "tools" not in kwargs

    @pytest.mark.parametrize(
        ("response_format", "match"),
        [
            ({"type": "json_object"}, "not supported by Anthropic"),
            ({"type": "json_schema", "json_schema": {}}, "needs a schema"),
        ],
    )
    def test_unsupported_response_format_raises(
        self, mock_anthropic: Any, response_format: dict[str, Any], match: str
    ) -> None:
        """A format the API can't produce fails before the request."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            backend = self._backend(mock_anthropic)
            with pytest.raises(ValueError, match=match):
                self._prepare(backend, {"response_format": response_format})

    @pytest.mark.parametrize(
        ("schema", "where"),
        [
            (_DictFields.model_json_schema(), ["#/properties/scores"]),
            (_ListOfDicts.model_json_schema(), ["#/properties/rows/items"]),
            (_ExtraAllowed.model_json_schema(), ["#"]),
            (_PatternKeys.model_json_schema(), ["#/properties/by_code"]),
            (
                _Nested.model_json_schema(),
                ["#/$defs/_DictFields/properties/scores", "#/properties/tags/anyOf/0"],
            ),
            ({"type": "object"}, ["#"]),
            ({"type": ["object", "null"], "additionalProperties": {}}, ["#"]),
            (
                {"oneOf": [{"type": "string"}, {"allOf": [{"type": "object"}]}]},
                ["#/oneOf/1/allOf/0"],
            ),
        ],
    )
    def test_object_with_unlisted_keys_raises(
        self, mock_anthropic: Any, schema: dict[str, Any], where: list[str]
    ) -> None:
        """An object whose unlisted keys the API would drop fails, and is named."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            backend = self._backend(mock_anthropic)
            response_format = {"type": "json_schema", "json_schema": {"schema": schema}}
            with pytest.raises(ValueError, match="keys it does not list") as raised:
                self._prepare(backend, {"response_format": response_format})

            assert f" at {', '.join(where)};" in str(raised.value)

    @pytest.mark.parametrize(
        "schema",
        [
            _Plain.model_json_schema(),
            _ExtraForbidden.model_json_schema(),
            _NoFields.model_json_schema(),
            {"type": "object", "additionalProperties": False},
            {"type": "array", "items": {"type": "string"}},
        ],
    )
    def test_object_with_listed_keys_is_sent(
        self, mock_anthropic: Any, schema: dict[str, Any]
    ) -> None:
        """A schema that only omits additionalProperties, or forbids more, is sent."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            backend = self._backend(mock_anthropic)
            response_format = {"type": "json_schema", "json_schema": {"schema": schema}}
            kwargs = self._prepare(backend, {"response_format": response_format})

            sent = kwargs["output_config"]["format"]["schema"]
            assert sent == {**schema, "transformed": True}

    @pytest.mark.parametrize(
        "schema",
        [
            pytest.param(_OPEN, id="root"),
            pytest.param({"type": "object", "properties": {"a": _OPEN}}, id="property"),
            pytest.param({"$ref": "#/$defs/A", "$defs": {"A": _OPEN}}, id="$defs"),
            pytest.param({"anyOf": [_OPEN]}, id="anyOf"),
            pytest.param({"oneOf": [_OPEN]}, id="oneOf"),
            pytest.param({"allOf": [_OPEN]}, id="allOf"),
            pytest.param({"type": "array", "items": _OPEN}, id="items"),
            pytest.param({"type": "array", "prefixItems": [_OPEN]}, id="prefixItems"),
            pytest.param({"type": "array", "contains": _OPEN}, id="contains"),
        ],
    )
    def test_finds_the_open_objects_the_sdk_closes(
        self, schema: dict[str, Any]
    ) -> None:
        """The check looks for open objects where the real SDK closes them."""
        sdk = pytest.importorskip("anthropic")
        from llm_infer.client.backends.providers.anthropic import _find_open_objects

        found = bool(list(_find_open_objects(schema)))

        assert found == _closes_open_object(sdk.transform_schema(schema))

    def test_top_level_response_format_wins(self, mock_anthropic: Any) -> None:
        """A top-level response_format wins over one in extra_body."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            backend = self._backend(mock_anthropic)
            top = {"type": "json_schema", "json_schema": {"schema": {"type": "string"}}}
            nested = {"type": "json_object"}
            extra = {"response_format": top, "extra_body": {"response_format": nested}}
            kwargs = self._prepare(backend, extra)

            assert kwargs["output_config"]["format"]["schema"]["type"] == "string"
            assert "extra_body" not in kwargs

    def test_output_format_keeps_tools_and_effort(self, mock_anthropic: Any) -> None:
        """Structured output leaves tools alone and sits next to effort."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            backend = self._backend(mock_anthropic)
            tools = [{"type": "function", "function": {"name": "get_weather"}}]
            response_format = {
                "type": "json_schema",
                "json_schema": {"schema": _Plain.model_json_schema()},
            }
            kwargs = self._prepare(
                backend,
                {"response_format": response_format, "output_config": {"x": 1}},
                tools=tools,
                reasoning_effort="high",
            )

            assert [t["name"] for t in kwargs["tools"]] == ["get_weather"]
            assert "tool_choice" not in kwargs
            assert kwargs["output_config"]["effort"] == "high"
            assert kwargs["output_config"]["format"]["type"] == "json_schema"
            assert kwargs["output_config"]["x"] == 1

    def test_parse_response_json_text_is_content(self, mock_anthropic: Any) -> None:
        """Structured output arrives as a text block and is returned as content."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend
            from llm_infer.schemas.openai import FinishReason

            backend = AnthropicBackend.__new__(AnthropicBackend)
            backend._anthropic = mock_anthropic
            backend._name = "test"

            mock_block = MagicMock()
            mock_block.type = "text"
            mock_block.text = '{"name": "Alice"}'

            mock_response = MagicMock()
            mock_response.content = [mock_block]
            mock_response.stop_reason = "end_turn"
            mock_response.model = "claude-3"
            mock_response.usage = None

            result = backend._parse_response(mock_response, "claude-3")

            assert result.content == '{"name": "Alice"}'
            assert result.finish_reason == FinishReason.STOP
            assert result.tool_calls is None

    def test_parse_response_regular_tool_call_unaffected(
        self, mock_anthropic: Any
    ) -> None:
        """Test regular tool calls still work when structured output is enabled."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend.__new__(AnthropicBackend)
            backend._anthropic = mock_anthropic
            backend._name = "test"

            mock_block = MagicMock()
            mock_block.type = "tool_use"
            mock_block.name = "get_weather"
            mock_block.id = "call_123"
            mock_block.input = {"city": "NYC"}

            mock_response = MagicMock()
            mock_response.content = [mock_block]
            mock_response.stop_reason = "tool_use"
            mock_response.model = "claude-3"
            mock_response.usage = None

            result = backend._parse_response(mock_response, "claude-3")

            assert result.tool_calls is not None
            assert len(result.tool_calls) == 1
            assert result.tool_calls[0].function.name == "get_weather"
            assert result.content == ""


class TestAnthropicBackendConcurrentClose:
    """Test concurrent request handling during close."""

    @pytest.fixture
    def mock_anthropic(self) -> Any:
        """Create mock anthropic module."""
        from unittest.mock import AsyncMock

        mock_module = MagicMock()
        mock_client = MagicMock()
        mock_async_client = MagicMock()
        mock_async_client.close = AsyncMock()

        mock_module.Anthropic.return_value = mock_client
        mock_module.AsyncAnthropic.return_value = mock_async_client

        mock_module.APIConnectionError = type(
            "APIConnectionError", (Exception,), {"message": "connection error"}
        )
        mock_module.APITimeoutError = type(
            "APITimeoutError", (Exception,), {"message": "timeout"}
        )
        mock_module.APIStatusError = type(
            "APIStatusError",
            (Exception,),
            {"message": "error", "status_code": 500},
        )

        return mock_module

    @pytest.mark.asyncio
    async def test_aclose_waits_for_active_requests(
        self, mock_lg: Logger, mock_anthropic: Any
    ) -> None:
        """Test aclose() waits for in-flight requests to complete."""
        import asyncio

        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend(mock_lg, "test", default_model="claude-3")

            request_started = asyncio.Event()
            allow_response = asyncio.Event()

            async def slow_create(**kwargs: Any) -> MagicMock:
                request_started.set()
                await allow_response.wait()
                mock_response = MagicMock()
                mock_response.content = [MagicMock(type="text", text="done")]
                mock_response.stop_reason = "end_turn"
                mock_response.model = "claude-3"
                mock_response.usage = None
                return mock_response

            async_client = backend._get_async_client()
            async_client.messages.create = slow_create

            request = ChatRequest(messages=[{"role": "user", "content": "Hi"}])

            # Start async request
            chat_task = asyncio.create_task(backend.chat_async(request))
            await request_started.wait()

            # Start close while request is in flight
            close_task = asyncio.create_task(backend.aclose())

            # Close should be waiting (active request count > 0)
            await asyncio.sleep(0.01)
            assert not close_task.done()
            assert backend._active_async_requests == 1

            # Allow the request to complete
            allow_response.set()
            response = await chat_task

            # Now close should complete
            await close_task

            assert response.content == "done"
            assert len(backend._async_clients) == 0

    @pytest.mark.asyncio
    async def test_new_requests_fail_during_close(
        self, mock_lg: Logger, mock_anthropic: Any
    ) -> None:
        """Test new requests fail immediately after close is requested."""
        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend
            from llm_infer.client.errors import BackendUnavailableError

            backend = AnthropicBackend(mock_lg, "test", default_model="claude-3")

            # Request close
            backend._close_requested = True

            # New request should fail
            request = ChatRequest(messages=[{"role": "user", "content": "Hi"}])
            with pytest.raises(BackendUnavailableError, match="Backend is closing"):
                await backend.chat_async(request)

            # Clean up
            backend._close_requested = False
            await backend.aclose()

    @pytest.mark.asyncio
    async def test_multiple_concurrent_requests(
        self, mock_lg: Logger, mock_anthropic: Any
    ) -> None:
        """Test multiple concurrent requests complete successfully."""
        import asyncio

        with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
            from llm_infer.client.backends.providers.anthropic import AnthropicBackend

            backend = AnthropicBackend(mock_lg, "test", default_model="claude-3")

            async def mock_create(**kwargs: Any) -> MagicMock:
                await asyncio.sleep(0.01)
                mock_response = MagicMock()
                mock_response.content = [MagicMock(type="text", text="ok")]
                mock_response.stop_reason = "end_turn"
                mock_response.model = "claude-3"
                mock_response.usage = None
                return mock_response

            async_client = backend._get_async_client()
            async_client.messages.create = mock_create

            request = ChatRequest(messages=[{"role": "user", "content": "Hi"}])

            # Start multiple concurrent requests
            tasks = [asyncio.create_task(backend.chat_async(request)) for _ in range(5)]

            # Verify active count increases
            await asyncio.sleep(0.001)
            assert backend._active_async_requests > 0

            # Wait for all to complete
            responses = await asyncio.gather(*tasks)

            assert len(responses) == 5
            assert all(r.content == "ok" for r in responses)
            assert backend._active_async_requests == 0

            await backend.aclose()
