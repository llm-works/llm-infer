# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Unit tests for LLMClient facade and Factory."""

import asyncio
from collections.abc import AsyncIterator, Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest
from appinfra import Envelope
from appinfra.log import Logger

from llm_infer.client import (
    ChatRequest,
    ChatResponse,
    Factory,
    LLMCallbacks,
    LLMClient,
    LLMRouter,
    ModelConflictError,
    ResponseHolder,
)
from llm_infer.client.backends import (
    Backend,
    BackendContext,
    NativeVertexBackend,
    OpenAICompatibleBackend,
)
from llm_infer.client.backends.auth import StaticAPIKeyAuth
from llm_infer.client.errors import (
    BackendRequestError,
    BackendUnavailableError,
    ConfigError,
)
from llm_infer.client.retry import _retry_reason
from llm_infer.schemas.openai import ChatCompletionUsage, FinishReason


@pytest.fixture
def mock_lg() -> Logger:
    """Create a mock logger for testing."""
    return MagicMock(spec=Logger)


class MockBackend(Backend):
    """Mock backend for testing."""

    def __init__(
        self,
        lg: Logger,
        name: str,
        ctx: BackendContext | None = None,
        default_model: str | None = None,
        responses: list[ChatResponse] | None = None,
    ) -> None:
        super().__init__(lg, name, ctx, default_model)
        self._responses = iter(responses or [])
        self._last_response: ChatResponse | None = None
        self._closed = False
        self._aclosed = False

    @property
    def last_response(self) -> ChatResponse | None:
        return self._last_response

    @property
    def provider(self) -> str:
        return "mock"

    def chat(self, request: ChatRequest) -> ChatResponse:
        if self._ctx.rate_limiter is not None:
            self._ctx.rate_limiter.next()
        response = next(self._responses)
        self._last_response = response
        return response

    def chat_stream(
        self, request: ChatRequest, holder: ResponseHolder | None = None
    ) -> Iterator[str]:
        if self._ctx.rate_limiter is not None:
            self._ctx.rate_limiter.next()
        response = next(self._responses)
        yield from response.content
        self._last_response = response
        if holder is not None:
            holder.value = response

    async def chat_async(self, request: ChatRequest) -> ChatResponse:
        if self._ctx.rate_limiter is not None:
            await asyncio.to_thread(self._ctx.rate_limiter.next)
        response = next(self._responses)
        self._last_response = response
        return response

    async def chat_stream_async(
        self, request: ChatRequest, holder: ResponseHolder | None = None
    ) -> AsyncIterator[str]:
        if self._ctx.rate_limiter is not None:
            await asyncio.to_thread(self._ctx.rate_limiter.next)
        response = next(self._responses)
        for char in response.content:
            yield char
        self._last_response = response
        if holder is not None:
            holder.value = response

    def close(self) -> None:
        self._closed = True

    async def aclose(self) -> None:
        self._aclosed = True


class TestLLMClientInit:
    """Test LLMClient initialization."""

    def test_init_with_backend(self, mock_lg: Logger) -> None:
        """Test client initializes with backend."""
        backend = MockBackend(mock_lg, "test")
        client = LLMClient(lg=mock_lg, backend=backend)
        assert client.backend is backend
        assert client.last_response is None

    def test_init_with_default_model(self, mock_lg: Logger) -> None:
        """Test client stores default model via backend."""
        backend = MockBackend(mock_lg, "test", default_model="gpt-4")
        client = LLMClient(lg=mock_lg, backend=backend)
        assert client.default_model == "gpt-4"


class TestFactory:
    """Test Factory methods."""

    def test_openai_creates_openai_backend(self, mock_lg: Logger) -> None:
        """Test openai() creates OpenAI backend."""
        factory = Factory(mock_lg)
        client = factory.openai(
            base_url="http://test:8000/v1",
            default_model="test-model",
            api_key="test-key",
        )
        assert isinstance(client.backend, OpenAICompatibleBackend)
        assert client.default_model == "test-model"
        client.close()

    def test_from_config_single_backend_returns_router(self, mock_lg: Logger) -> None:
        """Test from_config with single backend config returns router."""
        factory = Factory(mock_lg)
        config = {
            "type": "openai_compatible",
            "base_url": "http://test:8000/v1",
            "model": "test-model",
        }
        router = factory.from_config(config)
        assert isinstance(router, LLMRouter)
        assert router.default == "default"
        assert "default" in router.clients
        router.close()

    def test_from_config_accepts_secret_api_key(self, mock_lg: Logger) -> None:
        """from_config accepts Envelope in nested backends[].api_key.

        The reveal must happen at the outbound header build, not at parse
        time. This guards the xray → llm_infer wiring where LLMConfig
        already stores keys as Envelope.
        """
        factory = Factory(mock_lg)
        config = {
            "default": "openai",
            "backends": {
                "openai": {
                    "type": "openai_compatible",
                    "base_url": "https://api.openai.com/v1",
                    "api_key": Envelope("sk-from-xray"),
                },
            },
        }
        router = factory.from_config(config)
        try:
            backend = router.clients["openai"].backend
            assert isinstance(backend, OpenAICompatibleBackend)
            assert isinstance(backend._auth, StaticAPIKeyAuth)
            assert backend._build_headers()["Authorization"] == "Bearer sk-from-xray"
        finally:
            router.close()

    def test_embeddings_from_config_accepts_secret_api_key(
        self, mock_lg: Logger
    ) -> None:
        """embeddings_from_config accepts Envelope for embedding.api_key."""
        factory = Factory(mock_lg)
        config = {
            "type": "openai",
            "base_url": "https://api.openai.com/v1",
            "model": "text-embedding-3-small",
            "api_key": Envelope("sk-embed-secret"),
        }
        emb_client = factory.embeddings_from_config(config)
        try:
            headers = emb_client.backend._build_headers()
            assert headers["Authorization"] == "Bearer sk-embed-secret"
        finally:
            emb_client.close()

    def test_from_config_multi_backend_returns_router(self, mock_lg: Logger) -> None:
        """Test from_config with multiple backends returns router."""
        factory = Factory(mock_lg)
        config = {
            "default": "local",
            "backends": {
                "local": {
                    "type": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                    "model": "local-model",
                },
                "remote": {
                    "type": "openai_compatible",
                    "base_url": "http://remote:8000/v1",
                    "model": "remote-model",
                },
            },
        }
        router = factory.from_config(config)
        assert isinstance(router, LLMRouter)
        assert router.default == "local"
        assert "local" in router.clients
        assert "remote" in router.clients
        router.close()

    def test_from_config_model_key(self, mock_lg: Logger) -> None:
        """Test from_config reads 'model' config key."""
        factory = Factory(mock_lg)
        config = {
            "type": "openai_compatible",
            "base_url": "http://test:8000/v1",
            "model": "test-model",
        }
        router = factory.from_config(config)
        assert router.clients["default"].default_model == "test-model"
        router.close()

    def test_from_config_uses_first_backend_if_no_default(
        self, mock_lg: Logger
    ) -> None:
        """Test from_config uses first backend when no default specified."""
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "first": {
                    "type": "openai_compatible",
                    "base_url": "http://first:8000/v1",
                },
            },
        }
        router = factory.from_config(config)
        assert isinstance(router, LLMRouter)
        assert router.default == "first"
        router.close()

    def test_from_config_skips_disabled_backends(self, mock_lg: Logger) -> None:
        """Test from_config skips backends with enabled=false."""
        factory = Factory(mock_lg)
        config = {
            "default": "local",
            "backends": {
                "local": {
                    "type": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                },
                "disabled": {
                    "enabled": False,
                    "type": "openai_compatible",
                    "base_url": "http://disabled:8000/v1",
                },
            },
        }
        router = factory.from_config(config)
        assert "local" in router.clients
        assert "disabled" not in router.clients
        router.close()

    def test_from_config_enabled_defaults_to_true(self, mock_lg: Logger) -> None:
        """Test from_config treats missing enabled as true."""
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "no_enabled_key": {
                    "type": "openai_compatible",
                    "base_url": "http://test:8000/v1",
                },
            },
        }
        router = factory.from_config(config)
        assert "no_enabled_key" in router.clients
        router.close()

    def test_from_config_raises_on_no_enabled_backends(self, mock_lg: Logger) -> None:
        """Test from_config raises when all backends disabled."""
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "a": {"enabled": False, "type": "openai_compatible"},
                "b": {"enabled": False, "type": "openai_compatible"},
            },
        }
        with pytest.raises(ValueError, match="No enabled backends"):
            factory.from_config(config)

    def test_from_config_raises_if_default_backend_disabled(
        self, mock_lg: Logger
    ) -> None:
        """Test from_config raises when specified default is disabled."""
        factory = Factory(mock_lg)
        config = {
            "default": "disabled",
            "backends": {
                "disabled": {
                    "enabled": False,
                    "type": "openai_compatible",
                    "base_url": "http://disabled:8000/v1",
                },
                "enabled": {
                    "type": "openai_compatible",
                    "base_url": "http://enabled:8000/v1",
                },
            },
        }
        with pytest.raises(
            ValueError, match="Default backend 'disabled' not in enabled"
        ):
            factory.from_config(config)

    def test_from_config_with_discover_models_false(self, mock_lg: Logger) -> None:
        """Test from_config skips model discovery when disabled."""
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "local": {
                    "type": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                },
            },
        }
        router = factory.from_config(config, discover_models=False)
        assert router.models == {}
        router.close()

    def test_from_config_uses_config_models_without_discovery(
        self, mock_lg: Logger
    ) -> None:
        """Test from_config uses config models list when discovery disabled."""
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "local": {
                    "type": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                    "models": ["llama-3.1-8b", "qwen-2.5-7b"],
                },
            },
        }
        router = factory.from_config(config, discover_models=False)
        assert router.models == {"llama-3.1-8b": "local", "qwen-2.5-7b": "local"}
        router.close()

    def test_from_config_cleans_up_clients_on_model_conflict(
        self, mock_lg: Logger
    ) -> None:
        """Test from_config closes clients when model conflict raises."""
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "a": {
                    "type": "openai_compatible",
                    "base_url": "http://a:8000/v1",
                    "models": ["shared-model"],
                },
                "b": {
                    "type": "openai_compatible",
                    "base_url": "http://b:8000/v1",
                    "models": ["shared-model"],
                },
            },
        }
        with pytest.raises(ModelConflictError) as exc_info:
            factory.from_config(config, discover_models=False)

        assert exc_info.value.model == "shared-model"

    def test_from_config_with_callbacks(self, mock_lg: Logger) -> None:
        """Test from_config passes callbacks to all clients."""
        responses: list[ChatResponse] = []
        callbacks = LLMCallbacks(on_response=lambda req, resp: responses.append(resp))
        factory = Factory(mock_lg)
        config = {
            "default": "a",
            "backends": {
                "a": {
                    "type": "openai_compatible",
                    "base_url": "http://a:8000/v1",
                },
                "b": {
                    "type": "openai_compatible",
                    "base_url": "http://b:8000/v1",
                },
            },
        }
        router = factory.from_config(config, callbacks=callbacks)
        assert router.clients["a"]._callbacks is callbacks
        assert router.clients["b"]._callbacks is callbacks
        router.close()

    def test_from_config_single_backend_with_callbacks(self, mock_lg: Logger) -> None:
        """Test from_config passes callbacks for single-backend config."""
        callbacks = LLMCallbacks(on_response=lambda req, resp: None)
        factory = Factory(mock_lg)
        config = {"type": "openai_compatible", "base_url": "http://a:8000/v1"}
        router = factory.from_config(config, callbacks=callbacks)
        assert router.clients["default"]._callbacks is callbacks
        router.close()


class TestLLMClientSyncAPI:
    """Test LLMClient sync API."""

    def test_chat_returns_response(self, mock_lg: Logger) -> None:
        """Test chat() returns ChatResponse."""
        usage = ChatCompletionUsage(
            prompt_tokens=5, completion_tokens=2, total_tokens=7
        )
        response = ChatResponse(
            content="Hello!", usage=usage, finish_reason=FinishReason.STOP
        )
        backend = MockBackend(mock_lg, "test", responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        result = client.chat(messages=[{"role": "user", "content": "Hi"}])

        assert result.content == "Hello!"
        assert result.usage is not None
        assert result.usage.total_tokens == 7

    def test_chat_stream_yields_tokens(self, mock_lg: Logger) -> None:
        """Test chat_stream() yields tokens."""
        response = ChatResponse(content="Hello")
        backend = MockBackend(mock_lg, "test", responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        tokens = list(client.chat_stream(messages=[{"role": "user", "content": "Hi"}]))

        assert tokens == ["H", "e", "l", "l", "o"]

    def test_last_response_available_after_chat(self, mock_lg: Logger) -> None:
        """Test last_response is available after chat."""
        response = ChatResponse(content="Hello!")
        backend = MockBackend(mock_lg, "test", responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        client.chat(messages=[{"role": "user", "content": "Hi"}])

        assert client.last_response is not None
        assert client.last_response.content == "Hello!"


class TestLLMClientAsyncAPI:
    """Test LLMClient async API."""

    @pytest.mark.asyncio
    async def test_chat_async_returns_response(self, mock_lg: Logger) -> None:
        """Test chat_async() returns ChatResponse."""
        response = ChatResponse(content="Hello!")
        backend = MockBackend(mock_lg, "test", responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        result = await client.chat_async(messages=[{"role": "user", "content": "Hi"}])

        assert result.content == "Hello!"

    @pytest.mark.asyncio
    async def test_chat_stream_async_yields_tokens(self, mock_lg: Logger) -> None:
        """Test chat_stream_async() yields tokens."""
        response = ChatResponse(content="Hello")
        backend = MockBackend(mock_lg, "test", responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        tokens = [
            token
            async for token in client.chat_stream_async(
                messages=[{"role": "user", "content": "Hi"}]
            )
        ]

        assert tokens == ["H", "e", "l", "l", "o"]


class TestLLMClientResourceManagement:
    """Test LLMClient resource management."""

    def test_sync_context_manager(self, mock_lg: Logger) -> None:
        """Test sync context manager closes client."""
        backend = MockBackend(mock_lg, "test", responses=[ChatResponse(content="")])
        with LLMClient(lg=mock_lg, backend=backend) as client:
            assert client.backend is backend
        assert backend._closed

    @pytest.mark.asyncio
    async def test_async_context_manager(self, mock_lg: Logger) -> None:
        """Test async context manager closes client."""
        backend = MockBackend(mock_lg, "test", responses=[ChatResponse(content="")])
        async with LLMClient(lg=mock_lg, backend=backend) as client:
            assert client.backend is backend
        assert backend._aclosed

    def test_close_delegates_to_backend(self, mock_lg: Logger) -> None:
        """Test close() closes backend."""
        backend = MockBackend(mock_lg, "test")
        client = LLMClient(lg=mock_lg, backend=backend)
        client.close()
        assert backend._closed

    @pytest.mark.asyncio
    async def test_aclose_delegates_to_backend(self, mock_lg: Logger) -> None:
        """Test aclose() closes backend."""
        backend = MockBackend(mock_lg, "test")
        client = LLMClient(lg=mock_lg, backend=backend)
        await client.aclose()
        assert backend._aclosed


class TestLLMClientDefaultModel:
    """Test default model handling."""

    def test_uses_default_model_when_not_specified(self, mock_lg: Logger) -> None:
        """Test default model is used when model not specified."""
        response = ChatResponse(content="Hello!")
        backend = MockBackend(
            mock_lg, "test", default_model="default-model", responses=[response]
        )
        client = LLMClient(lg=mock_lg, backend=backend)

        result = client.chat(messages=[{"role": "user", "content": "Hi"}])

        assert result.content == "Hello!"
        assert client.default_model == "default-model"

    def test_explicit_model_overrides_default(self, mock_lg: Logger) -> None:
        """Test explicit model overrides default."""
        response = ChatResponse(content="Hello!")
        backend = MockBackend(
            mock_lg, "test", default_model="default-model", responses=[response]
        )
        client = LLMClient(lg=mock_lg, backend=backend)

        result = client.chat(
            messages=[{"role": "user", "content": "Hi"}],
            model="explicit-model",
        )

        assert result.content == "Hello!"


class TestLLMClientRateLimiting:
    """Test rate limiting integration."""

    def test_can_call_returns_true_without_rate_limiting(self, mock_lg: Logger) -> None:
        """Test can_call() returns True without rate limiter."""
        backend = MockBackend(mock_lg, "test")
        client = LLMClient(lg=mock_lg, backend=backend)

        assert client.can_call() is True

    def test_can_call_returns_true_when_rate_limit_allows(
        self, mock_lg: Logger
    ) -> None:
        """Test can_call() returns True when rate limiter allows."""
        mock_rate_limiter = MagicMock()
        mock_rate_limiter.can_proceed.return_value = True

        ctx = BackendContext(rate_limiter=mock_rate_limiter)
        backend = MockBackend(mock_lg, "test", ctx=ctx)
        client = LLMClient(lg=mock_lg, backend=backend)

        assert client.can_call() is True
        mock_rate_limiter.can_proceed.assert_called_once()

    def test_can_call_returns_false_when_rate_limited(self, mock_lg: Logger) -> None:
        """Test can_call() returns False when rate limited."""
        mock_rate_limiter = MagicMock()
        mock_rate_limiter.can_proceed.return_value = False

        ctx = BackendContext(rate_limiter=mock_rate_limiter)
        backend = MockBackend(mock_lg, "test", ctx=ctx)
        client = LLMClient(lg=mock_lg, backend=backend)

        assert client.can_call() is False

    def test_rate_limiter_enforced_on_chat(self, mock_lg: Logger) -> None:
        """Test rate limiter is called during chat."""
        mock_rate_limiter = MagicMock()
        response = ChatResponse(content="Hello!")

        ctx = BackendContext(rate_limiter=mock_rate_limiter)
        backend = MockBackend(mock_lg, "test", ctx=ctx, responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        client.chat(messages=[{"role": "user", "content": "Hi"}])

        mock_rate_limiter.next.assert_called_once()


class TestLLMClientRetry:
    """Test retry behavior with backoff."""

    def test_retry_on_429_rate_limited(self, mock_lg: Logger) -> None:
        """Test retry on 429 rate limited error."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        response = ChatResponse(content="Success!")
        call_count = 0

        class RetryBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    raise BackendRequestError("Rate limited", status_code=429)
                return next(self._responses)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        result = client.chat(messages=[{"role": "user", "content": "Hi"}])

        assert result.content == "Success!"
        assert call_count == 2

    def test_retry_on_500_internal_server_error(self, mock_lg: Logger) -> None:
        """Test retry on 500 internal server error."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        response = ChatResponse(content="Success!")
        call_count = 0

        class RetryBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    raise BackendRequestError("Internal error", status_code=500)
                return next(self._responses)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        result = client.chat(messages=[{"role": "user", "content": "Hi"}])

        assert result.content == "Success!"
        assert call_count == 2

    def test_retry_on_503_service_unavailable(self, mock_lg: Logger) -> None:
        """Test retry on 503 service unavailable."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        response = ChatResponse(content="Success!")
        call_count = 0

        class RetryBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    raise BackendRequestError("Unavailable", status_code=503)
                return next(self._responses)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        result = client.chat(messages=[{"role": "user", "content": "Hi"}])

        assert result.content == "Success!"
        assert call_count == 2

    def test_retry_on_529_overloaded(self, mock_lg: Logger) -> None:
        """Test retry on 529 overloaded."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        response = ChatResponse(content="Success!")
        call_count = 0

        class RetryBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    raise BackendRequestError("Overloaded", status_code=529)
                return next(self._responses)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        result = client.chat(messages=[{"role": "user", "content": "Hi"}])

        assert result.content == "Success!"
        assert call_count == 2

    def test_retry_on_connection_failure(self, mock_lg: Logger) -> None:
        """Test retry on connection failure."""
        from llm_infer.client import BackendUnavailableError
        from llm_infer.client.backends import RetryConfig

        response = ChatResponse(content="Success!")
        call_count = 0

        class RetryBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    raise BackendUnavailableError("Connection refused")
                return next(self._responses)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        result = client.chat(messages=[{"role": "user", "content": "Hi"}])

        assert result.content == "Success!"
        assert call_count == 2

    def test_retry_on_transport_error(self, mock_lg: Logger) -> None:
        """Test retry on transport error (no status code)."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        response = ChatResponse(content="Success!")
        call_count = 0

        class RetryBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    raise BackendRequestError("Transport error")
                return next(self._responses)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        result = client.chat(messages=[{"role": "user", "content": "Hi"}])

        assert result.content == "Success!"
        assert call_count == 2

    def test_no_retry_on_non_transient_error(self, mock_lg: Logger) -> None:
        """Test no retry on non-transient error (4xx)."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        class RetryBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                raise BackendRequestError("Bad request", status_code=400)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx)
        client = LLMClient(lg=mock_lg, backend=backend)

        with pytest.raises(BackendRequestError) as exc_info:
            client.chat(messages=[{"role": "user", "content": "Hi"}])

        assert exc_info.value.status_code == 400

    def test_retry_timeout_exceeded(self, mock_lg: Logger) -> None:
        """Test retry stops after timeout."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        class RetryBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                raise BackendRequestError("Always fails", status_code=500)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1, timeout=0.01))
        backend = RetryBackend(mock_lg, "test", ctx=ctx)
        client = LLMClient(lg=mock_lg, backend=backend)

        with pytest.raises(BackendRequestError):
            client.chat(messages=[{"role": "user", "content": "Hi"}])

    def test_no_retry_when_backoff_not_configured(self, mock_lg: Logger) -> None:
        """Test no retry when backoff not configured."""
        from llm_infer.client import BackendRequestError

        class FailingBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                raise BackendRequestError("Server error", status_code=500)

        backend = FailingBackend(mock_lg, "test")
        client = LLMClient(lg=mock_lg, backend=backend)

        with pytest.raises(BackendRequestError):
            client.chat(messages=[{"role": "user", "content": "Hi"}])

    @pytest.mark.asyncio
    async def test_retry_async_on_transient_error(self, mock_lg: Logger) -> None:
        """Test async retry on transient error."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        response = ChatResponse(content="Success!")
        call_count = 0

        class RetryBackend(MockBackend):
            async def chat_async(self, request: ChatRequest) -> ChatResponse:
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    raise BackendRequestError("Rate limited", status_code=429)
                return next(self._responses)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        result = await client.chat_async(messages=[{"role": "user", "content": "Hi"}])

        assert result.content == "Success!"
        assert call_count == 2

    def test_backoff_gatekeeper_on_non_transient_error(self, mock_lg: Logger) -> None:
        """Test backoff doesn't retry non-transient errors."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        call_count = 0

        class FailingBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                nonlocal call_count
                call_count += 1
                raise BackendRequestError("Auth failed", status_code=401)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = FailingBackend(mock_lg, "test", ctx=ctx)
        client = LLMClient(lg=mock_lg, backend=backend)

        with pytest.raises(BackendRequestError):
            client.chat(messages=[{"role": "user", "content": "Hi"}])

        assert call_count == 1


class TestLLMClientStreamRetry:
    """Test pre-first-token retry behavior for streaming calls."""

    def test_stream_retries_429_before_first_token(self, mock_lg: Logger) -> None:
        """A 429 at stream setup is retried; the retried stream succeeds."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        response = ChatResponse(content="Hello")
        call_count = 0

        class RetryBackend(MockBackend):
            def chat_stream(
                self, request: ChatRequest, holder: ResponseHolder | None = None
            ) -> Iterator[str]:
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    raise BackendRequestError("Rate limited", status_code=429)
                yield from super().chat_stream(request, holder)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        tokens = list(client.chat_stream(messages=[{"role": "user", "content": "Hi"}]))

        assert "".join(tokens) == "Hello"
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_stream_async_retries_429_before_first_token(
        self, mock_lg: Logger
    ) -> None:
        """A 429 at async stream setup is retried; the retried stream succeeds."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        response = ChatResponse(content="Hello")
        call_count = 0

        class RetryBackend(MockBackend):
            async def chat_stream_async(
                self, request: ChatRequest, holder: ResponseHolder | None = None
            ) -> AsyncIterator[str]:
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    raise BackendRequestError("Rate limited", status_code=429)
                async for token in super().chat_stream_async(request, holder):
                    yield token

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend)

        tokens = [
            token
            async for token in client.chat_stream_async(
                messages=[{"role": "user", "content": "Hi"}]
            )
        ]

        assert "".join(tokens) == "Hello"
        assert call_count == 2

    def test_stream_retry_timeout_exceeded(self, mock_lg: Logger) -> None:
        """Retry stops and raises once the retry budget is exhausted."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        call_count = 0

        class RetryBackend(MockBackend):
            def chat_stream(
                self, request: ChatRequest, holder: ResponseHolder | None = None
            ) -> Iterator[str]:
                nonlocal call_count
                call_count += 1
                raise BackendRequestError("Rate limited", status_code=429)
                yield ""  # unreachable; makes this a generator

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.02, timeout=0.05))
        backend = RetryBackend(mock_lg, "test", ctx=ctx)
        client = LLMClient(lg=mock_lg, backend=backend)

        with pytest.raises(BackendRequestError):
            list(client.chat_stream(messages=[{"role": "user", "content": "Hi"}]))

        assert call_count >= 2

    def test_stream_no_retry_after_first_token(self, mock_lg: Logger) -> None:
        """An error after the first token raises immediately, no retry."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        call_count = 0

        class MidStreamFailBackend(MockBackend):
            def chat_stream(
                self, request: ChatRequest, holder: ResponseHolder | None = None
            ) -> Iterator[str]:
                nonlocal call_count
                call_count += 1
                yield "x"
                raise BackendRequestError("Rate limited", status_code=429)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = MidStreamFailBackend(mock_lg, "test", ctx=ctx)
        client = LLMClient(lg=mock_lg, backend=backend)

        received = []
        with pytest.raises(BackendRequestError):
            for token in client.chat_stream(
                messages=[{"role": "user", "content": "Hi"}]
            ):
                received.append(token)  # noqa: PERF402 - keeps tokens before the error

        assert received == ["x"]
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_stream_async_no_retry_after_first_token(
        self, mock_lg: Logger
    ) -> None:
        """An async error after the first token raises immediately, no retry."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        call_count = 0

        class MidStreamFailBackend(MockBackend):
            async def chat_stream_async(
                self, request: ChatRequest, holder: ResponseHolder | None = None
            ) -> AsyncIterator[str]:
                nonlocal call_count
                call_count += 1
                yield "x"
                raise BackendRequestError("Rate limited", status_code=429)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = MidStreamFailBackend(mock_lg, "test", ctx=ctx)
        client = LLMClient(lg=mock_lg, backend=backend)

        received = []
        with pytest.raises(BackendRequestError):
            async for token in client.chat_stream_async(
                messages=[{"role": "user", "content": "Hi"}]
            ):
                received.append(token)  # noqa: PERF401 - keeps tokens before the error

        assert received == ["x"]
        assert call_count == 1

    def test_stream_no_retry_when_backoff_not_configured(self, mock_lg: Logger) -> None:
        """Without retry config, a setup error raises immediately."""
        from llm_infer.client import BackendRequestError

        call_count = 0

        class FailingBackend(MockBackend):
            def chat_stream(
                self, request: ChatRequest, holder: ResponseHolder | None = None
            ) -> Iterator[str]:
                nonlocal call_count
                call_count += 1
                raise BackendRequestError("Rate limited", status_code=429)
                yield ""  # unreachable; makes this a generator

        backend = FailingBackend(mock_lg, "test")
        client = LLMClient(lg=mock_lg, backend=backend)

        with pytest.raises(BackendRequestError):
            list(client.chat_stream(messages=[{"role": "user", "content": "Hi"}]))

        assert call_count == 1

    def test_stream_retry_fires_on_request_callback(self, mock_lg: Logger) -> None:
        """on_request fires with the retry count on each streaming attempt."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        response = ChatResponse(content="Hi")
        call_count = 0
        attempts: list[int] = []

        class RetryBackend(MockBackend):
            def chat_stream(
                self, request: ChatRequest, holder: ResponseHolder | None = None
            ) -> Iterator[str]:
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    raise BackendRequestError("Rate limited", status_code=429)
                yield from super().chat_stream(request, holder)

        callbacks = LLMCallbacks(on_request=lambda req, retry: attempts.append(retry))
        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])
        client = LLMClient(lg=mock_lg, backend=backend, callbacks=callbacks)

        list(client.chat_stream(messages=[{"role": "user", "content": "Hi"}]))

        assert attempts == [0, 1]

    @pytest.mark.asyncio
    async def test_stream_async_cancel_interrupts_backoff(
        self, mock_lg: Logger
    ) -> None:
        """Task cancellation interrupts a pending backoff sleep promptly."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import RetryConfig

        class RetryBackend(MockBackend):
            async def chat_stream_async(
                self, request: ChatRequest, holder: ResponseHolder | None = None
            ) -> AsyncIterator[str]:
                raise BackendRequestError("Rate limited", status_code=429)
                yield ""  # unreachable; makes this an async generator

        ctx = BackendContext(retry=RetryConfig(base=30.0, max_delay=30.0))
        backend = RetryBackend(mock_lg, "test", ctx=ctx)
        client = LLMClient(lg=mock_lg, backend=backend)

        async def consume() -> None:
            async for _ in client.chat_stream_async(
                messages=[{"role": "user", "content": "Hi"}]
            ):
                pass

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.05)  # let the stream hit the 429 and enter backoff
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)


class TestFactoryRetryConfig:
    """Test Factory retry configuration."""

    def test_from_config_creates_retry(self, mock_lg: Logger) -> None:
        """Test from_config creates retry config."""
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "local": {
                    "type": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                },
            },
            "retry": {
                "base": 2.0,
                "factor": 3.0,
                "max_delay": 120.0,
            },
        }
        router = factory.from_config(config, discover_models=False)
        client = router.get_client()
        assert client.backend.ctx.retry is not None
        assert client.backend.ctx.retry.base == 2.0
        assert client.backend.ctx.retry.factor == 3.0
        assert client.backend.ctx.retry.max_delay == 120.0
        router.close()

    def test_from_config_retry_disabled(self, mock_lg: Logger) -> None:
        """Test from_config with retry disabled."""
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "local": {
                    "type": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                },
            },
        }
        router = factory.from_config(config, discover_models=False)
        client = router.get_client()
        assert client.backend.ctx.retry is None
        router.close()

    def test_from_config_retry_timeout(self, mock_lg: Logger) -> None:
        """Test from_config with retry timeout."""
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "local": {
                    "type": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                },
            },
            "retry": {"timeout": 300.0},
        }
        router = factory.from_config(config, discover_models=False)
        client = router.get_client()
        assert client.backend.ctx.retry is not None
        assert client.backend.ctx.retry.timeout == 300.0
        router.close()

    def test_per_backend_retry_override(self, mock_lg: Logger) -> None:
        """Test per-backend retry config overrides global."""
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "local": {
                    "type": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                    "retry": {"base": 5.0, "max_delay": 30.0},
                },
            },
            "retry": {"base": 1.0, "max_delay": 60.0},
        }
        router = factory.from_config(config, discover_models=False)
        client = router.get_client()
        assert client.backend.ctx.retry is not None
        assert client.backend.ctx.retry.base == 5.0
        assert client.backend.ctx.retry.max_delay == 30.0
        router.close()

    def test_per_backend_rate_limit_override(self, mock_lg: Logger) -> None:
        """Test per-backend rate limit config overrides global."""
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "local": {
                    "type": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                    "rate_limit": {"per_minute": 30},
                },
            },
            "rate_limit": {"per_minute": 60},
        }
        router = factory.from_config(config, discover_models=False)
        client = router.get_client()
        assert client.backend.ctx.rate_limiter is not None
        router.close()


class TestFromBackendConfig:
    """Test Factory.from_backend_config method."""

    def test_from_backend_config_with_rate_limit(self, mock_lg: Logger) -> None:
        """Test from_backend_config creates rate limiter."""
        factory = Factory(mock_lg)
        config = {
            "type": "openai_compatible",
            "base_url": "http://localhost:8000/v1",
            "rate_limit": {"per_minute": 60},
        }
        client = factory.from_backend_config(config)
        assert client.backend.ctx.rate_limiter is not None
        client.close()

    def test_from_backend_config_with_retry(self, mock_lg: Logger) -> None:
        """Test from_backend_config creates retry config."""
        factory = Factory(mock_lg)
        config = {
            "type": "openai_compatible",
            "base_url": "http://localhost:8000/v1",
            "retry": {"base": 2.0, "max_delay": 30.0},
        }
        client = factory.from_backend_config(config)
        assert client.backend.ctx.retry is not None
        assert client.backend.ctx.retry.base == 2.0
        client.close()

    def test_from_backend_config_with_retry_timeout(self, mock_lg: Logger) -> None:
        """Test from_backend_config with retry timeout."""
        factory = Factory(mock_lg)
        config = {
            "type": "openai_compatible",
            "base_url": "http://localhost:8000/v1",
            "retry": {"timeout": 120.0},
        }
        client = factory.from_backend_config(config)
        assert client.backend.ctx.retry is not None
        assert client.backend.ctx.retry.timeout == 120.0
        client.close()

    def test_from_backend_config_with_both_rate_limit_and_retry(
        self, mock_lg: Logger
    ) -> None:
        """Test from_backend_config with both rate limit and retry."""
        factory = Factory(mock_lg)
        config = {
            "type": "openai_compatible",
            "base_url": "http://localhost:8000/v1",
            "rate_limit": {"per_minute": 30},
            "retry": {"base": 1.0},
        }
        client = factory.from_backend_config(config)
        assert client.backend.ctx.rate_limiter is not None
        assert client.backend.ctx.retry is not None
        client.close()


class TestLLMClientCallbacks:
    """Test LLMClient callback functionality."""

    def test_with_callbacks_returns_copy(self, mock_lg: Logger) -> None:
        """with_callbacks returns a new client instance."""
        response = ChatResponse(content="test")
        backend = MockBackend(mock_lg, "test", responses=[response])
        client = LLMClient(mock_lg, backend)
        callbacks = LLMCallbacks(on_response=lambda req, resp: None)

        client_with_cb = client.with_callbacks(callbacks)

        assert client_with_cb is not client
        assert client_with_cb._callbacks is callbacks
        assert client._callbacks is None
        client.close()

    def test_on_response_callback_fires(self, mock_lg: Logger) -> None:
        """on_response callback fires after successful response."""
        response = ChatResponse(content="hello")
        backend = MockBackend(mock_lg, "test", responses=[response])
        captured: list[tuple[ChatRequest, ChatResponse]] = []

        def on_response(req: ChatRequest, resp: ChatResponse) -> None:
            captured.append((req, resp))

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(on_response=on_response)
        )
        result = client.chat([{"role": "user", "content": "hi"}])

        assert result.content == "hello"
        assert len(captured) == 1
        assert captured[0][0].messages == [{"role": "user", "content": "hi"}]
        assert captured[0][1].content == "hello"
        client.close()

    def test_on_request_callback_fires(self, mock_lg: Logger) -> None:
        """on_request callback fires before request."""
        response = ChatResponse(content="hello")
        backend = MockBackend(mock_lg, "test", responses=[response])
        captured: list[tuple[ChatRequest, int]] = []

        def on_request(req: ChatRequest, retry: int) -> None:
            captured.append((req, retry))

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(on_request=on_request)
        )
        client.chat([{"role": "user", "content": "hi"}])

        assert len(captured) == 1
        assert captured[0][1] == 0  # First attempt, retry=0
        client.close()

    def test_on_error_callback_fires(self, mock_lg: Logger) -> None:
        """on_error callback fires after error."""
        backend = MockBackend(mock_lg, "test", responses=[])
        captured: list[tuple[ChatRequest, Exception]] = []

        def on_error(req: ChatRequest, err: Exception) -> None:
            captured.append((req, err))

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(on_error=on_error)
        )

        with pytest.raises(StopIteration):
            client.chat([{"role": "user", "content": "hi"}])

        assert len(captured) == 1
        assert isinstance(captured[0][1], StopIteration)
        client.close()

    def test_context_passed_to_callback(self, mock_lg: Logger) -> None:
        """User context on request is accessible in callbacks."""
        response = ChatResponse(content="hello")
        backend = MockBackend(mock_lg, "test", responses=[response])
        captured_context: list[dict] = []

        def on_response(req: ChatRequest, resp: ChatResponse) -> None:
            if req.context:
                captured_context.append(req.context)

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(on_response=on_response)
        )
        client.chat(
            [{"role": "user", "content": "hi"}],
            context={"op": "planning", "session_id": 42},
        )

        assert len(captured_context) == 1
        assert captured_context[0] == {"op": "planning", "session_id": 42}
        client.close()

    @pytest.mark.asyncio
    async def test_async_on_response_callback_fires(self, mock_lg: Logger) -> None:
        """on_response callback fires for async requests."""
        response = ChatResponse(content="hello")
        backend = MockBackend(mock_lg, "test", responses=[response])
        captured: list[tuple[ChatRequest, ChatResponse]] = []

        def on_response(req: ChatRequest, resp: ChatResponse) -> None:
            captured.append((req, resp))

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(on_response=on_response)
        )
        result = await client.chat_async([{"role": "user", "content": "hi"}])

        assert result.content == "hello"
        assert len(captured) == 1
        await client.aclose()

    def test_on_request_fires_with_retry_count(self, mock_lg: Logger) -> None:
        """on_request callback fires with incrementing retry count during retries."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import BackendContext, RetryConfig

        response = ChatResponse(content="Success!")
        call_count = 0

        class RetryBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                nonlocal call_count
                call_count += 1
                if call_count < 3:
                    raise BackendRequestError("Rate limited", status_code=429)
                return next(self._responses)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])

        request_calls: list[tuple[ChatRequest, int]] = []
        response_calls: list[tuple[ChatRequest, ChatResponse]] = []
        error_calls: list[tuple[ChatRequest, Exception]] = []

        client = LLMClient(lg=mock_lg, backend=backend).with_callbacks(
            LLMCallbacks(
                on_request=lambda req, retry: request_calls.append((req, retry)),
                on_response=lambda req, resp: response_calls.append((req, resp)),
                on_error=lambda req, err: error_calls.append((req, err)),
            )
        )

        result = client.chat(messages=[{"role": "user", "content": "Hi"}])

        assert result.content == "Success!"
        assert call_count == 3
        assert len(request_calls) == 3
        assert request_calls[0][1] == 0
        assert request_calls[1][1] == 1
        assert request_calls[2][1] == 2
        assert len(response_calls) == 1
        assert response_calls[0][1].content == "Success!"
        assert len(error_calls) == 0
        client.close()

    def test_on_retry_fires_with_raw_exception(self, mock_lg: Logger) -> None:
        """on_retry fires once per transient retry with the raw exception."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import BackendContext, RetryConfig

        response = ChatResponse(content="Success!")
        call_count = 0
        transient = BackendRequestError("Rate limited", status_code=429)

        class RetryBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                nonlocal call_count
                call_count += 1
                if call_count < 3:
                    raise transient
                return next(self._responses)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])
        retry_calls: list[tuple[ChatRequest, Exception, int, float]] = []
        error_calls: list[tuple[ChatRequest, Exception]] = []

        client = LLMClient(lg=mock_lg, backend=backend).with_callbacks(
            LLMCallbacks(
                on_retry=lambda req, err, attempt, delay: retry_calls.append(
                    (req, err, attempt, delay)
                ),
                on_error=lambda req, err: error_calls.append((req, err)),
            )
        )

        result = client.chat(messages=[{"role": "user", "content": "Hi"}])

        assert result.content == "Success!"
        assert call_count == 3
        # Two transient failures → two on_retry fires with attempts 1, 2.
        assert len(retry_calls) == 2
        assert retry_calls[0][1] is transient
        assert retry_calls[0][2] == 1
        assert retry_calls[0][3] > 0
        assert retry_calls[1][2] == 2
        # Successful terminal → no on_error.
        assert error_calls == []
        client.close()

    def test_on_retry_not_fired_on_terminal_error(self, mock_lg: Logger) -> None:
        """Non-transient failures skip on_retry and go straight to on_error."""
        from llm_infer.client import BackendRequestError

        class FailingBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                raise BackendRequestError("bad request", status_code=400)

        backend = FailingBackend(mock_lg, "test")
        retry_calls: list[tuple[ChatRequest, Exception, int, float]] = []
        error_calls: list[tuple[ChatRequest, Exception]] = []

        client = LLMClient(lg=mock_lg, backend=backend).with_callbacks(
            LLMCallbacks(
                on_retry=lambda req, err, attempt, delay: retry_calls.append(
                    (req, err, attempt, delay)
                ),
                on_error=lambda req, err: error_calls.append((req, err)),
            )
        )

        with pytest.raises(BackendRequestError):
            client.chat(messages=[{"role": "user", "content": "Hi"}])

        assert retry_calls == []
        assert len(error_calls) == 1
        client.close()

    def test_on_retry_callback_exception_swallowed(self, mock_lg: Logger) -> None:
        """A raising on_retry does not derail the retry loop."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import BackendContext, RetryConfig

        response = ChatResponse(content="ok")
        call_count = 0

        class RetryBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    raise BackendRequestError("Rate limited", status_code=429)
                return next(self._responses)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])

        def bad_on_retry(*_: object) -> None:
            raise RuntimeError("tracker down")

        client = LLMClient(lg=mock_lg, backend=backend).with_callbacks(
            LLMCallbacks(on_retry=bad_on_retry)
        )

        result = client.chat(messages=[{"role": "user", "content": "Hi"}])
        assert result.content == "ok"
        client.close()

    @pytest.mark.asyncio
    async def test_on_retry_fires_async(self, mock_lg: Logger) -> None:
        """on_retry fires on the async path with the raw exception."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import BackendContext, RetryConfig

        response = ChatResponse(content="ok")
        call_count = 0
        transient = BackendRequestError("Rate limited", status_code=429)

        class RetryBackend(MockBackend):
            async def chat_async(self, request: ChatRequest) -> ChatResponse:
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    raise transient
                return next(self._responses)

        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])
        retry_calls: list[tuple[ChatRequest, Exception, int, float]] = []

        client = LLMClient(lg=mock_lg, backend=backend).with_callbacks(
            LLMCallbacks(
                on_retry=lambda req, err, attempt, delay: retry_calls.append(
                    (req, err, attempt, delay)
                )
            )
        )

        result = await client.chat_async(messages=[{"role": "user", "content": "Hi"}])
        assert result.content == "ok"
        assert len(retry_calls) == 1
        assert retry_calls[0][1] is transient
        assert retry_calls[0][2] == 1
        await client.aclose()

    def test_stream_on_retry_fires_on_pre_first_token_error(
        self, mock_lg: Logger
    ) -> None:
        """on_retry fires when a stream error before the first token is retried."""
        from llm_infer.client import BackendRequestError
        from llm_infer.client.backends import BackendContext, RetryConfig

        response = ChatResponse(content="Hi")
        call_count = 0
        transient = BackendRequestError("Rate limited", status_code=429)

        class RetryBackend(MockBackend):
            def chat_stream(
                self, request: ChatRequest, holder: ResponseHolder | None = None
            ) -> Iterator[str]:
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    raise transient
                yield from super().chat_stream(request, holder)

        retry_calls: list[tuple[ChatRequest, Exception, int, float]] = []
        ctx = BackendContext(retry=RetryConfig(base=0.01, max_delay=0.1))
        backend = RetryBackend(mock_lg, "test", ctx=ctx, responses=[response])
        client = LLMClient(
            lg=mock_lg,
            backend=backend,
            callbacks=LLMCallbacks(
                on_retry=lambda req, err, attempt, delay: retry_calls.append(
                    (req, err, attempt, delay)
                )
            ),
        )

        list(client.chat_stream(messages=[{"role": "user", "content": "Hi"}]))

        assert len(retry_calls) == 1
        assert retry_calls[0][1] is transient
        assert retry_calls[0][2] == 1
        client.close()

    def test_stream_on_request_fires_before_stream(self, mock_lg: Logger) -> None:
        """on_request callback fires before streaming starts."""
        response = ChatResponse(content="hello")
        backend = MockBackend(mock_lg, "test", responses=[response])
        request_calls: list[tuple[ChatRequest, int]] = []

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(
                on_request=lambda req, retry: request_calls.append((req, retry))
            )
        )
        tokens = list(client.chat_stream([{"role": "user", "content": "hi"}]))

        assert tokens == ["h", "e", "l", "l", "o"]
        assert len(request_calls) == 1
        assert request_calls[0][1] == 0
        client.close()

    def test_stream_on_response_fires_after_completion(self, mock_lg: Logger) -> None:
        """on_response callback fires after stream completes."""
        response = ChatResponse(content="hello")
        backend = MockBackend(mock_lg, "test", responses=[response])
        response_calls: list[tuple[ChatRequest, ChatResponse]] = []

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(
                on_response=lambda req, resp: response_calls.append((req, resp))
            )
        )
        tokens = list(client.chat_stream([{"role": "user", "content": "hi"}]))

        assert tokens == ["h", "e", "l", "l", "o"]
        assert len(response_calls) == 1
        assert response_calls[0][1].content == "hello"
        client.close()

    def test_stream_on_error_fires_on_failure(self, mock_lg: Logger) -> None:
        """on_error callback fires when streaming fails."""
        from llm_infer.client import BackendRequestError

        class FailingStreamBackend(MockBackend):
            def chat_stream(
                self, request: ChatRequest, holder: ResponseHolder | None = None
            ) -> Iterator[str]:
                raise BackendRequestError("Stream failed", status_code=500)

        backend = FailingStreamBackend(mock_lg, "test", responses=[])
        error_calls: list[tuple[ChatRequest, Exception]] = []

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(on_error=lambda req, err: error_calls.append((req, err)))
        )

        with pytest.raises(BackendRequestError):
            list(client.chat_stream([{"role": "user", "content": "hi"}]))

        assert len(error_calls) == 1
        assert isinstance(error_calls[0][1], BackendRequestError)
        client.close()

    @pytest.mark.asyncio
    async def test_stream_async_callbacks_fire(self, mock_lg: Logger) -> None:
        """Streaming async callbacks fire correctly."""
        response = ChatResponse(content="hello")
        backend = MockBackend(mock_lg, "test", responses=[response])
        request_calls: list[tuple[ChatRequest, int]] = []
        response_calls: list[tuple[ChatRequest, ChatResponse]] = []

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(
                on_request=lambda req, retry: request_calls.append((req, retry)),
                on_response=lambda req, resp: response_calls.append((req, resp)),
            )
        )
        tokens = [
            token
            async for token in client.chat_stream_async(
                [{"role": "user", "content": "hi"}]
            )
        ]

        assert tokens == ["h", "e", "l", "l", "o"]
        assert len(request_calls) == 1
        assert request_calls[0][1] == 0
        assert len(response_calls) == 1
        assert response_calls[0][1].content == "hello"
        await client.aclose()


class TestSendCallbacks:
    """Tests for on_before_send / on_after_send callbacks."""

    def test_on_before_send_fires_before_request(self, mock_lg: Logger) -> None:
        """on_before_send fires before HTTP request with SendContext."""
        from llm_infer.client import SendContext

        response = ChatResponse(content="Hello!")
        backend = MockBackend(mock_lg, "test", responses=[response])
        send_calls: list[SendContext] = []

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(on_before_send=lambda ctx: send_calls.append(ctx))
        )
        client.chat([{"role": "user", "content": "Hi"}])

        assert len(send_calls) == 1
        ctx = send_calls[0]
        assert ctx.attempt == 1
        assert ctx.retry_reason is None
        assert ctx.delay_seconds is None
        assert ctx.backend == "mock"  # MockBackend.provider returns "mock"
        assert ctx.req_id is not None
        client.close()

    def test_on_after_send_fires_after_response(self, mock_lg: Logger) -> None:
        """on_after_send fires after HTTP response with SendResult."""
        from llm_infer.client import SendContext, SendResult

        response = ChatResponse(content="Hello!")
        backend = MockBackend(mock_lg, "test", responses=[response])
        after_calls: list[tuple[SendContext, SendResult]] = []

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(on_after_send=lambda ctx, res: after_calls.append((ctx, res)))
        )
        client.chat([{"role": "user", "content": "Hi"}])

        assert len(after_calls) == 1
        ctx, result = after_calls[0]
        assert ctx.attempt == 1
        assert result.status_code == 200
        assert result.error is None
        assert result.elapsed_ms > 0
        client.close()

    def test_on_after_send_fires_on_error(self, mock_lg: Logger) -> None:
        """on_after_send fires with error details when request fails."""
        from llm_infer.client import BackendRequestError, SendContext, SendResult

        class FailingBackend(MockBackend):
            def chat(self, request: ChatRequest) -> ChatResponse:
                raise BackendRequestError("Server error", status_code=500)

        backend = FailingBackend(mock_lg, "test", responses=[])
        after_calls: list[tuple[SendContext, SendResult]] = []

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(on_after_send=lambda ctx, res: after_calls.append((ctx, res)))
        )

        with pytest.raises(BackendRequestError):
            client.chat([{"role": "user", "content": "Hi"}])

        assert len(after_calls) == 1
        ctx, result = after_calls[0]
        assert result.status_code == 500
        assert isinstance(result.error, BackendRequestError)
        client.close()

    def test_send_callbacks_fire_on_retry(self, mock_lg: Logger) -> None:
        """Send callbacks fire for each attempt during retry."""
        from llm_infer.client import BackendRequestError, SendContext, SendResult
        from llm_infer.client.backends import BackendContext, RetryConfig

        call_count = 0

        class RetryBackend(MockBackend):
            def __init__(self, lg: Logger) -> None:
                super().__init__(lg, "test", responses=[])
                self._ctx = BackendContext(
                    retry=RetryConfig(base=0.01, factor=1, max_delay=0.1, timeout=10)
                )

            @property
            def ctx(self) -> BackendContext:
                return self._ctx

            def chat(self, request: ChatRequest) -> ChatResponse:
                nonlocal call_count
                call_count += 1
                if call_count < 3:
                    raise BackendRequestError("Rate limited", status_code=429)
                return ChatResponse(content="Success!")

        backend = RetryBackend(mock_lg)
        before_calls: list[SendContext] = []
        after_calls: list[tuple[SendContext, SendResult]] = []

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(
                on_before_send=lambda ctx: before_calls.append(ctx),
                on_after_send=lambda ctx, res: after_calls.append((ctx, res)),
            )
        )
        result = client.chat([{"role": "user", "content": "Hi"}])

        assert result.content == "Success!"
        assert len(before_calls) == 3
        assert len(after_calls) == 3

        # First attempt: no retry info
        assert before_calls[0].attempt == 1
        assert before_calls[0].retry_reason is None
        assert before_calls[0].delay_seconds is None

        # Second attempt: has retry info
        assert before_calls[1].attempt == 2
        assert before_calls[1].retry_reason == "rate_limit"
        assert before_calls[1].delay_seconds is not None
        assert before_calls[1].delay_seconds > 0

        # Third attempt: also has retry info
        assert before_calls[2].attempt == 3
        assert before_calls[2].retry_reason == "rate_limit"

        # Check after_send results
        assert after_calls[0][1].status_code == 429
        assert after_calls[1][1].status_code == 429
        assert after_calls[2][1].status_code == 200
        client.close()

    @pytest.mark.parametrize(
        ("error", "reason"),
        [
            (BackendUnavailableError("refused"), "unavailable"),
            (BackendRequestError("limited", status_code=429), "rate_limit"),
            (BackendRequestError("overloaded", status_code=529), "overloaded"),
            (BackendRequestError("failed", status_code=500), "server_error"),
            (BackendRequestError("dropped"), "no_status"),
        ],
    )
    def test_retry_reason_names_the_error(
        self, error: BackendUnavailableError | BackendRequestError, reason: str
    ) -> None:
        """The retry reason says what failed, also without a status code."""
        assert _retry_reason(error) == reason

    @pytest.mark.asyncio
    async def test_async_send_callbacks_fire(self, mock_lg: Logger) -> None:
        """Send callbacks fire for async requests."""
        from llm_infer.client import SendContext, SendResult

        response = ChatResponse(content="Hello!")
        backend = MockBackend(mock_lg, "test", responses=[response])
        before_calls: list[SendContext] = []
        after_calls: list[tuple[SendContext, SendResult]] = []

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(
                on_before_send=lambda ctx: before_calls.append(ctx),
                on_after_send=lambda ctx, res: after_calls.append((ctx, res)),
            )
        )
        await client.chat_async([{"role": "user", "content": "Hi"}])

        assert len(before_calls) == 1
        assert len(after_calls) == 1
        assert before_calls[0].attempt == 1
        assert after_calls[0][1].status_code == 200
        await client.aclose()

    def test_stream_send_callbacks_fire(self, mock_lg: Logger) -> None:
        """Send callbacks fire for streaming requests."""
        from llm_infer.client import SendContext, SendResult

        response = ChatResponse(content="hello")
        backend = MockBackend(mock_lg, "test", responses=[response])
        before_calls: list[SendContext] = []
        after_calls: list[tuple[SendContext, SendResult]] = []

        client = LLMClient(mock_lg, backend).with_callbacks(
            LLMCallbacks(
                on_before_send=lambda ctx: before_calls.append(ctx),
                on_after_send=lambda ctx, res: after_calls.append((ctx, res)),
            )
        )
        tokens = list(client.chat_stream([{"role": "user", "content": "Hi"}]))

        assert tokens == ["h", "e", "l", "l", "o"]
        assert len(before_calls) == 1
        assert len(after_calls) == 1
        assert before_calls[0].attempt == 1
        assert after_calls[0][1].status_code == 200
        client.close()


class TestFactoryVertexNativeFromConfig:
    """``Factory.vertex_natives_from_config`` extracts ``type: vertex_native``
    entries from the shared config shape and returns them keyed by name.
    Chat entries in the same config are ignored — they belong to
    ``from_config``. Disabled entries are dropped from both surfaces."""

    def _vertex_cfg(
        self, project: str = "p", region: str = "us-central1"
    ) -> dict[str, Any]:
        return {
            "type": "vertex_native",
            "project": project,
            "region": region,
            "auth": {"mode": "api_key", "api_key": "test-key"},
        }

    def test_returns_backends_by_name(self, mock_lg: Logger) -> None:
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "vertex_a": self._vertex_cfg(project="proj-a", region="us-central1"),
                "vertex_b": self._vertex_cfg(project="proj-b", region="us-east4"),
            }
        }
        backends = factory.vertex_natives_from_config(config)
        assert set(backends) == {"vertex_a", "vertex_b"}
        assert all(isinstance(b, NativeVertexBackend) for b in backends.values())
        assert backends["vertex_a"]._project == "proj-a"
        assert backends["vertex_b"]._region == "us-east4"

    def test_ignores_chat_entries(self, mock_lg: Logger) -> None:
        # A mixed yaml is the intended use — chat entries land in from_config,
        # vertex_native entries land here, both read the same file.
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "chat_a": {
                    "type": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                },
                "vertex_direct": self._vertex_cfg(),
            }
        }
        backends = factory.vertex_natives_from_config(config)
        assert set(backends) == {"vertex_direct"}

    def test_skips_disabled_entries(self, mock_lg: Logger) -> None:
        factory = Factory(mock_lg)
        cfg = self._vertex_cfg()
        cfg["enabled"] = False
        config = {"backends": {"vertex_off": cfg}}
        assert factory.vertex_natives_from_config(config) == {}

    def test_returns_empty_when_no_vertex_native(self, mock_lg: Logger) -> None:
        # Not an error — chat-only configs are the common case for callers
        # that don't use native Vertex.
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "chat_a": {
                    "type": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                },
            }
        }
        assert factory.vertex_natives_from_config(config) == {}

    def test_merges_global_retry_and_rate_limit(self, mock_lg: Logger) -> None:
        # Same convention as from_config: top-level defaults merge into each
        # per-backend block, per-backend value wins on conflict.
        factory = Factory(mock_lg)
        config = {
            "retry": {"base": 3.0, "timeout": 60},
            "rate_limit": {"per_minute": 200},
            "backends": {
                "vertex_direct": {
                    **self._vertex_cfg(),
                    # override global retry.timeout, inherit base
                    "retry": {"timeout": 40},
                },
            },
        }
        backends = factory.vertex_natives_from_config(config)
        ctx = backends["vertex_direct"]._ctx
        assert ctx.retry is not None
        assert ctx.retry.base == 3.0
        assert ctx.retry.timeout == 40
        assert ctx.rate_limiter is not None
        assert ctx.rate_limiter.per_minute == 200

    def test_missing_project_or_region_raises_at_wire_up(self, mock_lg: Logger) -> None:
        factory = Factory(mock_lg)
        cfg = self._vertex_cfg()
        del cfg["project"]
        config = {"backends": {"vertex_direct": cfg}}
        with pytest.raises(ValueError, match="project.*region.*are required"):
            factory.vertex_natives_from_config(config)


class TestFromConfigFiltersVertexNative:
    """``from_config`` skips ``type: vertex_native`` entries when building
    the router. The dedicated accessor builds them separately, so the router
    never sees a non-chat surface."""

    def test_from_config_skips_vertex_native_entries(self, mock_lg: Logger) -> None:
        factory = Factory(mock_lg)
        config = {
            "default": "chat_a",
            "backends": {
                "chat_a": {
                    "type": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                    "model": "m",
                },
                "vertex_direct": {
                    "type": "vertex_native",
                    "project": "p",
                    "region": "us-central1",
                    "auth": {"mode": "api_key", "api_key": "k"},
                },
            },
        }
        router = factory.from_config(config)
        try:
            assert set(router.clients) == {"chat_a"}
        finally:
            router.close()

    def test_default_pointing_at_vertex_native_raises_config_error(
        self, mock_lg: Logger
    ) -> None:
        factory = Factory(mock_lg)
        config = {
            "default": "vertex_direct",
            "backends": {
                "chat_a": {
                    "type": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                },
                "vertex_direct": {
                    "type": "vertex_native",
                    "project": "p",
                    "region": "us-central1",
                    "auth": {"mode": "api_key", "api_key": "k"},
                },
            },
        }
        with pytest.raises(
            ConfigError, match="Default backend.*vertex_native.*chat backend"
        ):
            factory.from_config(config)

    def test_router_error_names_chat_scope(self, mock_lg: Logger) -> None:
        # Non-chat backends live in their own accessor; the router's error
        # should tell the user that instead of a generic "not found".
        factory = Factory(mock_lg)
        config = {
            "default": "chat_a",
            "backends": {
                "chat_a": {
                    "type": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                    "model": "m",
                },
                "vertex_direct": {
                    "type": "vertex_native",
                    "project": "p",
                    "region": "us-central1",
                    "auth": {"mode": "api_key", "api_key": "k"},
                },
            },
        }
        router = factory.from_config(config)
        try:
            with pytest.raises(ValueError, match="Chat backend.*not found"):
                router.get_client(backend="vertex_direct")
        finally:
            router.close()

    def test_only_vertex_native_backends_raises_clear_error(
        self, mock_lg: Logger
    ) -> None:
        # If all enabled backends are vertex_native, from_config should raise
        # a clear error directing users to vertex_natives_from_config.
        factory = Factory(mock_lg)
        config = {
            "backends": {
                "vertex_a": {
                    "type": "vertex_native",
                    "project": "p",
                    "region": "us-central1",
                    "auth": {"mode": "api_key", "api_key": "k"},
                },
                "vertex_b": {
                    "type": "vertex_native",
                    "project": "p",
                    "region": "us-east4",
                    "auth": {"mode": "api_key", "api_key": "k"},
                },
            },
        }
        with pytest.raises(ConfigError, match="No chat backends.*vertex_natives"):
            factory.from_config(config)
