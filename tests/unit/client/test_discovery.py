# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Unit tests for lazy model discovery."""

import asyncio
from collections.abc import AsyncIterator, Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from appinfra.dot_dict import DotDict
from appinfra.log import Logger

from llm_infer.client import LLMClient, ModelConflictError, ModelDiscovery
from llm_infer.client.backends import Backend, BackendContext
from llm_infer.client.errors import (
    BackendRequestError,
    BackendTimeoutError,
    BackendUnavailableError,
)
from llm_infer.client.types import ChatRequest, ChatResponse, ResponseHolder


@pytest.fixture
def mock_lg() -> Logger:
    """Create a mock logger."""
    return MagicMock(spec=Logger)


class MockBackend(Backend):
    """Mock backend with configurable model list."""

    def __init__(
        self,
        lg: Logger,
        name: str = "mock",
        models: list[str] | None = None,
        ctx: BackendContext | None = None,
        default_model: str | None = None,
    ) -> None:
        super().__init__(lg, name, ctx, default_model)
        self._models = models or []
        self._list_models_called = False
        self._last_response: ChatResponse | None = None

    @property
    def last_response(self) -> ChatResponse | None:
        return self._last_response

    @property
    def provider(self) -> str:
        return "mock"

    def list_models(self) -> list[str]:
        self._list_models_called = True
        return self._models

    def chat(self, request: ChatRequest) -> ChatResponse:
        return ChatResponse(content="mock")

    def chat_stream(
        self, request: ChatRequest, holder: ResponseHolder | None = None
    ) -> Iterator[str]:
        yield "mock"

    async def chat_async(self, request: ChatRequest) -> ChatResponse:
        return ChatResponse(content="mock")

    async def chat_stream_async(
        self, request: ChatRequest, holder: ResponseHolder | None = None
    ) -> AsyncIterator[str]:
        yield "mock"


class TestModelDiscovery:
    """Test ModelDiscovery class."""

    def test_loads_models_from_config(self, mock_lg: Logger) -> None:
        """Test that models from config are loaded immediately."""
        backend = MockBackend(mock_lg, models=["discovered-model"])

        discovery = ModelDiscovery(
            mock_lg,
            backends={"test": backend},
            configs={"test": {"models": ["config-model-1", "config-model-2"]}},
        )

        # Config models should be available immediately
        assert discovery.models == {
            "config-model-1": "test",
            "config-model-2": "test",
        }
        # Backend should NOT have been probed
        assert not backend._list_models_called

    def test_unknown_model_returns_none(self, mock_lg: Logger) -> None:
        """Test that unknown models return None without probing."""
        backend = MockBackend(mock_lg, models=["discovered-model"])

        discovery = ModelDiscovery(
            mock_lg,
            backends={"test": backend},
            configs={"test": {}},
        )

        # Request a model not in config - should return None, no probing
        result = discovery.get_backend_for_model("unknown-model")

        assert result is None
        assert not backend._list_models_called

    def test_no_probe_for_config_models(self, mock_lg: Logger) -> None:
        """Test that config models don't require backend probing."""
        backend = MockBackend(mock_lg, models=["other-model"])

        discovery = ModelDiscovery(
            mock_lg,
            backends={"test": backend},
            configs={"test": {"models": ["config-model"]}},
        )

        # Request a config model - should NOT trigger discovery
        result = discovery.get_backend_for_model("config-model")

        assert result == "test"
        assert not backend._list_models_called

    def test_get_models_for_backend_probes_lazily(self, mock_lg: Logger) -> None:
        """Test that get_models_for_backend probes on first call."""
        backend = MockBackend(mock_lg, models=["model-1", "model-2"])

        discovery = ModelDiscovery(
            mock_lg,
            backends={"test": backend},
            configs={"test": {}},
        )

        # First call should probe
        models = discovery.get_models_for_backend("test")
        assert backend._list_models_called
        assert models == ["model-1", "model-2"]

        # Reset call tracking
        backend._list_models_called = False

        # Second call should not probe again
        models = discovery.get_models_for_backend("test")
        assert not backend._list_models_called

    def test_config_model_conflict_raises(self, mock_lg: Logger) -> None:
        """Test that conflicting models in config raise ModelConflictError."""
        backend1 = MockBackend(mock_lg, name="backend1")
        backend2 = MockBackend(mock_lg, name="backend2")

        with pytest.raises(ModelConflictError) as exc_info:
            ModelDiscovery(
                mock_lg,
                backends={"backend1": backend1, "backend2": backend2},
                configs={
                    "backend1": {"models": ["shared"]},
                    "backend2": {"models": ["shared"]},
                },
            )

        assert exc_info.value.model == "shared"
        assert exc_info.value.backend1 == "backend1"
        assert exc_info.value.backend2 == "backend2"

    def test_discovered_backends_tracked(self, mock_lg: Logger) -> None:
        """Test that discovered backends are tracked."""
        backend = MockBackend(mock_lg, models=["model"])

        discovery = ModelDiscovery(
            mock_lg,
            backends={"test": backend},
            configs={"test": {}},
        )

        # Config models mark backend as discovered
        assert discovery.discovered_backends == set()

        discovery.get_models_for_backend("test")

        assert discovery.discovered_backends == {"test"}

    def test_discover_all(self, mock_lg: Logger) -> None:
        """Test discover_all probes all backends."""
        backend1 = MockBackend(mock_lg, name="backend1", models=["model-1"])
        backend2 = MockBackend(mock_lg, name="backend2", models=["model-2"])

        discovery = ModelDiscovery(
            mock_lg,
            backends={"backend1": backend1, "backend2": backend2},
            configs={"backend1": {}, "backend2": {}},
        )

        models = discovery.discover_all()

        assert backend1._list_models_called
        assert backend2._list_models_called
        assert models == {"model-1": "backend1", "model-2": "backend2"}

    def test_loads_default_model_from_config(self, mock_lg: Logger) -> None:
        """Test that default model field is registered for routing."""
        backend = MockBackend(mock_lg)

        discovery = ModelDiscovery(
            mock_lg,
            backends={"gemini": backend},
            configs={"gemini": {"model": "gemini-2.5-flash"}},
        )

        # Default model should be routable without explicit models list
        assert discovery.get_backend_for_model("gemini-2.5-flash") == "gemini"

    def test_models_list_takes_precedence_over_default(self, mock_lg: Logger) -> None:
        """Test that models list registration happens before default model."""
        backend1 = MockBackend(mock_lg, name="backend1")
        backend2 = MockBackend(mock_lg, name="backend2")

        discovery = ModelDiscovery(
            mock_lg,
            backends={"backend1": backend1, "backend2": backend2},
            configs={
                "backend1": {"models": ["shared-model"]},
                "backend2": {"model": "shared-model"},
            },
        )

        # models list should win - backend2's default model is skipped
        assert discovery.get_backend_for_model("shared-model") == "backend1"


class TestLookup:
    """What a lookup keeps, and what a request does without its answer."""

    @pytest.fixture
    def backend(self, mock_lg: Logger) -> MockBackend:
        """A backend for the model "auto" that lists the model "real"."""
        return MockBackend(mock_lg, name="b", models=["real"], default_model="auto")

    @pytest.fixture
    def discovery(self, mock_lg: Logger, backend: MockBackend) -> ModelDiscovery:
        """Discovery over that backend."""
        return ModelDiscovery(mock_lg, {"b": backend}, {"b": DotDict(model="auto")})

    def test_known_model_does_not_probe(
        self, discovery: ModelDiscovery, backend: MockBackend
    ) -> None:
        """ "auto" stays as it is until the backend has listed its models."""
        assert discovery.known_model("b", None, "auto") == "auto"
        assert not backend._list_models_called
        assert discovery.resolve_model("b", "auto") == "real"
        assert discovery.known_model("b", "default", "auto") == "real"
        assert discovery.known_model("b", "other", "auto") == "other"

    def test_default_is_auto_without_a_configured_model(
        self, discovery: ModelDiscovery
    ) -> None:
        """Omitting the model is not: the server then uses its own default."""
        assert discovery.known_model("b", "default") == "auto"
        assert discovery.resolve_model("b", "default") == "real"
        assert discovery.resolve_model("b", "default", "configured") == "configured"
        assert discovery.resolve_model("b", None) is None

    @pytest.mark.parametrize("answer", [BackendUnavailableError("down"), [[]]])
    def test_only_models_are_kept(
        self, discovery: ModelDiscovery, backend: MockBackend, answer: Any
    ) -> None:
        """After a failure or an empty list the backend is asked again."""
        with patch.object(backend, "list_models", side_effect=answer):
            assert discovery.resolve_model("b", "auto") is None
        assert discovery.discovered_backends == set()
        assert discovery.resolve_model("b", "auto") == "real"

    def test_clear_auto_cache_asks_again(
        self, discovery: ModelDiscovery, backend: MockBackend
    ) -> None:
        """The next "auto" gets what the backend lists by then."""
        assert discovery.resolve_model("b", "auto") == "real"
        backend._models = ["new"]
        assert discovery.resolve_model("b", "auto") == "real"
        discovery.clear_auto_cache()
        assert discovery.resolve_model("b", "auto") == "new"

    def test_clear_auto_cache_keeps_configured_models(self, mock_lg: Logger) -> None:
        """A backend with a models list in its config is never asked."""
        backend = MockBackend(mock_lg, models=["listed"])
        config = DotDict(models=["configured"])
        discovery = ModelDiscovery(mock_lg, {"b": backend}, {"b": config})
        discovery.clear_auto_cache("b")
        assert discovery.resolve_model("b", "auto") == "configured"

    @pytest.mark.parametrize(
        ("listed", "cleared", "now", "routes"),
        [
            ("k", None, "m", {"m": "z", "n": "a"}),
            ("m", "a", "m", {"m": "z", "n": "a"}),
        ],
        ids=["both", "one"],
    )
    def test_clear_auto_cache_routes_anew(
        self,
        mock_lg: Logger,
        listed: str,
        cleared: str | None,
        now: str,
        routes: dict[str, str],
    ) -> None:
        """A model "a" no longer lists goes to "z", which does."""
        a, z = MockBackend(mock_lg, models=["m"]), MockBackend(mock_lg, models=[listed])
        discovery = ModelDiscovery(mock_lg, {"a": a, "z": z}, {})
        assert discovery.discover_all()["m"] == "a"
        a._models, z._models = ["n"], [now]
        discovery.clear_auto_cache(cleared)
        assert discovery.discover_all() == routes
        assert discovery.get_backend_for_model("m") == "z"

    def test_clear_auto_cache_keeps_configured_routes(self, mock_lg: Logger) -> None:
        """Those of a models list and those of a default model."""
        backends = {n: MockBackend(mock_lg, name=n, models=["x"]) for n in "ab"}
        configs = {"a": DotDict(models=["m"]), "b": DotDict(model="own")}
        discovery = ModelDiscovery(mock_lg, backends, configs)
        discovery.discover_all()
        discovery.clear_auto_cache()
        assert discovery.models == {"m": "a", "own": "b"}

    @pytest.mark.parametrize("on_a_loop", [False, True])
    def test_returned_list_is_the_callers(
        self, discovery: ModelDiscovery, on_a_loop: bool
    ) -> None:
        """What they do to it doesn't change what "auto" means."""
        models = discovery.look_up("b")
        if on_a_loop:
            models = asyncio.run(discovery.look_up_async("b"))
        models.insert(0, "mine")
        assert discovery.resolve_model("b", "auto") == "real"

    def test_request_fails_with_a_lookup_that_times_out(
        self, mock_lg: Logger, discovery: ModelDiscovery, backend: MockBackend
    ) -> None:
        """As it would have itself, rather than go out for "auto"."""
        client = LLMClient(mock_lg, backend, discovery)
        with (
            patch.object(backend, "list_models", side_effect=BackendTimeoutError("t")),
            pytest.raises(BackendTimeoutError),
        ):
            client.chat([])

    def test_request_goes_out_when_there_is_no_list(
        self, mock_lg: Logger, discovery: ModelDiscovery, backend: MockBackend
    ) -> None:
        """The failure is logged, with its exception."""
        client = LLMClient(mock_lg, backend, discovery)
        error = BackendRequestError("not found", status_code=404)
        with patch.object(backend, "list_models", side_effect=error):
            assert client.chat([]).content == "mock"
        extra = {"backend": "b", "exception": error}
        mock_lg.warning.assert_any_call("model lookup failed", extra=extra)

    @pytest.mark.parametrize("answer", [BackendRequestError("no", 403), [[]]])
    def test_backend_that_needs_no_list_is_asked_once(
        self,
        mock_lg: Logger,
        discovery: ModelDiscovery,
        backend: MockBackend,
        answer: Any,
    ) -> None:
        """Whether it refuses the list or has nothing on it; one warning is enough."""
        client = LLMClient(mock_lg, backend, discovery)
        with patch.object(backend, "list_models", side_effect=answer) as list_models:
            assert [client.chat([]).content for _ in range(3)] == ["mock"] * 3
        assert list_models.call_count == 1
        assert mock_lg.warning.call_count == 1
