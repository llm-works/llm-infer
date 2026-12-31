# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Model discovery and resolution for multi-backend routing.

ModelDiscovery handles:
1. Model→backend routing (which backend serves which model)
2. Model name resolution ("auto"/"default" → actual model)
3. Lazy probing of backends for available models
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING

from appinfra.dot_dict import DotDict
from appinfra.log import Logger

from .errors import ModelConflictError

if TYPE_CHECKING:
    from .backends import Backend

# Reserved model names that require resolution
# - "auto": Probe backend via list_models(), pick first available
# - "default": Use configured default_model for this backend, "auto" without one
RESERVED_MODEL_NAMES = frozenset({"auto", "default"})


class _AbandonedError(Exception):
    """The call that was asking a backend for its models was cancelled."""


class ModelDiscovery:
    """Model discovery and resolution for multi-backend routing.

    Handles:
    - Model→backend routing table (from config or lazy discovery)
    - "auto"/"default" model name resolution
    - Lazy probing via get_models_for_backend()

    Example:
        discovery = ModelDiscovery(lg, backends, configs)

        # Routing: which backend serves "gpt-4"?
        backend = discovery.get_backend_for_model("gpt-4")

        # Resolution: what model to use for "auto" on backend "local"?
        model = discovery.resolve_model("local", "auto", default_model=None)
    """

    def __init__(
        self,
        lg: Logger,
        backends: dict[str, Backend],
        configs: dict[str, DotDict],
    ) -> None:
        """Initialize model discovery.

        Args:
            lg: Logger instance.
            backends: Backend name to Backend instance mapping.
            configs: Backend name to config (DotDict) mapping.
        """
        self._lg = lg
        self._backends = backends
        self._configs = configs
        self._lock = threading.Lock()  # guards the four below
        self._model_to_backend: dict[str, str] = {}
        self._backend_models: dict[str, list[str]] = {}
        # Lookups under way. Sync callers don't wait for an event loop's: on
        # that loop's own thread they would wait forever
        self._lookups: dict[str, Future[list[str]]] = {}
        self._async_lookups: dict[str, Future[list[str]]] = {}

        # Pre-populate from config (no probing)
        self._load_from_config()

    def _load_from_config(self) -> None:
        """Load model mappings from config-specified models lists and default models.

        Raises:
            ModelConflictError: If the same model appears in multiple backend configs.
        """
        for name, config in self._configs.items():
            # Register explicit models list
            config_models: list[str] = config.get("models", [])
            if config_models:
                self._backend_models[name] = list(config_models)
            for model in config_models:
                if model in self._model_to_backend:
                    existing = self._model_to_backend[model]
                    raise ModelConflictError(model, existing, name)
                self._model_to_backend[model] = name

            # Also register the default model if not already mapped
            default_model = config.get("model")
            if default_model and default_model not in self._model_to_backend:
                self._model_to_backend[default_model] = name

    @property
    def models(self) -> dict[str, str]:
        """Current model-to-backend mapping (read-only copy)."""
        with self._lock:
            return dict(self._model_to_backend)

    @property
    def discovered_backends(self) -> set[str]:
        """Set of backends not to be asked for their models (read-only copy)."""
        with self._lock:
            return set(self._backend_models)

    # =========================================================================
    # Routing: model → backend
    # =========================================================================

    def get_backend_for_model(self, model: str) -> str | None:
        """Get backend for a model from the routing table.

        Does NOT probe backends. Returns None for unknown models, letting
        the router fall back to the default backend.

        Args:
            model: Model ID to look up.

        Returns:
            Backend name if found in routing table, None otherwise.
        """
        with self._lock:
            return self._model_to_backend.get(model)

    # =========================================================================
    # Resolution: "auto"/"default" → actual model
    # =========================================================================

    def resolve_model(
        self,
        backend_name: str,
        model: str | None,
        default_model: str | None = None,
    ) -> str | None:
        """Resolve model name to actual model for a backend.

        Handles reserved names:
        - None: Use default_model config, which may be None too
        - "default": Use default_model config, or "auto" without one
        - "auto": Probe backend, pick first available model

        Args:
            backend_name: Backend to resolve for.
            model: Model name from request (may be None or reserved).
            default_model: Configured default model for this backend.

        Returns:
            Resolved model name, or None if no model available.
        """
        known = self.known_model(backend_name, model, default_model)
        if known != "auto":
            return known
        models = self.get_models_for_backend(backend_name)
        if not models:
            self._lg.warning(
                f"no models found for backend '{backend_name}', 'auto' resolution failed"
            )
            return None
        return models[0]

    def known_model(
        self,
        backend_name: str,
        model: str | None,
        default_model: str | None = None,
    ) -> str | None:
        """resolve_model() without a probe: "auto" until the models are known."""
        if model is None:
            model = default_model
        elif model == "default":
            model = default_model or "auto"
        if model != "auto":
            return model
        with self._lock:
            models = self._backend_models.get(backend_name)
        return models[0] if models else model

    # =========================================================================
    # Probing: lazy model discovery
    # =========================================================================

    def get_models_for_backend(self, name: str) -> list[str]:
        """Get models for a backend, probing lazily if needed.

        Args:
            name: Backend name.

        Returns:
            List of model IDs available on this backend; empty if it could not
            be asked, which is logged.

        Raises:
            ValueError: If backend name is not known.
        """
        if name not in self._backends:
            raise ValueError(f"Unknown backend: {name}")
        try:
            return self.look_up(name)
        except Exception as e:
            self._lg.warning(
                f"failed to discover models from backend '{name}'",
                extra={"exception": e},
            )
            return []

    def look_up(self, name: str) -> list[str]:
        """Return a backend's models, asking it unless they are known.

        Calls made meanwhile share the answer. Only models are kept: after a
        failure or an empty list the next call asks again, until
        go_without_list().

        Raises:
            BackendError: If the backend could not be asked.
        """
        while True:
            future, mine = self._join(name, self._lookups)
            if mine:
                with self._answering(name, self._lookups, future):
                    models = self._backends[name].list_models()
                    future.set_result(self._keep(name, models))
            with suppress(_AbandonedError):
                return list(future.result())

    async def look_up_async(self, name: str) -> list[str]:
        """look_up() for an event loop, which it does not block."""
        while True:
            future, mine = self._join(name, self._async_lookups)
            if mine:
                with self._answering(name, self._async_lookups, future):
                    models = await self._backends[name].list_models_async()
                    future.set_result(self._keep(name, models))
            with suppress(_AbandonedError):
                models = await asyncio.wrap_future(future)
                return list(models)

    def _join(
        self, name: str, lookups: dict[str, Future[list[str]]]
    ) -> tuple[Future[list[str]], bool]:
        """The backend's answer, and whether the caller is the one to get it."""
        with self._lock:
            if name in lookups:
                return lookups[name], False
            future: Future[list[str]] = Future()
            if name in self._backend_models:
                future.set_result(self._backend_models[name])
                return future, False
            # Running, so that a cancelled call doesn't cancel it for the others
            future.set_running_or_notify_cancel()
            lookups[name] = future
            return future, True

    @contextmanager
    def _answering(
        self,
        name: str,
        lookups: dict[str, Future[list[str]]],
        future: Future[list[str]],
    ) -> Iterator[None]:
        """End the lookup with the block, whose error goes to all who wait."""
        error: Exception | None = None
        try:
            yield
        except Exception as e:
            error = e
        except BaseException:  # cancelled: one of the others is to ask
            error = _AbandonedError()
            raise
        finally:
            with self._lock:
                del lookups[name]
            if error is not None:
                future.set_exception(error)

    def _keep(self, name: str, models: list[str]) -> list[str]:
        """Remember the models a backend listed, if any, and route them to it."""
        self._lg.debug(
            f"discovered models from backend '{name}'",
            extra={"models": models, "count": len(models)},
        )
        if models:
            with self._lock:
                self._backend_models[name] = models
                self._add_models_to_routing(name, models)
        else:
            self._lg.warning("backend lists no models", extra={"backend": name})
        return models

    def go_without_list(self, name: str) -> None:
        """Take a backend as one that lists no models, and don't ask it again."""
        with self._lock:
            self._backend_models.setdefault(name, [])

    def _add_models_to_routing(self, name: str, models: list[str]) -> None:
        """Add discovered models to routing table, skipping conflicts."""
        for model in models:
            if model in self._model_to_backend:
                existing = self._model_to_backend[model]
                if existing != name:
                    self._lg.debug(
                        f"model '{model}' already routed to '{existing}', "
                        f"ignoring discovery from '{name}'"
                    )
                continue
            self._model_to_backend[model] = name

    def discover_all(self) -> dict[str, str]:
        """Probe all backends for models.

        Returns:
            Complete model-to-backend mapping after discovery.
        """
        for name in self._backends:
            self.get_models_for_backend(name)
        return self.models

    def clear_auto_cache(self, backend_name: str | None = None) -> None:
        """Forget the models a backend listed, so that "auto" asks it again.

        Their routes go too; what the config says stays.

        Args:
            backend_name: Specific backend to clear, or None for all.
        """
        names = list(self._backends) if backend_name is None else [backend_name]
        with self._lock:
            for name in names:
                self._backend_models.pop(name, None)
            self._model_to_backend.clear()
            self._load_from_config()
            for name, models in self._backend_models.items():
                self._add_models_to_routing(name, models)
