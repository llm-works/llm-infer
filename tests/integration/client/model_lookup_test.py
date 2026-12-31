# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Calls with the model "auto", sent to a server that knows one model by name."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import MagicMock

import pytest
from appinfra.log import Logger

from llm_infer.client import (
    Factory,
    FallbackClient,
    LLMCallbacks,
    LLMRouter,
    ModelDiscovery,
)
from llm_infer.client.backends import Backend
from llm_infer.client.errors import BackendRequestError, BackendUnavailableError
from llm_infer.client.strategies import DefaultStrategy
from llm_infer.client.strategy import RoutingDecision, RoutingResult

USER = [{"role": "user", "content": "hi"}]
CALLERS = 5
WAIT_S = 5.0
"""Failure deadline for waits on other threads; passing runs never reach it."""

_PATHS = ["chat", "chat_stream", "chat_async", "chat_stream_async"]


class _Server(ThreadingHTTPServer):
    """Serves the model "real" and answers 404 for any other name.

    It refuses connections until listen(). A lookup waits for ``gate``.
    """

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler, bind_and_activate=False)
        self.server_bind()
        self.base_url = f"http://127.0.0.1:{self.server_address[1]}/v1"
        self.gate = threading.Event()
        self.gate.set()
        self.asked = threading.Event()  # a lookup has arrived
        self.gate_expired = False
        self.lists_models = True
        self.knows_any = False
        self.chat_status = 200
        self.lookups = 0
        self.names: list[str | None] = []  # the model of each chat request
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)

    def listen(self) -> None:
        """Accept connections from now on."""
        self.server_activate()
        self._thread.start()

    def close(self) -> None:
        """Stop serving, if it does, and close the socket."""
        self.gate.set()
        if self._thread.is_alive():
            self.shutdown()
        self.server_close()


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the test output clean."""

    def _reply(self, status: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """List the models."""
        self.server.lookups += 1
        self.server.asked.set()
        if not self.server.gate.wait(WAIT_S):
            self.server.gate_expired = True
        if self.server.lists_models:
            self._reply(200, b'{"data": [{"id": "real"}]}')
        else:
            self._reply(404, b"{}")

    def do_POST(self) -> None:
        """Answer a chat request, if it names a model there is."""
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.names.append(request["model"])
        if self.server.chat_status != 200:
            self._reply(self.server.chat_status, b"{}")
        elif request["model"] != "real" and not self.server.knows_any:
            self._reply(404, b'{"error": "no such model"}')
        elif request["stream"]:
            chunk = {"choices": [{"index": 0, "delta": {"content": "ok"}}]}
            events = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
            self._reply(200, events.encode(), "text/event-stream")
        else:
            message = {"role": "assistant", "content": "ok"}
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            self._reply(200, json.dumps({"choices": [choice]}).encode())


@pytest.fixture
def server() -> Iterator[_Server]:
    """A server that does not listen yet."""
    server = _Server()
    yield server
    server.close()


def _config(server: _Server, **extra: Any) -> dict[str, Any]:
    """The backend config for *server*, with the model "auto"."""
    base = {"type": "openai_compatible", "base_url": server.base_url, "model": "auto"}
    return {**base, "timeout": 2 * WAIT_S, **extra}


def _router(
    server: _Server, callbacks: LLMCallbacks | None = None, **extra: Any
) -> LLMRouter:
    """A client of *server* as a program makes it from its config."""
    router = Factory(MagicMock(spec=Logger)).from_config(
        _config(server, **extra), callbacks=callbacks
    )
    assert isinstance(router, LLMRouter)
    return router


async def _collect(client: Any) -> str:
    """The whole reply of an async stream."""
    return "".join([token async for token in client.chat_stream_async(USER)])


def _call(client: Any, path: str) -> str:
    """Send one request through the named method and return the reply."""
    if path == "chat":
        return str(client.chat(USER).content)
    if path == "chat_stream":
        return "".join(client.chat_stream(USER))
    if path == "chat_async":
        return str(asyncio.run(client.chat_async(USER)).content)
    return asyncio.run(_collect(client))


@pytest.mark.parametrize("path", _PATHS)
def test_lookup_is_retried_until_the_server_is_up(server: _Server, path: str) -> None:
    """A lookup that finds no server is retried as a request is."""
    errors: list[Exception] = []

    def on_retry(_request: Any, error: Exception, *_: Any) -> None:
        errors.append(error)
        if len(errors) == 1:
            server.listen()

    callbacks = LLMCallbacks(on_retry=on_retry)
    router = _router(server, callbacks, retry={"base": 0.001, "timeout": WAIT_S})
    assert _call(router, path) == "ok"
    assert [type(e) for e in errors] == [BackendUnavailableError]
    assert server.names == ["real"]


@pytest.mark.parametrize("path", _PATHS)
def test_failed_lookup_is_not_remembered(server: _Server, path: str) -> None:
    """Without retries the call fails, and the next one asks the server again."""
    router = _router(server)
    with pytest.raises(BackendUnavailableError):
        _call(router, path)
    server.listen()
    assert _call(router, path) == "ok"
    assert server.names == ["real"]


def _all_started(server: _Server) -> LLMCallbacks:
    """Callbacks that let the server answer lookups once every caller is under way."""
    server.gate.clear()
    lock, started = threading.Lock(), []

    def on_request(*_: Any) -> None:
        with lock:
            started.append(1)
            if len(started) == CALLERS:
                server.gate.set()

    return LLMCallbacks(on_request=on_request)


@pytest.mark.parametrize("path", _PATHS)
def test_first_calls_of_several_threads_share_a_lookup(
    server: _Server, path: str
) -> None:
    """Every thread's call goes out with the server's model."""
    server.listen()
    router = _router(server, _all_started(server))
    with ThreadPoolExecutor(CALLERS) as pool:
        calls = [pool.submit(_call, router, path) for _ in range(CALLERS)]
    assert [call.result() for call in calls] == ["ok"] * CALLERS
    assert server.names == ["real"] * CALLERS
    assert server.lookups == 1


def test_first_calls_of_one_loop_share_a_lookup(server: _Server) -> None:
    """Coroutines that call at once wait for one lookup."""
    server.listen()
    router = _router(server, _all_started(server))

    async def calls() -> list[str]:
        replies = [router.chat_async(USER) for _ in range(CALLERS)]
        return [reply.content for reply in await asyncio.gather(*replies)]

    assert asyncio.run(calls()) == ["ok"] * CALLERS
    assert (server.names, server.lookups) == (["real"] * CALLERS, 1)


async def _asked(server: _Server) -> None:
    """Wait for a lookup to reach the server, held there by its gate."""
    assert await asyncio.to_thread(server.asked.wait, WAIT_S)


def test_lookup_leaves_the_event_loop_free(server: _Server) -> None:
    """The loop runs on while the server takes its time to list its models."""
    server.listen()
    server.gate.clear()
    router = _router(server)

    async def main() -> str:
        call = asyncio.create_task(router.chat_async(USER))
        await _asked(server)
        server.gate.set()  # from the loop, which a blocking lookup would hold up
        return (await call).content

    assert asyncio.run(main()) == "ok"
    assert not server.gate_expired


@pytest.mark.parametrize("path", ["chat_async", "chat_stream_async"])
def test_lookup_waits_for_its_rate_limit_on_a_loop(server: _Server, path: str) -> None:
    """A lookup whose slot has yet to come waits for it."""
    server.listen()
    router = _router(server, rate_limit={"per_minute": 6000})
    assert _call(router, path) == "ok"
    assert server.names == ["real"]


@pytest.mark.parametrize(("cancelled", "lookups"), [(0, 2), (1, 1)])
def test_cancelled_call_leaves_the_others_their_lookup(
    server: _Server, cancelled: int, lookups: int
) -> None:
    """Whether the call that asks the server is cancelled or one that waits for it."""
    server.listen()
    server.gate.clear()
    router = _router(server)

    async def main() -> str:
        calls = [asyncio.create_task(router.chat_async(USER)) for _ in range(2)]
        await _asked(server)
        calls[cancelled].cancel()
        with pytest.raises(asyncio.CancelledError):
            await calls[cancelled]
        server.gate.set()
        return (await calls[1 - cancelled]).content

    assert asyncio.run(main()) == "ok"
    assert (server.names, server.lookups) == (["real"], lookups)


@pytest.mark.parametrize("path", _PATHS)
def test_server_without_a_model_list_is_sent_auto(server: _Server, path: str) -> None:
    """Such a server may take any name."""
    server.lists_models, server.knows_any = False, True
    server.listen()
    assert _call(_router(server), path) == "ok"
    assert server.names == ["auto"]


def test_can_call_does_not_ask_the_server(server: _Server) -> None:
    """can_call() is for event loops, which a lookup would block."""
    server.listen()
    assert _router(server).can_call()
    assert server.lookups == 0


class TestFallback:
    """FallbackClient over a primary with the model "auto" and a backup."""

    @pytest.fixture
    def backup(self) -> Iterator[_Server]:
        """The server to fall back to."""
        server = _Server()
        server.listen()
        yield server
        server.close()

    @pytest.fixture
    def make(
        self, server: _Server, backup: _Server
    ) -> Callable[[dict[str, str]], FallbackClient]:
        """Build the client with the given fallbacks."""
        config = {
            "default": "primary",
            "backends": {"primary": _config(server), "backup": _config(backup)},
        }

        def make(fallbacks: dict[str, str]) -> FallbackClient:
            lg = MagicMock(spec=Logger)
            router = Factory(lg).from_config(config)
            assert isinstance(router, LLMRouter)
            return FallbackClient(lg, router, fallbacks)

        return make

    @pytest.mark.parametrize("path", _PATHS)
    def test_failed_lookup_falls_back(
        self, backup: _Server, make: Callable[..., FallbackClient], path: str
    ) -> None:
        """A primary that is down is left at its lookup."""
        assert _call(make({"auto@primary": "real@backup"}), path) == "ok"
        assert backup.names == ["real"]

    @pytest.mark.parametrize("path", _PATHS)
    def test_fallback_goes_by_the_name_looked_up(
        self,
        server: _Server,
        backup: _Server,
        make: Callable[..., FallbackClient],
        path: str,
    ) -> None:
        """The first request fails under the primary's own model name."""
        server.chat_status = 500
        server.listen()
        assert _call(make({"real@primary": "real@backup"}), path) == "ok"
        assert (server.names, backup.names) == (["real"], ["real"])

    @pytest.mark.parametrize("path", _PATHS)
    def test_strategy_switches_to_the_backups_default_model(
        self, server: _Server, backup: _Server, path: str
    ) -> None:
        """The backup is not asked for its first model instead."""
        lg = MagicMock(spec=Logger)
        backends = {"primary": _config(server), "backup": _config(backup, model="own")}
        plain = Factory(lg).from_config({"default": "primary", "backends": backends})
        assert isinstance(plain, LLMRouter)
        router = LLMRouter(
            lg, dict(plain.clients), "primary", plain.discovery, _SwitchToBackup()
        )
        backup.knows_any = True
        assert _call(router, path) == "ok"
        assert (backup.names, backup.lookups) == (["own"], 0)


class _SwitchToBackup(DefaultStrategy):
    """Goes to the backend "backup" when another one fails."""

    def on_error(
        self, router: LLMRouter, result: RoutingResult
    ) -> RoutingDecision | None:
        """Name the backup, unless it is what failed."""
        return None if result.backend == "backup" else RoutingDecision("backup")


def test_lookup_of_a_backend_with_only_the_sync_method() -> None:
    """Backend.list_models_async() runs it on a thread."""
    backend = MagicMock(spec=Backend)
    backend.list_models.return_value = ["real"]
    backend.list_models_async = partial(Backend.list_models_async, backend)
    discovery = ModelDiscovery(MagicMock(spec=Logger), {"b": backend}, {})
    assert asyncio.run(discovery.look_up_async("b")) == ["real"]


def test_unknown_model_is_not_looked_up(server: _Server) -> None:
    """A name given by the caller goes out as it is."""
    server.listen()
    with pytest.raises(BackendRequestError):
        _router(server).chat(USER, model="other")
    assert (server.names, server.lookups) == (["other"], 0)
