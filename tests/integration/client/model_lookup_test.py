# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Calls with the model "auto", sent to a server that knows one model by name."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable, Coroutine, Iterator
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, TypeVar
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
LIMIT_S = 2 * WAIT_S
"""The same for whole calls, which such waits may be part of."""

T = TypeVar("T")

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
        self.list_status = 200
        self.knows_any = False
        self.chat_status = 200
        self.lookups = 0
        self.names: list[str | None] = []  # the model of each chat request
        # Looks for shutdown() every 10 ms; by default close() would wait 0.5 s
        serve = partial(self.serve_forever, poll_interval=0.01)
        self._thread = threading.Thread(target=serve, daemon=True)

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
        listed = (
            b'{"data": [{"id": "real"}]}' if self.server.list_status == 200 else b"{}"
        )
        self._reply(self.server.list_status, listed)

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


async def _collect(client: Any, model: str | None) -> str:
    """The whole reply of an async stream."""
    tokens = client.chat_stream_async(USER, model=model)
    return "".join([token async for token in tokens])


def _start(call: Callable[[], T]) -> Future[T]:
    """Run *call* on a daemon thread: one that hangs doesn't hold up the test run."""
    future: Future[T] = Future()

    def run() -> None:
        try:
            future.set_result(call())
        except Exception as e:
            future.set_exception(e)

    threading.Thread(target=run, daemon=True).start()
    return future


def _run(main: Coroutine[Any, Any, T]) -> T:
    """asyncio.run() with a limit."""
    return asyncio.run(asyncio.wait_for(main, LIMIT_S))


def _call(client: Any, path: str, model: str | None = None) -> str:
    """Send one request through the named method and return the reply, in time."""
    return _start(partial(_send, client, path, model)).result(LIMIT_S)


def _send(client: Any, path: str, model: str | None = None) -> str:
    """Send one request through the named method and return the reply."""
    if path == "chat":
        return str(client.chat(USER, model=model).content)
    if path == "chat_stream":
        return "".join(client.chat_stream(USER, model=model))
    if path == "chat_async":
        return str(asyncio.run(client.chat_async(USER, model=model)).content)
    return asyncio.run(_collect(client, model))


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
def test_lookup_is_retried_after_a_server_error(server: _Server, path: str) -> None:
    """A server that is starting may answer 503 for a while."""
    server.list_status = 503
    server.listen()

    def on_retry(*_: Any) -> None:
        server.list_status = 200

    callbacks = LLMCallbacks(on_retry=on_retry)
    router = _router(server, callbacks, retry={"base": 0.001, "timeout": WAIT_S})
    assert _call(router, path) == "ok"
    assert (server.names, server.lookups) == (["real"], 2)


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
    calls = [_start(partial(_send, router, path)) for _ in range(CALLERS)]
    assert [call.result(LIMIT_S) for call in calls] == ["ok"] * CALLERS
    assert server.names == ["real"] * CALLERS
    assert server.lookups == 1


def test_first_calls_of_one_loop_share_a_lookup(server: _Server) -> None:
    """Coroutines that call at once wait for one lookup."""
    server.listen()
    router = _router(server, _all_started(server))

    async def calls() -> list[str]:
        replies = [router.chat_async(USER) for _ in range(CALLERS)]
        return [reply.content for reply in await asyncio.gather(*replies)]

    assert _run(calls()) == ["ok"] * CALLERS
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

    assert _run(main()) == "ok"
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

    assert _run(main()) == "ok"
    assert (server.names, server.lookups) == (["real"], lookups)


@pytest.mark.parametrize("path", _PATHS)
def test_server_without_a_model_list_is_sent_auto(server: _Server, path: str) -> None:
    """Such a server may take any name."""
    server.list_status, server.knows_any = 404, True
    server.listen()
    assert _call(_router(server), path) == "ok"
    assert server.names == ["auto"]


@pytest.mark.parametrize("asked", ["auto", "default"])
@pytest.mark.parametrize(("configured", "sent"), [(None, "auto"), ("own", "own")])
def test_request_always_names_a_model(
    server: _Server, asked: str, configured: str | None, sent: str
) -> None:
    """Without a list it is the configured one, or else "auto"."""
    server.list_status, server.knows_any = 404, True
    server.listen()
    _router(server, model=configured).chat(USER, model=asked)
    assert server.names == [sent]


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("status", [404, 501])
def test_server_that_needs_no_model_list_is_asked_once(
    server: _Server, status: int, path: str
) -> None:
    """It took a request without one, so later calls go out right away."""
    server.list_status, server.knows_any = status, True
    server.listen()
    router = _router(server)
    assert [_call(router, path) for _ in range(3)] == ["ok"] * 3
    assert (server.names, server.lookups) == (["auto"] * 3, 1)
    router.discovery.clear_auto_cache()
    assert _call(router, path) == "ok"
    assert server.lookups == 2


@pytest.mark.parametrize("on_a_loop", [False, True])
def test_stream_left_early_has_been_accepted(server: _Server, on_a_loop: bool) -> None:
    """Its first token shows that the server needs no model list."""
    server.list_status, server.knows_any = 404, True
    server.listen()
    router = _router(server)

    def first_token() -> str:
        return next(iter(router.chat_stream(USER)))

    async def first_token_async() -> str:
        return await anext(aiter(router.chat_stream_async(USER)))

    for _ in range(3):
        if on_a_loop:
            assert _run(first_token_async()) == "ok"
        else:
            assert _start(first_token).result(LIMIT_S) == "ok"
    assert (server.names, server.lookups) == (["auto"] * 3, 1)


@pytest.mark.parametrize("path", _PATHS)
def test_server_that_refuses_everything_is_asked_again(
    server: _Server, path: str
) -> None:
    """A proxy may answer 404 to all requests until its server is up."""
    server.list_status = 404
    server.listen()
    router = _router(server)
    with pytest.raises(BackendRequestError):
        _call(router, path)
    server.list_status = 200
    assert _call(router, path) == "ok"
    assert server.names == ["auto", "real"]


@pytest.mark.parametrize("path", _PATHS)
def test_retry_shows_that_a_server_needs_no_model_list(
    server: _Server, path: str
) -> None:
    """The configured model sent in place of "auto" doesn't hide it."""
    server.list_status, server.knows_any, server.chat_status = 404, True, 503
    server.listen()
    callbacks, _ = _sends(server)
    retry = {"base": 0.001, "timeout": WAIT_S}
    router = _router(server, callbacks, model="own", retry=retry)
    assert _call(router, path, "auto") == "ok"
    lookups = server.lookups
    assert _call(router, path, "auto") == "ok"
    assert (server.names, server.lookups) == (["own"] * 3, lookups)


@pytest.mark.parametrize("path", _PATHS)
def test_retry_finds_the_list_of_a_server_now_up(server: _Server, path: str) -> None:
    """The first attempt got no list and sent the configured model."""
    server.list_status, server.chat_status = 404, 503
    server.listen()

    def on_retry(*_: Any) -> None:
        server.list_status = server.chat_status = 200

    retry = {"base": 0.001, "timeout": WAIT_S}
    callbacks, seen = _sends(server)
    callbacks = replace(callbacks, on_retry=on_retry)
    router = _router(server, callbacks, model="own", retry=retry)
    assert _call(router, path, "auto") == "ok"
    assert server.names == ["own", "real"]
    assert seen[:2] == [("before", "auto"), ("after", "own")]
    assert seen[2:] == [("before", "own"), ("after", "real")]


def _sends(server: _Server) -> tuple[LLMCallbacks, list[tuple[str, str | None]]]:
    """Callbacks noting the model around each send; a retry finds the server well."""
    seen: list[tuple[str, str | None]] = []

    def on_retry(*_: Any) -> None:
        server.chat_status = 200

    callbacks = LLMCallbacks(
        on_retry=on_retry,
        on_before_send=lambda ctx: seen.append(("before", ctx.model)),
        on_after_send=lambda ctx, _: seen.append(("after", ctx.model)),
    )
    return callbacks, seen


@pytest.mark.parametrize("path", _PATHS)
def test_send_callbacks_get_the_name_looked_up(server: _Server, path: str) -> None:
    """All but the one before the first send, which includes the lookup."""
    server.chat_status = 503
    server.listen()
    callbacks, seen = _sends(server)
    router = _router(server, callbacks, retry={"base": 0.001, "timeout": WAIT_S})
    assert _call(router, path) == "ok"
    assert server.names == ["real", "real"]
    assert seen[:2] == [("before", "auto"), ("after", "real")]
    assert seen[2:] == [("before", "real"), ("after", "real")]


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("status", [200, 503])
def test_send_callbacks_without_retry(server: _Server, status: int, path: str) -> None:
    """The name looked up is there whether the request succeeds or fails."""
    server.chat_status = status
    server.listen()
    callbacks, seen = _sends(server)
    outcome = nullcontext() if status == 200 else pytest.raises(BackendRequestError)
    with outcome:
        _call(_router(server, callbacks), path)
    assert seen == [("before", "auto"), ("after", "real")]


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
    def test_fallback_goes_by_auto_without_a_list(
        self,
        server: _Server,
        backup: _Server,
        make: Callable[..., FallbackClient],
        path: str,
    ) -> None:
        """The request fails under the only name there is for its model."""
        server.list_status, server.chat_status = 404, 500
        server.listen()
        assert _call(make({"auto@primary": "real@backup"}), path) == "ok"
        assert (server.names, backup.names) == (["auto"], ["real"])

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
    assert _run(discovery.look_up_async("b")) == ["real"]


def test_interrupted_lookup_is_asked_again() -> None:
    """A lookup ended by Ctrl-C leaves nothing for later calls to wait on."""
    backend = MagicMock(spec=Backend)
    backend.list_models.side_effect = [KeyboardInterrupt, ["real"]]
    discovery = ModelDiscovery(MagicMock(spec=Logger), {"b": backend}, {})
    with pytest.raises(KeyboardInterrupt):
        discovery.look_up("b")
    assert _start(lambda: discovery.look_up("b")).result(LIMIT_S) == ["real"]


def test_unknown_model_is_not_looked_up(server: _Server) -> None:
    """A name given by the caller goes out as it is."""
    server.listen()
    with pytest.raises(BackendRequestError):
        _router(server).chat(USER, model="other")
    assert (server.names, server.lookups) == (["other"], 0)
