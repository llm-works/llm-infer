# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Unit tests for serving/dispatch/loop.py."""

from __future__ import annotations

import pickle
import threading
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import pytest
from appinfra.log import Logger

from llm_infer.serving.dispatch.loop import (
    InboxSink,
    LoopTasks,
    _process_incoming_request,
    run_engine_loop,
    run_engine_loop_async,
)
from llm_infer.serving.dispatch.types import (
    Request,
    RequestStatus,
    Response,
    ResponseError,
    StreamChunk,
)


class _Inbox:
    """Stand-in for appinfra's Inbox: queued requests, recorded replies."""

    def __init__(self, *requests: Any) -> None:
        self._requests = list(requests)
        self.replies: list[tuple[str, Any, bool]] = []
        self.failures: list[tuple[str, Exception]] = []

    def recv(self, timeout: float | None = None) -> tuple[str, Any]:
        if not self._requests:
            threading.Event().wait(timeout)  # the loop's poll, as the Inbox waits
            raise TimeoutError
        request = self._requests.pop(0)
        return request.id, request

    def reply(self, key: str, value: Any, *, final: bool = True) -> bool:
        self.replies.append((key, value, final))
        return True

    def fail(self, key: str, error: Exception) -> bool:
        self.failures.append((key, error))
        return True


def _make_handler() -> Any:
    """Create a mock handler with submit/step/setters."""
    handler = MagicMock()
    handler.step.return_value = []
    handler.submit.return_value = True
    return handler


def _steps(shutdown: threading.Event, *steps: Callable[[], list[Any]]) -> Any:
    """A step side effect running *steps* in turn, then setting shutdown."""
    remaining = list(steps)

    def step() -> list[Any]:
        if not remaining:
            shutdown.set()
            return []
        return remaining.pop(0)()

    return step


def _run(handler: Any, inbox: _Inbox, shutdown: threading.Event) -> None:
    run_engine_loop(
        MagicMock(spec=Logger),
        handler,
        inbox,  # type: ignore[arg-type]
        shutdown,
        LoopTasks(),
        poll_timeout=0.001,
    )


def _request(request_id: str = "r1") -> Request:
    return Request(id=request_id, prompt="hi", max_tokens=100)


# ---------------------------------------------------------------------------
# _process_incoming_request
# ---------------------------------------------------------------------------


def test_process_incoming_request_calls_chain() -> None:
    handler = MagicMock()
    request = MagicMock()
    replies = MagicMock()
    chain = MagicMock()

    _process_incoming_request(handler, request, replies, chain)
    chain.process.assert_called_once_with(request, handler, replies)


# ---------------------------------------------------------------------------
# InboxSink: the handler's replies onto the inbox
# ---------------------------------------------------------------------------


class TestInboxSink:
    def test_a_response_is_its_request_final_reply(self) -> None:
        inbox = _Inbox()
        done = Response(id="r1", status=RequestStatus.COMPLETED, result="ok")

        InboxSink(inbox).put(done)  # type: ignore[arg-type]

        assert inbox.replies == [("r1", done, True)]

    def test_a_chunk_ends_its_stream_only_when_final(self) -> None:
        inbox = _Inbox()
        token = StreamChunk(id="r1", token="a")
        last = StreamChunk(id="r1", token="", is_final=True)

        sink = InboxSink(inbox)  # type: ignore[arg-type]
        sink.put(token)
        sink.put(last)

        assert inbox.replies == [("r1", token, False), ("r1", last, True)]

    def test_a_reply_with_an_error_fails_its_request(self) -> None:
        inbox = _Inbox()
        failed = StreamChunk(id="r1", token="", is_final=True, error="boom")

        InboxSink(inbox).put(failed)  # type: ignore[arg-type]

        assert inbox.replies == []
        [(key, error)] = inbox.failures
        assert key == "r1"
        assert isinstance(error, ResponseError)
        assert error.response is failed


def test_response_error_survives_pickling() -> None:
    """inbox.fail() pickles the error to raise it in the HTTP subprocess."""
    failed = Response(
        id="r1", status=RequestStatus.FAILED, error="too long", http_status=400
    )

    error = pickle.loads(pickle.dumps(ResponseError(failed)))

    assert isinstance(error, ResponseError)
    assert error.response == failed
    assert str(error) == "Request failed: too long"


# ---------------------------------------------------------------------------
# run_engine_loop
# ---------------------------------------------------------------------------


class TestRunEngineLoop:
    def test_shutdown_immediately(self) -> None:
        """Loop exits immediately if shutdown is already set."""
        lg = MagicMock(spec=Logger)
        handler = _make_handler()
        shutdown = threading.Event()
        shutdown.set()

        run_engine_loop(lg, handler, _Inbox(), shutdown, LoopTasks())  # type: ignore[arg-type]

        assert isinstance(handler.set_response_queue.call_args.args[0], InboxSink)
        handler.set_logger.assert_called_once_with(lg)

    def test_a_request_is_processed(self) -> None:
        handler = _make_handler()
        shutdown = threading.Event()
        handler.step.side_effect = _steps(shutdown)

        _run(handler, _Inbox(_request()), shutdown)

        handler.submit.assert_called()  # InferenceProcessor took it

    def test_step_responses_reach_the_inbox(self) -> None:
        handler = _make_handler()
        inbox = _Inbox(_request())
        shutdown = threading.Event()
        done = Response(id="r1", status=RequestStatus.COMPLETED, result="ok")
        handler.step.side_effect = _steps(shutdown, lambda: [done])

        _run(handler, inbox, shutdown)

        assert inbox.replies == [("r1", done, True)]

    def test_no_request_does_not_block(self) -> None:
        handler = _make_handler()
        shutdown = threading.Event()
        handler.step.side_effect = _steps(shutdown, list, list)

        _run(handler, _Inbox(), shutdown)

        assert handler.step.call_count == 3


# ---------------------------------------------------------------------------
# run_engine_loop_async (background thread)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_run_engine_loop_async_starts_thread() -> None:
    lg = MagicMock(spec=Logger)
    shutdown = threading.Event()

    thread = run_engine_loop_async(lg, _make_handler(), _Inbox(), shutdown, LoopTasks())  # type: ignore[arg-type]
    assert isinstance(thread, threading.Thread)
    assert thread.is_alive()
    assert thread.daemon is True

    shutdown.set()
    thread.join(timeout=2)
    assert not thread.is_alive()


# ---------------------------------------------------------------------------
# LoopTasks: other threads' calls run on the loop thread
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_loop_runs_tasks_on_its_thread() -> None:
    lg = MagicMock(spec=Logger)
    shutdown = threading.Event()
    tasks = LoopTasks()
    thread = run_engine_loop_async(lg, _make_handler(), _Inbox(), shutdown, tasks)  # type: ignore[arg-type]
    try:
        ran_on = tasks.call(threading.current_thread, timeout=2)
        assert ran_on is thread
    finally:
        shutdown.set()
        thread.join(timeout=2)


@pytest.mark.integration
def test_loop_task_error_reaches_caller() -> None:
    tasks = LoopTasks()
    result: dict[str, Any] = {}

    def caller() -> None:
        try:
            tasks.call(lambda: 1 / 0, timeout=2)
        except ZeroDivisionError as e:
            result["error"] = e

    t = threading.Thread(target=caller)
    t.start()
    while t.is_alive() and "error" not in result:
        tasks.run_pending()
    t.join(timeout=2)

    assert isinstance(result.get("error"), ZeroDivisionError)


def test_loop_task_times_out_when_loop_not_running() -> None:
    with pytest.raises(TimeoutError):
        LoopTasks().call(lambda: None, timeout=0.05)
