# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Engine loop: requests from the HTTP subprocess's inbox, replies back to it."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from queue import Empty
from typing import Any, TypeVar

from appinfra.app.fastapi import Inbox
from appinfra.log import Logger

from .handler import RequestHandler
from .processors import RequestProcessor, create_request_processor_chain
from .types import ReplySink, ResponseError

T = TypeVar("T")


class InboxSink:
    """The handler's replies, on the inbox under their request's id.

    A reply carrying ``error`` fails its request with ResponseError; the inbox
    drops a reply after its request's final one. A stream reply its client has
    no room for is kept, and sent only by the inbox's recv() or flush().
    """

    def __init__(self, inbox: Inbox) -> None:
        self._inbox = inbox

    def put(self, item: Any) -> None:
        """Reply *item* to its request; a stream chunk ends it only when final."""
        if getattr(item, "error", None):
            self._inbox.fail(item.id, ResponseError(item))
        else:
            self._inbox.reply(item.id, item, final=getattr(item, "is_final", True))


def _process_incoming_request(
    handler: RequestHandler,
    request: Any,
    replies: ReplySink,
    processor_chain: RequestProcessor,
) -> None:
    """Process a single incoming request using the processor chain."""
    processor_chain.process(request, handler, replies)


class LoopTasks:
    """Run callables on the engine loop thread.

    The handler is single-threaded: the loop thread owns it. Code on other
    threads (the admin listener) hands its handler calls over through this.
    """

    def __init__(self) -> None:
        self._tasks: queue.SimpleQueue[tuple[Callable[[], Any], Future[Any]]] = (
            queue.SimpleQueue()
        )

    def call(self, fn: Callable[[], T], timeout: float) -> T:
        """Run fn on the loop thread; return its result, or raise its error.

        Raises TimeoutError if the loop doesn't run it within timeout.
        """
        future: Future[T] = Future()
        self._tasks.put((fn, future))
        return future.result(timeout)

    def run_pending(self) -> None:
        """Run the queued callables (loop thread only)."""
        while True:
            try:
                fn, future = self._tasks.get_nowait()
            except Empty:
                return
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(fn())
            except BaseException as e:
                future.set_exception(e)


def run_engine_loop(
    lg: Logger,
    handler: RequestHandler,
    inbox: Inbox,
    shutdown: threading.Event,
    loop_tasks: LoopTasks,
    poll_timeout: float = 0.01,
) -> None:
    """Main loop: take requests from *inbox*, process via handler, reply."""
    replies = InboxSink(inbox)
    handler.set_response_queue(replies)
    handler.set_logger(lg)

    processor_chain = create_request_processor_chain()

    while not shutdown.is_set():
        try:
            # Also sends the replies kept for clients that had no room
            _, request = inbox.recv(timeout=poll_timeout)
        except TimeoutError:
            pass
        else:
            _process_incoming_request(handler, request, replies, processor_chain)
        loop_tasks.run_pending()
        for response in handler.step():
            replies.put(response)


def run_engine_loop_async(
    lg: Logger,
    handler: RequestHandler,
    inbox: Inbox,
    shutdown: threading.Event,
    loop_tasks: LoopTasks,
) -> threading.Thread:
    """Start the engine loop in a background thread.

    Args:
        lg: Logger instance.
        handler: The request execution strategy.
        inbox: The HTTP subprocess's requests, replied to by request id.
        shutdown: Event to signal shutdown.
        loop_tasks: Calls other threads run on the loop thread.

    Returns:
        The background thread running the loop.
    """
    thread = threading.Thread(
        target=run_engine_loop,
        args=(lg, handler, inbox, shutdown, loop_tasks),
        daemon=True,
    )
    thread.start()
    return thread
