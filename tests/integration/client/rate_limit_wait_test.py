# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Async calls waiting for their rate limit, cancelled before their slot comes."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Coroutine
from typing import Any
from unittest.mock import MagicMock

import pytest
from appinfra.log import Logger
from appinfra.rate_limit import RateLimiter

from llm_infer.client import ChatRequest
from llm_infer.client.backends import (
    BackendContext,
    NativeVertexBackend,
    OpenAICompatibleBackend,
    embedding,
)
from llm_infer.client.backends.auth import StaticAPIKeyAuth
from llm_infer.client.backends.providers.anthropic import AnthropicBackend

INTERVAL_S = 10.0
"""Time between two slots; the calls are cancelled long before theirs comes."""

WAIT_S = 5.0
"""Failure deadline for a call to start waiting; passing runs never reach it."""

_URL = "http://localhost:1/v1"  # never contacted: no call gets its slot
_REQUEST = ChatRequest(messages=[{"role": "user", "content": "hi"}])
_PATHS = ["openai", "openai_stream", "anthropic", "embedding", "vertex"]


async def _read(backend: OpenAICompatibleBackend) -> None:
    """Read a whole streamed reply."""
    async for _ in backend.chat_stream_async(_REQUEST):
        pass


def _call(path: str, ctx: BackendContext) -> Coroutine[Any, Any, Any]:
    """An async call through the named backend, not started yet."""
    lg = MagicMock(spec=Logger)
    if path == "anthropic":
        pytest.importorskip("anthropic")
        return AnthropicBackend(lg, "test", ctx, "m", api_key="k").chat_async(_REQUEST)
    if path == "embedding":
        return embedding.OpenAIBackend(lg, _URL, "m", ctx=ctx).embed_async("hi")
    if path == "vertex":
        auth = StaticAPIKeyAuth("k")
        vertex = NativeVertexBackend(lg, ctx, auth, project="p", region="global")
        return vertex.cache_create(model="m", system="s", user_text="u", ttl_seconds=60)
    openai = OpenAICompatibleBackend(lg, "test", ctx, "m", base_url=_URL)
    return _read(openai) if path == "openai_stream" else openai.chat_async(_REQUEST)


def _busy_limiter(waiting: asyncio.Event) -> RateLimiter:
    """A limiter whose slot is taken; it sets *waiting* once a call waits for the next."""
    loop = asyncio.get_running_loop()
    lg = MagicMock(spec=Logger)
    lg.trace.side_effect = lambda *_, **__: loop.call_soon_threadsafe(waiting.set)
    limiter = RateLimiter(lg, per_minute=60 / INTERVAL_S, initial=True)
    assert limiter.try_next()
    return limiter


async def _cancel(task: asyncio.Task[Any]) -> None:
    """Cancel the call and wait until it has ended."""
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _PATHS)
async def test_cancelled_call_gives_its_slot_back(path: str) -> None:
    """The next caller gets the slot the cancelled call was waiting for."""
    waiting = asyncio.Event()
    limiter = _busy_limiter(waiting)
    free_slot = limiter.last_t
    task = asyncio.create_task(_call(path, BackendContext(rate_limiter=limiter)))
    await asyncio.wait_for(waiting.wait(), WAIT_S)
    assert limiter.last_t > free_slot  # the call holds it

    await _cancel(task)
    assert limiter.last_t == free_slot


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _PATHS)
async def test_waiting_call_holds_no_thread(path: str) -> None:
    """A call waits on its event loop, not on a thread of the loop's pool."""
    waiting = asyncio.Event()
    limiter = _busy_limiter(waiting)
    before = set(threading.enumerate())
    task = asyncio.create_task(_call(path, BackendContext(rate_limiter=limiter)))
    await asyncio.wait_for(waiting.wait(), WAIT_S)
    started = set(threading.enumerate()) - before

    await _cancel(task)
    assert not started
