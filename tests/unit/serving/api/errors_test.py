# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Unit tests for serving/api/errors.py status and channel-error mapping."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from appinfra.log import Logger
from appinfra.runtime import ChanClosedError, StoppedError
from fastapi import HTTPException
from fastapi.responses import JSONResponse

from llm_infer.serving.api.errors import raise_for_error_status, submit_or_timeout
from llm_infer.serving.dispatch.types import RequestStatus, Response, ResponseError


class _IPC:
    """IPC stub whose submit() raises the given exception, or returns the given reply."""

    def __init__(self, answer: Exception | Response) -> None:
        self._answer = answer

    async def submit(self, request: Any, timeout: float | None = None) -> Any:
        if isinstance(self._answer, Exception):
            raise self._answer
        return self._answer


async def _submit(answer: Exception | Response) -> JSONResponse:
    result = await submit_or_timeout(
        MagicMock(spec=Logger),
        _IPC(answer),
        Response(id="r1", status=RequestStatus.PENDING),
    )
    assert isinstance(result, JSONResponse)
    return result


def _error(resp: JSONResponse) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(bytes(resp.body))
    return body["error"]


@pytest.mark.asyncio
async def test_timeout_maps_to_504() -> None:
    resp = await _submit(TimeoutError("Request r1 timed out after 300s"))

    assert resp.status_code == 504
    assert _error(resp)["code"] == "timeout"


@pytest.mark.asyncio
async def test_closed_channel_maps_to_503() -> None:
    resp = await _submit(ChanClosedError("closed"))

    assert resp.status_code == 503
    assert _error(resp) == {
        "message": "Server shutting down",
        "type": "server_error",
        "code": "unavailable",
    }


@pytest.mark.asyncio
async def test_a_wait_stopped_by_server_shutdown_maps_to_503() -> None:
    """server.stop() ends a route's IPC wait with StoppedError."""
    resp = await _submit(StoppedError("stopped"))

    assert resp.status_code == 503
    assert _error(resp)["message"] == "Server shutting down"


@pytest.mark.asyncio
async def test_backend_client_error_keeps_status_and_message() -> None:
    """A response carrying the backend's 4xx answers with it, not 500."""
    response = Response(
        id="r1",
        status=RequestStatus.FAILED,
        error="max_tokens=40000 cannot be greater than max_model_len=32768.",
        http_status=400,
    )
    resp = await _submit(ResponseError(response))  # as the engine loop fails it

    assert resp.status_code == 400
    assert _error(resp) == {
        "message": "max_tokens=40000 cannot be greater than max_model_len=32768.",
        "type": "invalid_request_error",
        "code": "400",
    }


@pytest.mark.asyncio
async def test_error_response_without_status_maps_to_500() -> None:
    response = Response(id="r1", status=RequestStatus.FAILED, error="boom")
    resp = await _submit(ResponseError(response))

    assert resp.status_code == 500
    assert _error(resp)["message"] == "Request failed: boom"


def test_unavailable_status_maps_to_503() -> None:
    with pytest.raises(HTTPException) as exc_info:
        raise_for_error_status(Response(id="r1", status=RequestStatus.UNAVAILABLE))

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "Server shutting down"
