# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Unit tests for cli/tools/query.py QueryTool reasoning handling."""

from __future__ import annotations

import argparse
import json
from typing import Any
from unittest.mock import MagicMock

import pytest

from llm_infer.cli.tools.query import QueryTool
from llm_infer.response.utf8 import Utf8StreamBuffer


def _make_tool(think: bool = False, no_think: bool = False) -> QueryTool:
    tool = QueryTool.__new__(QueryTool)
    tool._parsed_args = argparse.Namespace(
        system=None,
        max_tokens=64,
        temperature=0.7,
        top_p=1.0,
        repetition_penalty=1.0,
        think=think,
        no_think=no_think,
    )
    tool._logger = MagicMock()
    return tool


@pytest.mark.parametrize(
    ("flags", "expected"),
    [({"think": True}, "medium"), ({"no_think": True}, "none"), ({}, None)],
)
def test_think_flags_send_reasoning_effort(
    flags: dict[str, bool], expected: str | None
) -> None:
    payload = _make_tool(**flags)._build_streaming_payload("hi")
    assert payload.get("reasoning_effort") == expected
    assert "think" not in payload


def _chunk(**delta: Any) -> bytes:
    return json.dumps({"choices": [{"delta": delta}]}).encode()


def test_streamed_reasoning_is_shown_as_a_think_block(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The terminal styles reasoning by its tags, so they are put back for display."""
    tool = _make_tool()
    buffer = Utf8StreamBuffer()
    tool._in_reasoning = False
    for chunk in (
        _chunk(reasoning="2+2, "),
        _chunk(reasoning="easy"),
        _chunk(content="4"),
    ):
        tool._process_sse_chunk(chunk, buffer, None)
    tool._flush_stream(buffer, None)
    assert capsys.readouterr().out == "<think>2+2, easy</think>4"


def test_reasoning_left_open_at_the_end_is_closed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    tool = _make_tool()
    buffer = Utf8StreamBuffer()
    tool._in_reasoning = False
    tool._process_sse_chunk(_chunk(reasoning="cut off"), buffer, None)
    tool._flush_stream(buffer, None)
    assert capsys.readouterr().out == "<think>cut off</think>"
