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


def _make_tool(effort: str | None = None) -> QueryTool:
    tool = QueryTool.__new__(QueryTool)
    tool._parsed_args = argparse.Namespace(
        system=None,
        max_tokens=64,
        temperature=0.7,
        top_p=1.0,
        repetition_penalty=1.0,
        effort=effort,
    )
    tool._logger = MagicMock()
    return tool


def _parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    QueryTool._add_prompt_args(MagicMock(), parser)
    return parser.parse_args(list(argv))


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--think"], "medium"),
        (["--no-think"], "none"),
        (["--effort", "high"], "high"),
        (["--effort", "minimal"], "minimal"),
        ([], None),
    ],
)
def test_reasoning_flags_set_the_effort(argv: list[str], expected: str | None) -> None:
    assert _parse(*argv).effort == expected


def test_effort_rejects_an_unknown_level() -> None:
    with pytest.raises(SystemExit):
        _parse("--effort", "ultra")


def test_effort_flags_are_mutually_exclusive() -> None:
    with pytest.raises(SystemExit):
        _parse("--think", "--effort", "low")


@pytest.mark.parametrize("effort", ["high", "none", None])
def test_effort_sent_as_reasoning_effort(effort: str | None) -> None:
    payload = _make_tool(effort)._build_streaming_payload("hi")
    assert payload.get("reasoning_effort") == effort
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
