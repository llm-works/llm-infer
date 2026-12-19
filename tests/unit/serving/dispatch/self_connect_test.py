# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""serve refuses an engine address that is its own API."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from llm_infer.serving.dispatch import InferenceConfig
from llm_infer.serving.dispatch.main import _own_api_error, _refuse_own_api


def _config(engine: str = "vllm-server", api_port: int = 8000) -> InferenceConfig:
    config = InferenceConfig()
    config.backends.engine = engine
    config.api.host = "0.0.0.0"
    config.api.port = api_port
    config.engines.vllm_server.host = "http://localhost"
    config.engines.vllm_server.port = 8000
    config.engines.ollama.host = "http://localhost:8000"
    return config


def _server(own: bool) -> MagicMock:
    server = MagicMock()
    server.is_own_address.return_value = own
    server.port = 8000
    return server


@pytest.mark.parametrize(
    ("engine", "address"),
    [("vllm-server", ("localhost", 8000)), ("ollama", ("localhost", 8000))],
)
def test_the_server_is_asked_about_the_engine_address(
    engine: str, address: tuple[str, int]
) -> None:
    server = _server(own=True)
    with pytest.raises(ValueError, match="is this server's own API"):
        _refuse_own_api(_config(engine), server)
    server.is_own_address.assert_called_once_with(*address)


def test_another_address_is_accepted() -> None:
    server = _server(own=False)
    _refuse_own_api(_config(), server)
    server.is_own_address.assert_called_once()


@pytest.mark.parametrize("engine", ["native", "vllm", "peft"])
def test_in_process_engines_are_not_checked(engine: str) -> None:
    server = _server(own=True)
    _refuse_own_api(_config(engine), server)
    server.is_own_address.assert_not_called()


def test_error_names_the_settings_to_change() -> None:
    assert _own_api_error(_config(), ("localhost", 8000), api_port=8000) == (
        "the vllm-server engine's address localhost:8000 is this server's own API "
        "(api.host 0.0.0.0, port 8000); change engines.vllm_server or api.port"
    )


def test_error_names_the_ollama_section() -> None:
    message = _own_api_error(_config("ollama"), ("localhost", 8000), api_port=8000)
    assert "ollama engine's address localhost:8000" in message
    assert "change engines.ollama or api.port" in message


def test_error_says_when_the_os_picked_the_port() -> None:
    config = _config(api_port=0)
    message = _own_api_error(config, ("localhost", 8000), api_port=8000)
    assert "(api.host 0.0.0.0, port 8000, picked by the OS for api.port 0)" in message
