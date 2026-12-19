# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""serve refuses to start when its vLLM port is its own API port.

Without the check, the vllm-server engine finds serve's own /v1/models on that
port, takes it for a running vLLM, never starts one, and serve reports ready.

Real processes and sockets; no GPU or vLLM.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from . import _serve_harness as harness
from ._serve_harness import (
    kill_leftovers,
    launch_serve,
    prepare_model_dir,
    running_serve,
)


def test_serve_exits_when_the_vllm_port_is_its_api_port(tmp_path: Path) -> None:
    model_dir, binary = prepare_model_dir(tmp_path)
    # The API binds port 0 and the engine is pointed at it: no port is picked
    # up front, so no other process can take it in between
    options = {"engine_on_api": True}
    proc = launch_serve(model_dir, binary, 0, options, stderr=subprocess.PIPE)
    try:
        # Reads stderr as it comes, so a full pipe cannot stall serve
        _, stderr = proc.communicate(timeout=60)
        assert proc.returncode != 0
        assert not (model_dir / "vllm.pid").exists()
        # It exited because of the refusal, not some other startup error
        assert b"is this server's own API" in stderr
        assert b"change engines.vllm_server or api.port" in stderr
    finally:
        kill_leftovers(proc, model_dir)


def test_running_serve_starts_again_when_its_api_gets_the_vllm_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The OS can give serve's API the port picked for vLLM; the harness retries."""
    vllm_ports: list[int] = []

    def clash_once(
        model_dir: Path, binary: Path, vllm_port: int, options: dict[str, Any]
    ) -> subprocess.Popen[bytes]:
        vllm_ports.append(vllm_port)
        if len(vllm_ports) == 1:
            options = {**options, "api_port": vllm_port}
        return launch_serve(model_dir, binary, vllm_port, options)

    monkeypatch.setattr(harness, "launch_serve", clash_once)
    with running_serve(tmp_path) as serve:
        # A third try is the harness's own retry: the OS repeated the clash
        assert len(vllm_ports) in (2, 3)
        assert serve.api_port != vllm_ports[-1]
        assert serve.vllm_pid() is not None
