# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Start llm-infer serve against the stand-in `vllm serve` from _serve_procs.py."""

from __future__ import annotations

import json
import os
import signal
import socket
import stat
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

PROCS = Path(__file__).with_name("_serve_procs.py")
REPO_ROOT = Path(__file__).resolve().parents[4]
MODEL_NAME = "fake-model"


def free_port() -> int:
    """A port free now, for a process that must be told its port up front.

    Racy: the port is released before that process binds it, and anything can
    take it in between. Servers that can bind port 0 and report it do that.
    """
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def port_listening(port: int) -> bool:
    """Whether anything still listens on port.

    Connects instead of binding: a bind also fails while the port is in
    TIME_WAIT from a connection the server closed first, which depends on
    timing; a connect is refused exactly when no listener is left.
    """
    with socket.socket() as s:
        try:
            s.connect(("127.0.0.1", port))
        except ConnectionRefusedError:
            return False
        return True


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_for(predicate: Any, timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.1)


def wait_running(
    proc: subprocess.Popen[bytes], predicate: Any, timeout: float, what: str
) -> None:
    """wait_for, failing at once if proc exits first."""

    def check() -> bool:
        if proc.poll() is not None:
            raise AssertionError(f"exited with {proc.returncode} waiting for {what}")
        return bool(predicate())

    wait_for(check, timeout, what)


def _read_port(proc: subprocess.Popen[bytes], path: Path, what: str) -> int:
    wait_running(proc, path.exists, 60.0, what)
    return int(path.read_text())


def _ok(response: httpx.Response) -> bool:
    return response.status_code == 200


def _ready(response: httpx.Response) -> bool:
    return _ok(response) and response.json().get("status") == "ok"


def _reachable(url: str, check: Any = _ok) -> bool:
    try:
        return bool(check(httpx.get(url, timeout=1.0)))
    except httpx.HTTPError:
        return False


def _vllm_pid(model_dir: Path) -> int | None:
    pid_file = model_dir / "vllm.pid"
    return int(pid_file.read_text()) if pid_file.exists() else None


@dataclass
class Serve:
    proc: subprocess.Popen[bytes]
    api_port: int  # The port serve's API bound (it starts on port 0)
    model_dir: Path
    auto_start: bool  # False: serve connects to a vLLM the test started

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.api_port}"

    def marker(self, name: str) -> Path:
        """Marker file written by serve or the stand-in vLLM (see _serve_procs.py)."""
        return self.model_dir / name

    def vllm_pid(self) -> int | None:
        return _vllm_pid(self.model_dir)


def _fake_vllm_binary(tmp_path: Path) -> Path:
    binary = tmp_path / "vllm"
    binary.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{PROCS}" vllm "$@"\n')
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    return binary


def _start_external_vllm(binary: Path, model_dir: Path) -> int:
    """Start the stand-in on port 0; returns the port it bound."""
    proc = subprocess.Popen(
        [str(binary), "serve", str(model_dir), "--port", "0"]
        + ["--served-model-name", model_dir.name],
        start_new_session=True,
    )
    return _read_port(proc, model_dir / "vllm.port", "external vllm to listen")


def prepare_model_dir(tmp_path: Path) -> tuple[Path, Path]:
    """Create the model directory and the stand-in vllm binary."""
    model_dir = tmp_path / MODEL_NAME
    model_dir.mkdir()
    return model_dir, _fake_vllm_binary(tmp_path)


def launch_serve(
    model_dir: Path,
    binary: Path,
    vllm_port: int,
    options: dict[str, Any],
    stderr: int | None = None,
) -> subprocess.Popen[bytes]:
    """Start serve; see _serve_procs.py for options. The caller stops it."""
    # Run as a script, so the repo root must be on the path to import llm_infer
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    return subprocess.Popen(
        [sys.executable, str(PROCS), "serve", str(model_dir), str(vllm_port)]
        + [str(binary), json.dumps(options)],
        env=env,
        stderr=stderr,
        start_new_session=True,
    )


def _api_port(proc: subprocess.Popen[bytes], model_dir: Path) -> int:
    """The port serve's API bound, even if serve has exited since."""
    path = model_dir / "api.port"
    wait_for(
        lambda: path.exists() or proc.poll() is not None,
        60.0,
        "serve to bind its API port",
    )
    if not path.exists():
        raise AssertionError(f"exited with {proc.returncode} before binding its API")
    return int(path.read_text())


def _start_serve(
    model_dir: Path, binary: Path, options: dict[str, Any]
) -> tuple[subprocess.Popen[bytes], int]:
    """Start serve; return it and its API port.

    With auto_start, the vLLM port is picked up front and released (serve passes
    it to the vLLM it starts), so the OS can give serve's API that same port.
    serve then refuses to start, and it is started again with a new vLLM port.
    """
    for _ in range(3):
        if options["auto_start"]:
            vllm_port = free_port()
        else:
            vllm_port = _start_external_vllm(binary, model_dir)
        proc = launch_serve(model_dir, binary, vllm_port, options)
        try:
            api_port = _api_port(proc, model_dir)
        except BaseException:
            kill_leftovers(proc, model_dir)
            raise
        if api_port != vllm_port:
            return proc, api_port
        kill_leftovers(proc, model_dir)
        (model_dir / "api.port").unlink()
    raise AssertionError("serve's API got the vLLM port on every try")


@contextmanager
def running_serve(tmp_path: Path, **options: Any) -> Iterator[Serve]:
    """Run serve until the block ends; see _serve_procs.py for options."""
    auto_start = options.setdefault("auto_start", True)
    model_dir, binary = prepare_model_dir(tmp_path)
    proc, api_port = _start_serve(model_dir, binary, options)
    try:
        serve = Serve(proc, api_port, model_dir, auto_start)
        health = f"{serve.base_url}/health"
        wait_running(
            proc, lambda: _reachable(health, _ready), 60.0, "serve to become ready"
        )
        yield serve
    finally:
        kill_leftovers(proc, model_dir)


def kill_leftovers(proc: subprocess.Popen[bytes], model_dir: Path) -> None:
    """Never leave processes behind, whatever the test outcome."""
    for pgid_source in (proc.pid, _vllm_pid(model_dir)):
        if pgid_source is None:
            continue
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid_source, signal.SIGKILL)
    proc.wait(timeout=5)


def chat_body(content: str, stream: bool) -> dict[str, Any]:
    return {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": content}],
        "stream": stream,
    }
