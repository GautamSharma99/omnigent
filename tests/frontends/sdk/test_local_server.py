"""Lifecycle coverage for :class:`omnigent_client.LocalServer`."""

from __future__ import annotations

import io
import signal
import subprocess
import threading
from pathlib import Path
from typing import BinaryIO, cast

import pytest
from omnigent_client import _server as server_module
from omnigent_client._server import LocalServer


class _FakeProcess:
    """Small ``Popen`` stand-in that records shutdown behavior."""

    def __init__(self, *, returncode: int | None = None, timeout_once: bool = False) -> None:
        self.returncode = returncode
        self.timeout_once = timeout_once
        self.signals: list[int] = []
        self.wait_timeouts: list[float | None] = []
        self.killed = False

    def poll(self) -> int | None:
        """Return the configured process state."""
        return self.returncode

    def send_signal(self, sig: int) -> None:
        """Record the graceful shutdown signal."""
        self.signals.append(sig)

    def wait(self, timeout: float | None = None) -> int:
        """Record waits and optionally time out the first one."""
        self.wait_timeouts.append(timeout)
        if self.timeout_once:
            self.timeout_once = False
            assert timeout is not None
            raise subprocess.TimeoutExpired(cmd="omnigent server", timeout=timeout)
        self.returncode = 0 if self.returncode is None else self.returncode
        return self.returncode

    def kill(self) -> None:
        """Record forced termination."""
        self.killed = True
        self.returncode = -9


def _install_fake_popen(
    monkeypatch: pytest.MonkeyPatch,
    process: _FakeProcess,
    *,
    output: bytes = b"",
) -> list[dict[str, object]]:
    """Install a ``Popen`` fake and return its captured keyword arguments."""
    calls: list[dict[str, object]] = []

    def _popen(*_args: object, **kwargs: object) -> _FakeProcess:
        calls.append(kwargs)
        stream = cast(BinaryIO, kwargs["stdout"])
        stream.write(output)
        stream.flush()
        return process

    monkeypatch.setattr(server_module.subprocess, "Popen", _popen)
    return calls


@pytest.mark.asyncio
async def test_async_context_runs_process_lifecycle_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The async context manager dispatches blocking start and stop to workers."""
    event_loop_thread = threading.get_ident()
    start_threads: list[int] = []
    stop_threads: list[int] = []
    monkeypatch.setattr(
        LocalServer, "_start", lambda self: start_threads.append(threading.get_ident())
    )
    monkeypatch.setattr(
        LocalServer, "_stop", lambda self: stop_threads.append(threading.get_ident())
    )

    async with LocalServer(agent_path="agent", port=8765):
        pass

    assert start_threads and start_threads[0] != event_loop_thread
    assert stop_threads and stop_threads[0] != event_loop_thread


def test_normal_stop_reaps_process_and_removes_tempdir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normal shutdown reaps the child and removes all temporary state."""
    process = _FakeProcess()
    calls = _install_fake_popen(monkeypatch, process)
    monkeypatch.setattr(LocalServer, "_wait_for_ready", lambda self: None)
    server = LocalServer(agent_path="agent", port=8765)

    server._start()
    assert server._tmpdir is not None
    tmpdir = Path(server._tmpdir.name)
    assert tmpdir.exists()

    server._stop()

    assert calls[0]["stdout"] is not subprocess.PIPE
    assert process.signals == [signal.SIGINT]
    assert process.wait_timeouts == [10]
    assert not tmpdir.exists()
    assert server._proc is None
    assert server._output is None
    assert server._tmpdir is None


def test_startup_failure_reports_output_and_cleans_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An early child exit reports its output and leaves no process or files."""
    process = _FakeProcess(returncode=7)
    output = b"x" * 4000 + b"fatal startup marker\n"
    _install_fake_popen(monkeypatch, process, output=output)
    server = LocalServer(agent_path="agent", port=8765)

    with pytest.raises(RuntimeError, match="fatal startup marker"):
        server._start()

    assert process.wait_timeouts == [None]
    assert server._proc is None
    assert server._output is None
    assert server._tmpdir is None


def test_startup_timeout_stops_process_and_cleans_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A readiness timeout stops the live child and removes temporary state."""
    process = _FakeProcess()
    _install_fake_popen(monkeypatch, process)

    def _raise_timeout(_server: LocalServer) -> None:
        raise RuntimeError("Server did not start")

    monkeypatch.setattr(LocalServer, "_wait_for_ready", _raise_timeout)
    server = LocalServer(agent_path="agent", port=8765)

    with pytest.raises(RuntimeError, match="Server did not start"):
        server._start()

    assert process.signals == [signal.SIGINT]
    assert process.wait_timeouts == [10]
    assert server._proc is None
    assert server._output is None
    assert server._tmpdir is None


def test_forced_stop_kills_then_waits_to_reap() -> None:
    """A child that ignores SIGINT is killed and reaped before cleanup returns."""
    process = _FakeProcess(timeout_once=True)
    server = LocalServer(agent_path="agent", port=8765)
    server._proc = cast(subprocess.Popen[bytes], process)
    server._output = io.BytesIO()

    server._stop()

    assert process.signals == [signal.SIGINT]
    assert process.killed is True
    assert process.wait_timeouts == [10, None]
    assert server._proc is None
    assert server._output is None
