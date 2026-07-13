"""LocalServer — start and manage a local omnigent server."""

from __future__ import annotations

import asyncio
import contextlib
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, BinaryIO

import httpx

if TYPE_CHECKING:
    from ._client import OmnigentClient


async def _run_blocking_lifecycle_step(step: Callable[[], None]) -> None:
    """Run one blocking lifecycle step without blocking the event loop."""
    task = asyncio.create_task(asyncio.to_thread(step))
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        # The worker thread cannot be cancelled. Wait for it before the caller
        # tears down resources the step may still be using.
        with contextlib.suppress(Exception):
            await task
        raise


def _find_free_port() -> int:
    """Find a free TCP port."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LocalServer:
    """Context manager that starts a local omnigent server.

    Usage::

        async with LocalServer(agent_path="./my-agent/") as server:
            client = server.client
            async for event in client.responses.stream(...):
                ...

    :param agent_path: Path to the agent directory or tarball.
        The server pre-registers this agent at startup.
    :param host: Bind address.
    :param port: Port number (0 = auto-assign).
    """

    def __init__(
        self,
        agent_path: str,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self._agent_path = agent_path
        self._host = host
        self._port = port if port != 0 else _find_free_port()
        self._proc: subprocess.Popen[bytes] | None = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._output: BinaryIO | None = None
        self._client: OmnigentClient | None = None

    @property
    def base_url(self) -> str:
        """The server's base URL."""
        return f"http://{self._host}:{self._port}"

    @property
    def client(self) -> OmnigentClient:
        """A pre-configured client connected to this server."""
        if self._client is None:
            raise RuntimeError("Server not started — use 'async with LocalServer(...) as server:'")
        return self._client

    async def __aenter__(self) -> LocalServer:
        try:
            await _run_blocking_lifecycle_step(self._start)
            # Import here to avoid circular import at module level.
            from ._client import OmnigentClient

            self._client = OmnigentClient(base_url=self.base_url)
            return self
        except BaseException:
            await _run_blocking_lifecycle_step(self._stop)
            raise

    async def __aexit__(self, *exc: object) -> None:
        client = self._client
        self._client = None
        try:
            if client is not None:
                await client.close()
        finally:
            await _run_blocking_lifecycle_step(self._stop)

    def _start(self) -> None:
        """Launch the server subprocess."""
        self._tmpdir = tempfile.TemporaryDirectory(prefix="omnigent-client-")
        tmpdir = pathlib.Path(self._tmpdir.name)
        db_uri = f"sqlite:///{tmpdir}/chat.db"
        art_loc = str(tmpdir / "artifacts")

        try:
            # Write output to a regular file so verbose servers cannot fill a
            # PIPE and block. The tail remains available for startup errors.
            self._output = (tmpdir / "server.log").open("w+b")

            # Resolve the omnigent project root so Alembic can find
            # its migrations directory. Walk up from the agent path or
            # from this file's location looking for omnigent/cli.py.
            project_root = self._find_project_root()

            self._proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "omnigent.cli",
                    "server",
                    "--host",
                    self._host,
                    "--port",
                    str(self._port),
                    "--database-uri",
                    db_uri,
                    "--artifact-location",
                    art_loc,
                    "--agent",
                    os.path.abspath(self._agent_path),
                ],
                env={**os.environ},
                cwd=project_root,
                stdout=self._output,
                stderr=subprocess.STDOUT,
            )
            self._wait_for_ready()
        except BaseException:
            self._stop()
            raise

    def _find_project_root(self) -> str:
        """Find the omnigent project root directory.

        Walks up from the agent path looking for a directory that
        contains ``omnigent/cli.py``.
        """
        # Try from agent path first.
        candidate = pathlib.Path(self._agent_path).resolve()
        for parent in [candidate, *list(candidate.parents)]:
            if (parent / "omnigent" / "cli.py").exists():
                return str(parent)

        # Try from this file's location (inside frontends/clients/python/).
        candidate = pathlib.Path(__file__).resolve()
        for parent in candidate.parents:
            if (parent / "omnigent" / "cli.py").exists():
                return str(parent)

        # Fallback to cwd.
        return os.getcwd()

    def _wait_for_ready(self, timeout: float = 15.0) -> None:
        """Poll until the server responds."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                out = self._output_tail()
                raise RuntimeError(
                    f"Server exited with code {self._proc.returncode}.\n{out[-3000:]}"
                )
            try:
                resp = httpx.get(f"{self.base_url}/health", timeout=2.0)
                if resp.status_code == 200:
                    return
            except httpx.ConnectError:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"Server did not start within {timeout}s")

    def _output_tail(self, max_bytes: int = 3000) -> str:
        """Return up to *max_bytes* of captured server output."""
        if self._output is None:
            return ""
        self._output.flush()
        self._output.seek(0, os.SEEK_END)
        size = self._output.tell()
        self._output.seek(max(0, size - max_bytes))
        return self._output.read().decode(errors="replace")

    def _stop(self) -> None:
        """Stop the server subprocess and release all owned resources."""
        proc = self._proc
        try:
            if proc is not None:
                if proc.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        with contextlib.suppress(ProcessLookupError):
                            proc.kill()
                        proc.wait()
                else:
                    proc.wait()
        finally:
            self._proc = None
            if self._output is not None:
                self._output.close()
                self._output = None
            if self._tmpdir is not None:
                self._tmpdir.cleanup()
                self._tmpdir = None
