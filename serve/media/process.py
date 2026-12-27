"""One `sd-server` child process: its start, its end, and the requests this server makes to it."""
from __future__ import annotations

import collections
import http.client
import json
import os
import re
import socket
import subprocess
import threading
import time

from serve.engine import lifeline
from serve.engine.errors import EngineDied, EngineStartError
from serve.util.console import tagged

START_TIMEOUT_S = 1800.0            # sd-server reads its weights before it listens: tens of GiB off a slow disk
READY_POLL_S = 0.25
STOP_WAIT_S = 10.0
REQUEST_TIMEOUT_S = 120.0
TAIL_LINES = 20                     # the output lines an error quotes
CAPABILITIES = "/sdcpp/v1/capabilities"
ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")       # a progress bar's terminal codes


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def error_text(body: bytes) -> str:
    """The message of sd-server's error body: {"error": TEXT[, "message": TEXT]} or {"error": {"message": TEXT}}."""
    text = body.decode("utf-8", "replace")
    try:
        obj = json.loads(text)
    except ValueError:
        obj = None
    error = obj.get("error") if isinstance(obj, dict) else None
    if isinstance(error, dict):
        error = error.get("message")
    elif isinstance(error, str) and isinstance(obj.get("message"), str):
        error = f"{error}: {obj['message']}"
    return error if isinstance(error, str) and error else text[:500] or "an empty reply"


class SdServer:
    """The router's `engine` of an image or video model."""
    asleep = False
    max_context = 0

    def __init__(self, name: str, exe: str, args: list[str], gpu: int):
        self.name, self.exe, self.args, self.gpu = name, exe, args, gpu
        self.proc: subprocess.Popen | None = None
        self.port = 0
        self.tail: collections.deque[str] = collections.deque(maxlen=TAIL_LINES)
        self.lock = threading.Lock()                # one start at a time
        self.closed = False                         # the server is stopping: no start from now on

    def alive(self) -> bool:
        proc = self.proc
        return proc is not None and proc.poll() is None

    def start(self) -> None:
        """Start the process and wait until it answers, which is when its model is loaded."""
        with self.lock:
            if self.alive():
                return
            self.port = free_port()
            self.tail.clear()
            env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(self.gpu)}
            command = [self.exe, "--listen-ip", "127.0.0.1", "--listen-port", str(self.port), *self.args]
            if self.closed:
                raise EngineDied("the server is stopping")
            try:
                proc = self.proc = lifeline.popen(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                                  stderr=subprocess.STDOUT)
            except OSError as e:
                raise EngineStartError(f"{self.exe} did not start: {e.strerror or e}") from None
            reader = threading.Thread(target=self._read, args=(proc.stdout,), daemon=True, name="sd-server-output")
            reader.start()
            deadline = time.monotonic() + START_TIMEOUT_S
            while True:
                if proc.poll() is not None:
                    reader.join(2.0)
                    raise EngineStartError(self._ended(proc))
                try:
                    if self._http("GET", CAPABILITIES, None, 5.0)[0] == 200:
                        return
                except (OSError, http.client.HTTPException):
                    pass
                if time.monotonic() > deadline:
                    self.unload()
                    raise EngineStartError(f"sd-server was not ready after {START_TIMEOUT_S:.0f} s")
                time.sleep(READY_POLL_S)

    def _read(self, pipe) -> None:
        """The process's output into the server's log. A progress bar redraws its line with a carriage return: only
        the lines that end are kept."""
        rest = b""
        with pipe:
            while chunk := pipe.read1(65536):
                *lines, rest = re.split(rb"\r?\n", rest + chunk)
                rest = rest[-4096:]
                for raw in lines:
                    line = ESCAPE.sub("", raw.rsplit(b"\r", 1)[-1].decode("utf-8", "replace")).rstrip()
                    if line:
                        self.tail.append(line)
                        print(tagged("media", f"{self.name}: {line}"), flush=True)

    def _ended(self, proc) -> str:
        said = "\n".join(self.tail)
        return f"sd-server ended with exit code {proc.returncode}" + (f"; its last output:\n{said}" if said else "")

    def unload(self) -> None:
        """End the process: its VRAM and its RAM are free when this returns."""
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(STOP_WAIT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(STOP_WAIT_S)

    def close(self) -> None:
        self.closed = True
        self.unload()

    def _http(self, method: str, path: str, body: bytes | None, timeout: float) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
            reply = conn.getresponse()
            return reply.status, reply.read()
        finally:
            conn.close()

    def request(self, method: str, path: str, obj=None) -> tuple[int, bytes]:
        """(status, body) of one request; EngineDied when the process is gone or does not answer."""
        try:
            return self._http(method, path, None if obj is None else json.dumps(obj).encode(), REQUEST_TIMEOUT_S)
        except (OSError, http.client.HTTPException) as e:
            proc = self.proc
            if proc is not None:
                try:                                        # a crash closes the connection just before the process ends
                    proc.wait(1.0)
                    raise EngineDied(self._ended(proc)) from None
                except subprocess.TimeoutExpired:
                    pass
            raise EngineDied(f"sd-server did not answer {method} {path}: {e}") from None

    def json(self, method: str, path: str, obj=None) -> tuple[int, dict]:
        """`request` with the reply parsed; an error's reply is {"error": its message}."""
        status, body = self.request(method, path, obj)
        if status >= 400:
            return status, {"error": error_text(body)}
        try:
            reply = json.loads(body or b"{}")
        except ValueError:
            reply = None
        if not isinstance(reply, dict):
            raise EngineDied(f"sd-server's answer to {method} {path} is not a JSON object")
        return status, reply
