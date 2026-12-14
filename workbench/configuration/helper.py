"""Fixed, short-lived configuration resolver process; never a training Worker."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading

from .revision import RevisionChanged, RevisionGuard, SOURCE_ROOT


REQUEST_LIMIT = 512 * 1024
RESPONSE_LIMIT = 4 * 1024 * 1024


class HelperUnavailable(RuntimeError):
    def __init__(self, code="CONFIGURATION_HELPER_UNAVAILABLE"):
        self.code = code
        super().__init__(code)


class ConfigurationResolver:
    """Only trusted Python code configures deadlines; HTTP cannot choose argv."""
    def __init__(self, *, timeout=20.0, capacity=2):
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or not .1 <= timeout <= 60:
            raise ValueError("Configuration helper timeout must be between 0.1 and 60 seconds")
        if type(capacity) is not int or not 1 <= capacity <= 4:
            raise ValueError("Configuration helper capacity must be between one and four")
        self.timeout = timeout
        self._slots = threading.BoundedSemaphore(capacity)

    def resolve(self, request, *, expected_revision):
        if (type(expected_revision) is not str or len(expected_revision) != 64
                or any(value not in "0123456789abcdef" for value in expected_revision)):
            raise ValueError("Expected a configuration source SHA-256")
        encoded = json.dumps({"protocol_version": 1, "source_revision": expected_revision, "request": request},
                             ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(encoded) > REQUEST_LIMIT:
            raise HelperUnavailable("CONFIGURATION_REQUEST_TOO_LARGE")
        if not self._slots.acquire(blocking=False):
            raise HelperUnavailable("CONFIGURATION_HELPER_BUSY")
        try:
            try:
                result = subprocess.run([sys.executable, "-B", "-m", "workbench.configuration.helper"],
                    input=encoded, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=SOURCE_ROOT,
                    env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8"),
                    timeout=self.timeout, shell=False, close_fds=True,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            except subprocess.TimeoutExpired:
                raise HelperUnavailable("CONFIGURATION_HELPER_TIMEOUT") from None
            except OSError:
                raise HelperUnavailable() from None
            if len(result.stdout) > RESPONSE_LIMIT:
                raise HelperUnavailable("CONFIGURATION_RESPONSE_TOO_LARGE")
            try:
                response = json.loads(result.stdout.decode("utf-8"))
                json.dumps(response, allow_nan=False)
            except (UnicodeError, ValueError, RecursionError):
                raise HelperUnavailable() from None
            if type(response) is not dict:
                raise HelperUnavailable()
            if response.get("error") == "SOURCE_REVISION_CHANGED":
                raise RevisionChanged("Configuration helper source differs; restart and refresh its schema")
            if response.get("error") == "CONFIGURATION_RESPONSE_TOO_LARGE":
                raise HelperUnavailable("CONFIGURATION_RESPONSE_TOO_LARGE")
            if (result.returncode != 0 or type(response.get("protocol_version")) is not int or response.get("protocol_version") != 1 or
                    response.get("source_revision") != expected_revision or type(response.get("result")) is not dict):
                raise HelperUnavailable()
            return response["result"]
        finally:
            self._slots.release()


def _run_request():
    guard = RevisionGuard()
    try:
        raw = sys.stdin.buffer.read(REQUEST_LIMIT + 1)
        if len(raw) > REQUEST_LIMIT:
            raise ValueError("Request is too large")
        envelope = json.loads(raw.decode("utf-8"))
        if type(envelope) is not dict or set(envelope) != {"protocol_version", "source_revision", "request"}:
            raise ValueError("Invalid helper request")
        if type(envelope["protocol_version"]) is not int or envelope["protocol_version"] != 1:
            raise ValueError("Unsupported helper protocol")
        revision = guard.check()
        if envelope["source_revision"] != revision:
            raise RevisionChanged("Source revision differs")
        from .resolution import resolve_document
        resolved = resolve_document(envelope["request"])
        guard.check()
        result = {"protocol_version": 1, "source_revision": revision, "result": resolved}
        status = 0
    except RevisionChanged:
        result, status = {"error": "SOURCE_REVISION_CHANGED"}, 2
    except BaseException:
        # Never return stderr, paths, source text or unexpected exception values.
        result, status = {"error": "CONFIGURATION_HELPER_FAILED"}, 3
    encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(encoded) > RESPONSE_LIMIT:
        encoded, status = b'{"error":"CONFIGURATION_RESPONSE_TOO_LARGE"}', 3
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()
    return status


def main():
    # The parent enforces the shorter request deadline and reaps its child.
    # This independent ceiling also bounds a helper if its API parent dies.
    watchdog = threading.Timer(60.0, lambda: os._exit(124))
    watchdog.daemon = True
    watchdog.start()
    try:
        return _run_request()
    finally:
        watchdog.cancel()


if __name__ == "__main__":
    raise SystemExit(main())
