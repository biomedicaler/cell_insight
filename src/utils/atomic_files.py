"""Local same-directory atomic publication; no training or Web dependencies."""
import os
from pathlib import Path
from uuid import uuid4
from .local_paths import io_path


def atomic_write(path, writer):
    path = Path(path)
    temporary = io_path(path.with_name(".pending-" + uuid4().hex))
    try:
        with temporary.open("xb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, io_path(path))
    finally:
        temporary.unlink(missing_ok=True)


def atomic_bytes(path, data):
    atomic_write(path, lambda stream: stream.write(data))
