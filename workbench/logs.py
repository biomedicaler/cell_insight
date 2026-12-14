"""Bounded append-only UTF-8 logs, addressed by Task/stream and byte cursor.

No arbitrary pathname API and no log content in SQLite. Generation uses the
opened file's identity and immutable attempt identity; appends preserve it.
Rotation, observed truncation and invalid UTF-8 cursor boundaries require an
explicit restart. Same-inode truncate-and-regrow between observations cannot
always be distinguished from append; active Worker logs must not be rewritten.
"""
from __future__ import annotations

import codecs
import hashlib
import json
import os
import re
import stat

from pydantic import TypeAdapter

from .contracts import UUIDString
from .db import Database
from .repository import NotFound
from .worker_io import AttemptFiles


_TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"}


def _identity(metadata):
    # Windows st_birthtime_ns is creation time. Unix ctime changes on append and
    # must not be included in a generation; inode/device remain the fallback.
    return (metadata.st_dev, metadata.st_ino, getattr(metadata, "st_birthtime_ns", 0))


def _generation(task_id, attempt_nonce, stream, metadata):
    encoded = json.dumps([task_id, attempt_nonce, stream, *_identity(metadata)], separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _response(*, available, generation, end_offset, offset, text="", pending_utf8=False,
              replacement_characters=0, gap=None):
    return {"available": available, "generation": generation, "text": text,
            "next_offset": offset, "end_offset": end_offset,
            "has_more": available and offset < end_offset and gap is None,
            "pending_utf8": pending_utf8, "replacement_characters": replacement_characters,
            "gap": gap}


class LogsService:
    def __init__(self, database: Database, gate=None):
        self.database, self.gate = database, gate

    def read(self, task_id, *, stream="stdout", generation=None, offset=0, max_bytes=65536):
        if self.gate is not None:
            self.gate()
        TypeAdapter(UUIDString).validate_python(task_id)
        if stream not in {"stdout", "stderr"}:
            raise ValueError("Only stdout and stderr streams are supported")
        if type(offset) is not int or not 0 <= offset <= 2**63 - 1:
            raise ValueError("offset must be a nonnegative integer")
        if type(max_bytes) is not int or not 4 <= max_bytes <= 256 * 1024:
            raise ValueError("max_bytes must be from 4 to 262144")
        if generation is not None and (type(generation) is not str or re.fullmatch(r"[0-9a-f]{64}", generation) is None):
            raise ValueError("generation must be a SHA-256 token")
        with self.database.read() as connection:
            row = connection.execute("SELECT attempt_nonce,state FROM tasks WHERE id=?", (task_id,)).fetchone()
            if row is None:
                raise NotFound("Task does not exist")
            nonce, task_state = row["attempt_nonce"], row["state"]
        if nonce is None:
            return _response(available=False, generation=None, end_offset=0, offset=0,
                             gap={"reason": "attempt_unavailable", "restart_offset": 0} if generation or offset else None)
        files = AttemptFiles(self.database.workspace, task_id, nonce)
        path = files.path(stream + ".log")  # Reject reparse traversal even though read-only.
        try:
            source = path.open("rb", buffering=0)
        except FileNotFoundError:
            return _response(available=False, generation=None, end_offset=0, offset=0,
                             gap={"reason": "log_missing", "restart_offset": 0} if generation or offset else None)
        with source:
            before = os.fstat(source.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("Log stream must be a regular file")
            current = _generation(task_id, nonce, stream, before)
            reason = None
            if generation is not None and generation != current:
                reason = "generation_changed"
            elif generation is None and offset:
                reason = "generation_required"
            elif offset > before.st_size:
                reason = "offset_past_end"
            elif offset and offset < before.st_size:
                source.seek(offset)
                following = source.read(1)
                if following and 0x80 <= following[0] <= 0xBF:
                    reason = "invalid_utf8_boundary"
            if reason:
                return _response(available=True, generation=current, end_offset=before.st_size, offset=0,
                                 gap={"reason": reason, "restart_offset": 0})
            source.seek(offset)
            data = source.read(min(max_bytes, before.st_size - offset))
            # A complete UTF-8 sequence crossing max_bytes stays for the next
            # request. Only a terminal stream may expose a corrupt final tail.
            final = task_state in _TERMINAL and offset + len(data) == before.st_size
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            text = decoder.decode(data, final=final)
            tail = decoder.getstate()[0]
            consumed = len(data) - len(tail)
            after = os.fstat(source.fileno())
            try:
                # Re-check the fixed path policy after reading too; an observed
                # junction/reparse replacement is never treated as a log file.
                current_path = files.path(stream + ".log").stat()
            except FileNotFoundError:
                current_path = None
            if current_path is None or _identity(after) != _identity(current_path):
                replacement = _generation(task_id, nonce, stream, current_path) if current_path else None
                return _response(available=current_path is not None, generation=replacement,
                                 end_offset=current_path.st_size if current_path else 0, offset=0,
                                 gap={"reason": "generation_changed_during_read", "restart_offset": 0})
            if after.st_size < before.st_size or len(data) != min(max_bytes, before.st_size - offset):
                return _response(available=True, generation=current, end_offset=after.st_size, offset=0,
                                 gap={"reason": "truncated_during_read", "restart_offset": 0})
            return _response(available=True, generation=current, end_offset=after.st_size,
                             offset=offset + consumed, text=text, pending_utf8=bool(tail),
                             replacement_characters=text.count("\ufffd") - data[:consumed].count(b"\xef\xbf\xbd"))
