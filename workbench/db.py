"""Explicit SQLite initialization, short transactions and online backups.

Importing or constructing Database does not create files. The coordinator is
shared by canonical database path within this process; SQLite BEGIN IMMEDIATE
also serializes writers in other processes. Workers must never use this module.
No connection is shared between threads, and no transaction runs model/file I/O.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Iterator
from uuid import uuid4

from workbench.paths import WorkspacePaths

SCHEMA_VERSION = 1
DEFAULT_EXPERIMENT_ID = "00000000-0000-4000-8000-000000000001"
DATABASE_FILENAME = "workbench.sqlite3"


class DatabaseError(RuntimeError):
    """The local Workbench database cannot be used safely."""


class SchemaVersionError(DatabaseError):
    """The database requires an unsupported schema migration."""


class SchemaIntegrityError(DatabaseError):
    """The schema does not match the explicitly supported migration."""


class _Coordinator:
    def __init__(self):
        self.lock = threading.RLock()
        self.active = threading.local()


_COORDINATORS: dict[str, _Coordinator] = {}
_COORDINATORS_LOCK = threading.Lock()


def _coordinator(path: Path) -> _Coordinator:
    key = os.path.normcase(str(path))
    with _COORDINATORS_LOCK:
        return _COORDINATORS.setdefault(key, _Coordinator())


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _migration_sql() -> str:
    return files("workbench").joinpath("migrations/001_phase1.sql").read_text(encoding="utf-8")


def _execute_migration(connection: sqlite3.Connection, script: str) -> None:
    # executescript() commits an existing transaction under legacy sqlite3
    # transaction control. Each complete statement is instead executed inside
    # our one explicit transaction, including all DDL and user_version.
    pending = ""
    for line in script.splitlines(keepends=True):
        pending += line
        if sqlite3.complete_statement(pending):
            connection.execute(pending)
            pending = ""
    if pending.strip():
        raise SchemaIntegrityError("Migration has an incomplete SQL statement")


def _schema(connection: sqlite3.Connection) -> tuple[tuple[str, str, str, str], ...]:
    return tuple(tuple(row) for row in connection.execute(
        "SELECT type,name,tbl_name,sql FROM sqlite_schema "
        "WHERE name NOT GLOB 'sqlite_*' ORDER BY type,name"
    ))


@lru_cache(maxsize=1)
def _expected_schema() -> tuple[tuple[str, str, str, str], ...]:
    connection = sqlite3.connect(":memory:", isolation_level=None)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("BEGIN IMMEDIATE")
        _execute_migration(connection, _migration_sql())
        return _schema(connection)
    finally:
        connection.close()


class Database:
    """SQLite owner for an explicitly configured, local WorkspacePaths root.

    initialize() is the only operation that creates the database. It accepts a
    new/empty v0 database or this exact v1 schema; future and unknown schemas are
    refused. Future migrations must add a version-specific path and take an
    online backup before their first change, rather than claiming unknown DBs.
    read()/write() return sqlite3.Row connections and must be kept short. These
    are internal trusted-code primitives, not an arbitrary SQL product API.
    """

    def __init__(self, workspace: WorkspacePaths | str | os.PathLike[str], *, busy_timeout_ms: int = 5000):
        if type(busy_timeout_ms) is not int or not 0 <= busy_timeout_ms <= 60000:
            raise ValueError("busy_timeout_ms must be an integer from 0 to 60000")
        self.workspace = workspace if isinstance(workspace, WorkspacePaths) else WorkspacePaths(workspace)
        self.path = self.workspace.resolve(DATABASE_FILENAME, for_write=True)
        self.busy_timeout_ms = busy_timeout_ms
        self._coordinator = _coordinator(self.path)

    def _check_paths(self) -> Path:
        # SQLite can open/create sidecars even for a reader of a WAL database.
        # Reject reparse points for the root, DB and all known SQLite sidecars.
        for suffix in ("", "-wal", "-shm", "-journal"):
            self.workspace.resolve(DATABASE_FILENAME + suffix, for_write=True)
        return self.workspace.resolve(DATABASE_FILENAME, for_write=True)

    def _connect(self, path: Path, *, readonly: bool, require_wal: bool = True) -> sqlite3.Connection:
        connection = sqlite3.connect(path.as_uri() + ("?mode=ro" if readonly else "?mode=rw"),
                                     uri=True, isolation_level=None,
                                     timeout=self.busy_timeout_ms / 1000)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
            if connection.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
                raise DatabaseError("SQLite foreign key enforcement is unavailable")
            if readonly:
                connection.execute("PRAGMA query_only = ON")
                if require_wal and connection.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
                    raise DatabaseError("Workbench database is not in WAL mode")
            elif require_wal:
                if connection.execute("PRAGMA journal_mode = WAL").fetchone()[0].lower() != "wal":
                    raise DatabaseError("SQLite cannot enable WAL for this workspace")
                connection.execute("PRAGMA synchronous = FULL")
            return connection
        except BaseException:
            connection.close()
            raise

    @staticmethod
    def _validate(connection: sqlite3.Connection, *, allow_empty: bool = False) -> int:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version == 0 and allow_empty:
            if _schema(connection):
                raise SchemaIntegrityError("Refusing to initialize a nonempty, unversioned database")
            return version
        if version != SCHEMA_VERSION:
            raise SchemaVersionError(f"Unsupported database version {version}; expected {SCHEMA_VERSION}")
        if _schema(connection) != _expected_schema():
            raise SchemaIntegrityError("Database schema differs from migration 001_phase1.sql")
        return version

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        with self._coordinator.lock:
            if getattr(self._coordinator.active, "writing", False):
                raise DatabaseError("Nested writes, initialization and backups are not supported")
            self._coordinator.active.writing = True
            try:
                yield
            finally:
                self._coordinator.active.writing = False

    def initialize(self) -> None:
        """Atomically install v1 plus Default; repeat calls are read-only checks.

        Existing empty v0 files receive an online pre-migration backup and file
        manifest. Failed DDL leaves user_version=0 and no partially created
        tables. Existing v1 corruption is reported, never silently repaired.
        """
        with self._exclusive():
            path = self._check_paths()
            existed = path.exists()
            if existed:
                connection = self._connect(path, readonly=True, require_wal=False)
                try:
                    version = self._validate(connection, allow_empty=True)
                    if version == SCHEMA_VERSION:
                        if connection.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
                            raise DatabaseError("Workbench database is not in WAL mode")
                        if not connection.execute("SELECT 1 FROM experiments WHERE id = ?", (DEFAULT_EXPERIMENT_ID,)).fetchone():
                            raise SchemaIntegrityError("Default Experiment is missing")
                        if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
                            raise SchemaIntegrityError("Database contains foreign key violations")
                        return
                finally:
                    connection.close()
                self._backup(f"database_backups/pre-v1-{uuid4()}.sqlite3", allow_empty=True)
            self.workspace.root.mkdir(parents=True, exist_ok=True)
            self._check_paths()
            if not existed:
                # Exclusive creation avoids accidentally claiming a file which
                # appeared after the existence check.
                with path.open("xb"):
                    pass
            connection = self._connect(self._check_paths(), readonly=False)
            try:
                connection.execute("BEGIN IMMEDIATE")
                self._validate(connection, allow_empty=True)
                _execute_migration(connection, _migration_sql())
                now = _utc_now()
                connection.execute(
                    "INSERT INTO experiments(id,name,created_at,updated_at) VALUES (?,?,?,?)",
                    (DEFAULT_EXPERIMENT_ID, "Default", now, now),
                )
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                self._validate(connection)
                if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise SchemaIntegrityError("Migration introduced foreign key violations")
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
            finally:
                connection.close()

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        """Open a separate read-only snapshot; no implicit initialization."""
        path = self._check_paths()
        if not path.is_file():
            raise DatabaseError("Database is not initialized; call initialize() explicitly")
        connection = self._connect(path, readonly=True)
        try:
            connection.execute("BEGIN")
            self._validate(connection)
            yield connection
        finally:
            connection.rollback()
            connection.close()

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        """One short BEGIN IMMEDIATE transaction, commit or full rollback."""
        with self._exclusive():
            path = self._check_paths()
            if not path.is_file():
                raise DatabaseError("Database is not initialized; call initialize() explicitly")
            # Validate before any mutable journal-mode PRAGMA on unknown files.
            probe = self._connect(path, readonly=True)
            try:
                self._validate(probe)
            finally:
                probe.close()
            connection = self._connect(self._check_paths(), readonly=False)
            try:
                connection.execute("BEGIN IMMEDIATE")
                self._validate(connection)
                yield connection
                if not connection.in_transaction:
                    raise DatabaseError("Caller ended the managed write transaction")
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
            finally:
                connection.close()

    def backup(self, relative_destination: str | os.PathLike[str]) -> Path:
        """Online SQLite backup into a new workspace file, plus JSON manifest.

        Includes committed WAL pages. Never overwrites a DB or existing backup.
        A backup is a standalone DELETE-journal snapshot, not an active workspace
        DB; use the offline full-workspace maintenance command for restoration.
        This database-only snapshot does not include checkpoints or JSONL files.
        """
        with self._exclusive():
            return self._backup(relative_destination)

    def _backup(self, relative_destination: str | os.PathLike[str], *, allow_empty: bool = False) -> Path:
        source_path = self._check_paths()
        if not source_path.is_file():
            raise DatabaseError("Database is not initialized")
        destination = self.workspace.resolve(relative_destination, for_write=True)
        if destination in {Path(str(source_path) + suffix) for suffix in ("", "-wal", "-shm", "-journal")}:
            raise FileExistsError("Backup destination is reserved for the active SQLite database")
        relative = destination.relative_to(self.workspace.root)
        manifest_relative = str(relative) + ".manifest.json"
        manifest = self.workspace.resolve(manifest_relative, for_write=True)
        for suffix in ("", "-wal", "-shm", "-journal", ".manifest.json"):
            candidate = self.workspace.resolve(str(relative) + suffix, for_write=True)
            if candidate.exists():
                raise FileExistsError(f"Backup target or companion already exists: {candidate.name}")
        source = self._connect(source_path, readonly=True, require_wal=not allow_empty)
        created = False
        manifest_created = False
        try:
            version = self._validate(source, allow_empty=allow_empty)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination = self.workspace.resolve(relative, for_write=True)
            with destination.open("xb"):
                pass
            created = True
            target = self._connect(destination, readonly=False, require_wal=False)
            try:
                source.backup(target)
                self._validate(target, allow_empty=allow_empty)
                if target.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise SchemaIntegrityError("Backup contains foreign key violations")
                if target.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    raise SchemaIntegrityError("Backup integrity check failed")
                target.execute("PRAGMA journal_mode = DELETE")
            finally:
                target.close()
            digest = hashlib.sha256()
            with destination.open("rb") as copied:
                for chunk in iter(lambda: copied.read(1024 * 1024), b""):
                    digest.update(chunk)
            payload = {"schema_version": version, "created_at": _utc_now(),
                       "source": DATABASE_FILENAME, "method": "sqlite3.Connection.backup",
                       "files": [{"path": relative.as_posix(), "size_bytes": destination.stat().st_size,
                                  "sha256": digest.hexdigest()}]}
            manifest = self.workspace.resolve(manifest_relative, for_write=True)
            with manifest.open("x", encoding="utf-8", newline="\n") as output:
                manifest_created = True
                json.dump(payload, output, ensure_ascii=False, indent=2)
                output.write("\n")
            return destination
        except BaseException:
            if manifest_created:
                self.workspace.resolve(manifest_relative, for_write=True).unlink(missing_ok=True)
            if created:
                self.workspace.resolve(relative, for_write=True).unlink(missing_ok=True)
            raise
        finally:
            source.close()
