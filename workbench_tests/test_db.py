"""P1-02 SQLite boundaries; all files and writers stay in temporary workspaces."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4

from workbench.db import (DATABASE_FILENAME, DEFAULT_EXPERIMENT_ID, SCHEMA_VERSION,
                          Database, DatabaseError, SchemaIntegrityError, SchemaVersionError)
from workbench.paths import PathPolicyError, WorkspacePaths

NOW = "2026-12-11T00:00:00Z"
TABLES = {"experiments", "runs", "tasks", "metrics", "task_events", "artifacts", "settings"}


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight db ")
        self.base = Path(self.temporary.name).resolve()
        self.root = self.base / "工作区 with spaces"
        self.database = Database(WorkspacePaths(self.root))
        self.database.initialize()

    def tearDown(self):
        self.assertEqual(self.base, Path(self.temporary.name).resolve())
        self.temporary.cleanup()

    def run_record(self, connection, **overrides):
        values = dict(id=str(uuid4()), experiment_id=DEFAULT_EXPERIMENT_ID,
                      model_name="unet", pipeline_type="unet", created_at=NOW)
        values.update(overrides)
        columns = ",".join(values)
        connection.execute(f"INSERT INTO runs({columns}) VALUES ({','.join('?' for _ in values)})", tuple(values.values()))
        return values["id"]

    def task_record(self, connection, **overrides):
        values = dict(id=str(uuid4()), kind="asset_prepare", idempotency_key=str(uuid4()),
                      request_hash="a" * 64, created_at=NOW, updated_at=NOW)
        values.update(overrides)
        columns = ",".join(values)
        connection.execute(f"INSERT INTO tasks({columns}) VALUES ({','.join('?' for _ in values)})", tuple(values.values()))
        return values["id"]

    def test_constructor_and_read_do_not_initialize(self):
        untouched = self.base / "not created"
        database = Database(untouched)
        self.assertFalse(untouched.exists())
        for operation in (database.read, database.write):
            with self.assertRaises(DatabaseError), operation():
                pass
        self.assertFalse(untouched.exists())

    def test_exact_seven_tables_default_and_repeat_initialize(self):
        self.database.initialize()
        with self.database.read() as connection:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
            self.assertEqual(tables - {"sqlite_sequence"}, TABLES)
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], SCHEMA_VERSION)
            default = connection.execute("SELECT * FROM experiments").fetchall()
            self.assertEqual(len(default), 1)
            self.assertEqual(default[0]["id"], DEFAULT_EXPERIMENT_ID)
            self.assertEqual(default[0]["name"], "Default")
            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            for table in TABLES:
                for foreign_key in connection.execute(f"PRAGMA foreign_key_list({table})"):
                    self.assertEqual(foreign_key["on_delete"], "RESTRICT")
                    self.assertIn(foreign_key["table"], TABLES)
            for forbidden in ("models", "datasets", "run_artifacts", "resource_leases"):
                self.assertNotIn(forbidden, tables)

    def test_connection_pragmas_and_read_only(self):
        for operation in (self.database.read, self.database.write):
            with operation() as connection:
                self.assertIs(connection.row_factory, sqlite3.Row)
                self.assertEqual(connection.execute("PRAGMA foreign_keys").fetchone()[0], 1)
                self.assertEqual(connection.execute("PRAGMA busy_timeout").fetchone()[0], 5000)
                self.assertEqual(connection.execute("PRAGMA journal_mode").fetchone()[0], "wal")
        with self.database.read() as connection:
            self.assertEqual(connection.execute("PRAGMA query_only").fetchone()[0], 1)
            with self.assertRaises(sqlite3.OperationalError):
                connection.execute("DELETE FROM experiments")

    def test_unknown_version_and_nonempty_v0_are_not_claimed(self):
        for version, table_name in ((0, "owned_elsewhere"), (0, "sqlitecustom"), (2, "owned_elsewhere"), (100, "owned_elsewhere")):
            with self.subTest(version=version, table=table_name):
                root = self.base / f"foreign-{version}-{table_name}"
                root.mkdir()
                path = root / DATABASE_FILENAME
                connection = sqlite3.connect(path)
                connection.execute(f"CREATE TABLE {table_name}(secret TEXT)")
                connection.execute(f"INSERT INTO {table_name} VALUES ('preserve')")
                connection.execute(f"PRAGMA user_version = {version}")
                connection.commit()
                connection.close()
                before = path.read_bytes()
                error = SchemaIntegrityError if version == 0 else SchemaVersionError
                with self.assertRaises(error):
                    Database(root).initialize()
                self.assertEqual(path.read_bytes(), before)
                self.assertFalse((root / "database_backups").exists())

    def test_v1_missing_table_or_index_is_rejected_not_repaired(self):
        with self.database.write() as connection:
            connection.execute("DROP INDEX tasks_queue_idx")
        with self.assertRaises(SchemaIntegrityError):
            self.database.initialize()
        with self.assertRaises(SchemaIntegrityError), self.database.write():
            pass

    def test_v1_extra_table_with_sqlite_prefix_is_rejected(self):
        with self.database.write() as connection:
            connection.execute("CREATE TABLE sqliteXowned(secret TEXT)")
        before = self.database.path.read_bytes()
        with self.assertRaises(SchemaIntegrityError):
            self.database.initialize()
        self.assertEqual(self.database.path.read_bytes(), before)
        with self.assertRaises(SchemaIntegrityError), self.database.read():
            pass

    def test_existing_empty_database_has_pre_migration_backup_manifest(self):
        root = self.base / "existing empty"
        root.mkdir()
        path = root / DATABASE_FILENAME
        path.touch()
        Database(root).initialize()
        backups = list((root / "database_backups").glob("*.sqlite3"))
        self.assertEqual(len(backups), 1)
        manifest = json.loads(Path(str(backups[0]) + ".manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], 0)
        with closing(sqlite3.connect(backups[0])) as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 0)
            self.assertEqual(connection.execute("SELECT name FROM sqlite_schema").fetchall(), [])

    def test_migration_failure_rolls_back_ddl_and_version(self):
        root = self.base / "failed migration"
        database = Database(root)
        script = "CREATE TABLE partial(id INTEGER);\nCREATE TABLE malformed(;\n"
        with patch("workbench.db._migration_sql", return_value=script):
            with self.assertRaises(sqlite3.Error):
                database.initialize()
        with closing(sqlite3.connect(database.path)) as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 0)
            self.assertEqual(connection.execute("SELECT name FROM sqlite_schema WHERE type='table'").fetchall(), [])
        database.initialize()
        with database.read() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM experiments").fetchone()[0], 1)

    def test_incomplete_migration_rolls_back(self):
        database = Database(self.base / "incomplete migration")
        with patch("workbench.db._migration_sql", return_value="CREATE TABLE partial(id INTEGER);\nCREATE TABLE unfinished("):
            with self.assertRaises(SchemaIntegrityError):
                database.initialize()
        with closing(sqlite3.connect(database.path)) as connection:
            self.assertEqual(connection.execute("SELECT name FROM sqlite_schema").fetchall(), [])
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 0)

    def test_failed_transaction_and_foreign_key_are_atomic(self):
        with self.assertRaises(sqlite3.IntegrityError), self.database.write() as connection:
            self.run_record(connection)
            self.task_record(connection, run_id=str(uuid4()), kind="train")
        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 0)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0], 0)
        with self.assertRaises(RuntimeError), self.database.write() as connection:
            self.run_record(connection)
            raise RuntimeError("simulate interrupted transaction")
        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 0)

    def test_resume_insertion_order_and_restrict_delete(self):
        artifact_id = str(uuid4())
        with self.database.write() as connection:
            source_id = self.run_record(connection)
            connection.execute(
                "INSERT INTO artifacts(id,run_id,kind,logical_name,version,path,media_type,status,pinned,created_at) "
                "VALUES (?,?,'checkpoint','best','1','checkpoints/best.pt','application/octet-stream','COMMITTED',1,?)",
                (artifact_id, source_id, NOW),
            )
            resumed_id = self.run_record(connection, parent_run_id=source_id, resume_artifact_id=artifact_id)
        for table, identity in (("artifacts", artifact_id), ("runs", source_id), ("experiments", DEFAULT_EXPERIMENT_ID)):
            with self.subTest(table=table), self.assertRaises(sqlite3.IntegrityError), self.database.write() as connection:
                connection.execute(f"DELETE FROM {table} WHERE id=?", (identity,))
        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT parent_run_id FROM runs WHERE id=?", (resumed_id,)).fetchone()[0], source_id)
            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_task_checks_json_states_cursors_and_stop_evidence(self):
        invalid = [dict(state="PAUSED"), dict(health="dead"), dict(phase="paused"),
                   dict(kind="train"), dict(kind="asset_prepare", run_id=str(uuid4())),
                   dict(payload_json="not json"), dict(payload_json="[]"), dict(version=0),
                   dict(last_source_seq=-1), dict(ingest_byte_offset=-1), dict(worker_pid=0),
                   dict(stop_mode="boundary"), dict(stop_seen_at=NOW),
                   dict(stop_request_id=str(uuid4()), stop_mode="force", stop_requested_at=NOW, stop_ack_at=NOW),
                   dict(reserved_resource="gpu:unknown")]
        for overrides in invalid:
            with self.subTest(overrides=overrides), self.assertRaises(sqlite3.IntegrityError), self.database.write() as connection:
                self.task_record(connection, **overrides)

    def test_reservation_unique_and_not_automatically_released(self):
        with self.database.write() as connection:
            first = self.task_record(connection, reserved_resource="cpu:heavy")
            self.task_record(connection)
            self.task_record(connection)
            connection.execute("UPDATE tasks SET state='FAILED' WHERE id=?", (first,))
        with self.assertRaises(sqlite3.IntegrityError), self.database.write() as connection:
            self.task_record(connection, reserved_resource="cpu:heavy")
        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT reserved_resource FROM tasks WHERE id=?", (first,)).fetchone()[0], "cpu:heavy")

    def test_event_deduplication_and_metric_null_semantics(self):
        with self.database.write() as connection:
            run_id = self.run_record(connection)
            task_id = self.task_record(connection, kind="train", run_id=run_id)
            event_id = connection.execute(
                "INSERT INTO task_events(task_id,producer_id,source_seq,type,created_at) VALUES (?,?,1,'metric.batch',?)",
                (task_id, "producer", NOW),
            ).lastrowid
        with self.assertRaises(sqlite3.IntegrityError), self.database.write() as connection:
            connection.execute("INSERT INTO task_events(task_id,producer_id,source_seq,type,created_at) VALUES (?,?,1,'metric.batch',?)", (task_id, "producer", NOW))
        insert = ("INSERT INTO metrics(run_id,event_id,series_key,name,split,axis,aggregation,axis_value,value,value_status,observed_at) "
                  "VALUES (?,?,'loss','loss','train','summary','mean',?,?,?,?)")
        for axis_value, value, status in ((1, 0.5, "VALID"), (0, None, "VALID"), (0, float("inf"), "VALID"),
                                         (0, 0.0, "UNAVAILABLE"), (0, float("nan"), "VALID")):
            with self.subTest(value=value, status=status), self.assertRaises(sqlite3.IntegrityError), self.database.write() as connection:
                connection.execute(insert, (run_id, event_id, axis_value, value, status, NOW))
        with self.database.write() as connection:
            connection.execute(insert, (run_id, event_id, 0, None, "UNAVAILABLE", NOW))
        with self.assertRaises(sqlite3.IntegrityError), self.database.write() as connection:
            connection.execute(insert, (run_id, event_id, 0, 0.5, "VALID", NOW))

    def test_read_snapshot_does_not_block_writer(self):
        with self.database.read() as reader:
            self.assertEqual(reader.execute("SELECT COUNT(*) FROM settings").fetchone()[0], 0)
            with self.database.write() as writer:
                writer.execute("INSERT INTO settings(key,updated_at) VALUES ('new',?)", (NOW,))
            self.assertEqual(reader.execute("SELECT COUNT(*) FROM settings").fetchone()[0], 0)
        with self.database.read() as reader:
            self.assertEqual(reader.execute("SELECT COUNT(*) FROM settings").fetchone()[0], 1)

    def test_coordinator_is_shared_and_threaded_writes_do_not_get_lost(self):
        other = Database(self.root)
        self.assertIs(self.database._coordinator, other._coordinator)
        barrier = threading.Barrier(2)

        def insert_many(database, prefix):
            barrier.wait(timeout=5)
            for index in range(12):
                with database.write() as connection:
                    connection.execute("INSERT INTO settings(key,updated_at) VALUES (?,?)", (f"{prefix}{index}", NOW))

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(insert_many, self.database, "first"), pool.submit(insert_many, other, "second")]
            for future in futures:
                future.result(timeout=15)
        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM settings").fetchone()[0], 24)
        with self.database.write():
            with self.assertRaises(DatabaseError), other.write():
                pass
            with self.assertRaises(DatabaseError):
                other.backup("nested.sqlite3")

    def test_backup_includes_wal_and_manifest_and_refuses_overwrite(self):
        # Keep a read connection alive so closing the writer cannot checkpoint
        # and remove the WAL before the online backup is exercised.
        with self.database.read():
            with self.database.write() as connection:
                run_id = self.run_record(connection)
            self.assertGreater(Path(str(self.database.path) + "-wal").stat().st_size, 0)
            copied = self.database.backup("backups/副本.sqlite3")
        with closing(sqlite3.connect(copied)) as connection:
            self.assertEqual(connection.execute("SELECT id FROM runs").fetchone()[0], run_id)
            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 1)
        manifest = json.loads(Path(str(copied) + ".manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["files"][0]["sha256"], hashlib.sha256(copied.read_bytes()).hexdigest())
        before = copied.read_bytes()
        with self.assertRaises(FileExistsError):
            self.database.backup("backups/副本.sqlite3")
        self.assertEqual(copied.read_bytes(), before)
        for suffix in ("", "-wal", "-shm", "-journal"):
            with self.subTest(suffix=suffix), self.assertRaises(FileExistsError):
                self.database.backup(DATABASE_FILENAME + suffix)
        with self.assertRaises(PathPolicyError):
            self.database.backup("../escape.sqlite3")

    def test_backup_failure_removes_only_owned_partial_files(self):
        with patch("workbench.db.json.dump", side_effect=OSError("simulated disk full")):
            with self.assertRaises(OSError):
                self.database.backup("backups/partial.sqlite3")
        self.assertFalse((self.root / "backups/partial.sqlite3").exists())
        self.assertFalse((self.root / "backups/partial.sqlite3.manifest.json").exists())
        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM experiments").fetchone()[0], 1)

    def test_database_sidecar_reparse_is_rejected_before_sqlite_open(self):
        external = self.base / "external"
        external.mkdir()
        sentinel = external / "preserve.txt"
        sentinel.write_text("unchanged", encoding="utf-8")
        link = Path(str(self.database.path) + "-wal")
        self.assertFalse(link.exists())
        if os.name == "nt":
            result = subprocess.run([str(Path(os.environ["SystemRoot"]) / "System32/cmd.exe"), "/d", "/c", "mklink", "/J", str(link), str(external)], capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            link.symlink_to(external, target_is_directory=True)
        try:
            with self.assertRaises(PathPolicyError), self.database.read():
                pass
            with self.assertRaises(PathPolicyError), self.database.write():
                pass
            with self.assertRaises(PathPolicyError):
                self.database.initialize()
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "unchanged")
        finally:
            self.assertTrue(link.absolute().is_relative_to(self.base))
            if os.name == "nt":
                os.rmdir(link)
            else:
                link.unlink()


if __name__ == "__main__":
    unittest.main()
