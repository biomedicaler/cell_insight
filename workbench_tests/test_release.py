"""Production UI boundary and offline recovery; temporary workspaces only."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from workbench.app import AppSettings, create_app
from workbench.db import Database, SchemaVersionError
from workbench.maintenance import backup_workspace, restore_workspace, inspect_workspace


class ProductionUiTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'nt', 'Windows redirector identity')
    def test_entry_refuses_redirector_before_serving(self):
        from workbench.__main__ import main
        from types import SimpleNamespace
        from contextlib import redirect_stderr
        import io
        with tempfile.TemporaryDirectory() as temp, patch('uvicorn.run') as run, \
                patch('workbench.processes.identity.observe', return_value=SimpleNamespace(executable=str(Path(temp) / 'other.exe'))), \
                redirect_stderr(io.StringIO()) as error:
            with self.assertRaises(SystemExit) as refused:
                main(['--workspace', str(Path(temp) / 'workspace'), '--enable-task-management'])
            self.assertEqual(refused.exception.code, 2)
            self.assertIn('redirector', error.getvalue())
            run.assert_not_called()

    def test_same_origin_bootstrap_routes_assets_and_session_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            ui = root / 'ui'
            (ui / 'assets').mkdir(parents=True)
            (ui / 'index.html').write_text('<h1>built UI</h1>', encoding='utf-8')
            (ui / 'assets/app-a.js').write_text('export const loaded = true', encoding='utf-8')
            (ui / 'private.json').write_text('private sentinel', encoding='utf-8')
            options = AppSettings(root / 'uncreated', frontend_dir=ui)
            with TestClient(create_app(options), base_url='http://127.0.0.1:8765', client=('127.0.0.1', 1234)) as client:
                for path in ('/', '/overview', '/settings', '/training/new', '/training/tasks', '/runs/' + str(uuid4())):
                    response = client.get(path)
                    self.assertEqual(response.status_code, 200)
                    self.assertIn('built UI', response.text)
                    self.assertIn("frame-ancestors 'none'", response.headers['content-security-policy'])
                self.assertEqual(client.head('/').content, b'')
                self.assertIn('javascript', client.get('/assets/app-a.js').headers['content-type'])
                self.assertEqual(client.get('/assets/missing.js').status_code, 404)
                self.assertEqual(client.get('/api/v1/protocols/schema').status_code, 401)
                for path in ('/private.json', '/assets/%2e%2e/private.json', '/api/v1/missing'):
                    response = client.get(path, headers={'X-Workbench-Session': options.session_token})
                    self.assertEqual(response.status_code, 404)
                    self.assertNotIn('built UI', response.text)
                    self.assertNotIn('private sentinel', response.text)
                self.assertEqual(client.get('/', headers={'Origin': 'https://evil.example'}).status_code, 403)
                self.assertEqual(client.get('/', headers={'Host': 'evil.example'}).status_code, 400)
                self.assertEqual(client.post('/').status_code, 401)
            self.assertFalse(options.workspace.exists())

    def test_missing_build_fails_before_serving(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            with self.assertRaises(ValueError):
                create_app(AppSettings(root / 'workspace', frontend_dir=root / 'missing'))
            self.assertFalse((root / 'workspace').exists())


@unittest.skipUnless(os.name == 'nt', 'Real Windows singleton maintenance gate')
class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='ci recovery ')
        self.root = Path(self.temp.name).resolve()
        self.workspace = self.root / '工作区'
        self.database = Database(self.workspace)
        self.database.initialize()
        (self.workspace / 'artifact.bin').write_bytes(b'checkpoint fixture')
        self.backup = self.root / 'backup'

    def tearDown(self):
        import shutil
        self.assertEqual(self.root, Path(self.temp.name).resolve())
        self.assertEqual(self.root.parent, Path(tempfile.gettempdir()).resolve())
        self.assertTrue(self.root.name.startswith('ci recovery '))
        shutil.rmtree('\\\\?\\' + str(self.root))
        self.temp.cleanup()

    def test_deep_tree_is_backed_up_and_unreadable_walk_fails_closed(self):
        from workbench.worker_io import _io_path
        from workbench.maintenance import _files
        from workbench.paths import WorkspacePaths
        deep = self.workspace / ('a' * 90) / ('b' * 90) / ('c' * 90) / 'checkpoint.bin'
        _io_path(deep.parent).mkdir(parents=True)
        _io_path(deep).write_bytes(b'deep checkpoint evidence')
        self.assertGreater(len(str(deep.parent)), 260)
        backup_workspace(self.workspace, self.backup)
        manifest = json.loads((self.backup / 'manifest.json').read_text(encoding='utf-8'))
        relative = deep.relative_to(self.workspace).as_posix()
        self.assertIn(relative, [item['path'] for item in manifest['files']])
        self.workspace.rename(self.root / 'preserved-original')
        restore_workspace(self.workspace, self.backup)
        self.assertEqual(_io_path(deep).read_bytes(), b'deep checkpoint evidence')
        def failed_walk(*args, **kwargs):
            kwargs['onerror'](PermissionError('unreadable subtree'))
            yield
        with patch('workbench.maintenance.os.walk', failed_walk), self.assertRaises(PermissionError):
            list(_files(WorkspacePaths(self.workspace)))

    def test_roundtrip_retains_files_database_and_original_paths(self):
        result = backup_workspace(self.workspace, self.backup)
        self.assertGreaterEqual(result['files'], 2)
        original = inspect_workspace(self.workspace)
        self.workspace.rename(self.root / 'preserved-original')
        from workbench.__main__ import main
        from contextlib import redirect_stdout
        import io
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(['restore', '--workspace', str(self.workspace), '--source', str(self.backup)]), 0)
        restored = json.loads(output.getvalue())
        self.assertEqual(restored['schema_version'], 1)
        self.assertEqual((self.workspace / 'artifact.bin').read_bytes(), b'checkpoint fixture')
        self.assertEqual(inspect_workspace(self.workspace)['tasks'], original['tasks'])
        with Database(self.workspace).read() as connection:
            self.assertEqual(connection.execute('PRAGMA journal_mode').fetchone()[0], 'wal')

    def test_no_overwrite_relocation_nested_backup_or_incomplete_restore(self):
        backup_workspace(self.workspace, self.backup)
        with self.assertRaises(FileExistsError):
            backup_workspace(self.workspace, self.backup)
        with self.assertRaises(FileExistsError):
            restore_workspace(self.workspace, self.backup)
        with self.assertRaises(ValueError):
            restore_workspace(self.root / 'relocated', self.backup)
        with self.assertRaises(ValueError):
            backup_workspace(self.workspace, self.workspace / 'nested')
        self.workspace.rename(self.root / 'preserved-original')
        (self.backup / 'workspace/artifact.bin').write_bytes(b'corrupted')
        with self.assertRaises(ValueError):
            restore_workspace(self.workspace, self.backup)
        self.assertFalse(self.workspace.exists())
        self.assertTrue((self.root / 'preserved-original/artifact.bin').is_file())

    def test_running_supervisor_pending_tasks_and_live_identity_block_backup(self):
        from workbench.processes.locks import SingletonLock
        from workbench.processes.identity import observe
        from dataclasses import asdict
        lock = SingletonLock(self.workspace)
        self.assertTrue(lock.acquire())
        try:
            with self.assertRaises(RuntimeError):
                backup_workspace(self.workspace, self.backup)
        finally:
            lock.release()
        with self.database.write() as connection:
            connection.execute("INSERT INTO tasks(id,kind,idempotency_key,request_hash,created_at,updated_at) VALUES (?,'asset_prepare',? ,?, ?, ?)",
                               (str(uuid4()), str(uuid4()), 'a'*64, '2026-12-14T00:00:00Z', '2026-12-14T00:00:00Z'))
        with self.assertRaises(RuntimeError):
            backup_workspace(self.workspace, self.backup)
        with self.database.write() as connection:
            connection.execute("UPDATE tasks SET state='CANCELLED'")
        identity = self.workspace / 'tasks' / str(uuid4()) / 'attempts' / str(uuid4()) / 'identity.json'
        identity.parent.mkdir(parents=True)
        identity.write_text(json.dumps(asdict(observe())), encoding='utf-8')
        with self.assertRaises(RuntimeError):
            backup_workspace(self.workspace, self.backup)
        self.assertFalse(self.backup.exists())

    def test_unknown_schema_and_traversing_manifest_refused_without_overwrite(self):
        backup_workspace(self.workspace, self.backup)
        manifest = self.backup / 'manifest.json'
        values = json.loads(manifest.read_text(encoding='utf-8'))
        self.workspace.rename(self.root / 'preserved-original')
        values['files'][0]['path'] = '../escaped'
        manifest.write_text(json.dumps(values), encoding='utf-8')
        with self.assertRaises(ValueError):
            restore_workspace(self.workspace, self.backup)
        self.assertFalse(self.workspace.exists())
        other = self.root / 'unknown'
        database = Database(other)
        database.initialize()
        with closing(sqlite3.connect(database.path)) as connection:
            connection.execute('PRAGMA user_version=999')
        with self.assertRaises(SchemaVersionError):
            database.initialize()
        with closing(sqlite3.connect(database.path)) as connection:
            self.assertEqual(connection.execute('PRAGMA user_version').fetchone()[0], 999)


if __name__ == '__main__':
    unittest.main()
