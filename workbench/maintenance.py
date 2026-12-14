"""Explicit offline maintenance. No task launch, overwrite, relocation or deletion."""
from contextlib import contextmanager, closing
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
from uuid import uuid4

from .db import Database, DATABASE_FILENAME, SCHEMA_VERSION
from .paths import WorkspacePaths
from .worker_io import utc_now, _io_path

TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'INTERRUPTED'}
SIDECARS = {DATABASE_FILENAME + suffix for suffix in ('', '-wal', '-shm', '-journal')}


@contextmanager
def offline(paths):
    if os.name != 'nt':
        raise RuntimeError('Offline maintenance currently requires the validated Windows environment')
    from .processes.locks import SingletonLock
    lock = SingletonLock(paths)
    if not lock.acquire():
        raise RuntimeError('Workspace is owned by a running Supervisor; close the API first')
    try:
        yield
    finally:
        lock.release()


def _files(paths):
    # Check directories before descent; os.walk must not follow reparse points.
    # Start with the extended spelling even for a short root: descendants may
    # exceed MAX_PATH. Never silently omit an unreadable subtree from a backup.
    walk_root = '\\\\?\\' + str(paths.root) if os.name == 'nt' else paths.root
    def failed(error):
        raise error
    for directory, dirs, files in os.walk(walk_root, followlinks=False, onerror=failed):
        plain = str(directory)
        if plain.startswith('\\\\?\\'):
            plain = plain[4:]
        relative = Path(plain).relative_to(paths.root)
        for name in dirs:
            directory_path = paths.resolve(relative / name, for_write=True)
            metadata = _io_path(directory_path).lstat()
            if stat.S_ISLNK(metadata.st_mode) or getattr(metadata, 'st_file_attributes', 0) & 0x400:
                raise ValueError('Workspace directory is a reparse point')
        for name in files:
            item = relative / name
            file = paths.resolve(item, for_write=True)
            metadata = _io_path(file).lstat()
            if not stat.S_ISREG(metadata.st_mode) or getattr(metadata, 'st_file_attributes', 0) & 0x400:
                raise ValueError('Workspace contains a non-regular file')
            yield item.as_posix(), file


def _existing_file(paths, relative):
    # Validate the ordinary path, then perform long-path-aware existence IO.
    file = paths.resolve(relative, for_write=True)
    metadata = _io_path(file).lstat()
    if not stat.S_ISREG(metadata.st_mode) or getattr(metadata, 'st_file_attributes', 0) & 0x400:
        raise ValueError('Backup member must be a regular file')
    return file


def _idle(database):
    with database.read() as connection:
        rows = connection.execute('SELECT state,reserved_resource FROM tasks').fetchall()
        if any(row['state'] not in TERMINAL or row['reserved_resource'] is not None for row in rows):
            raise RuntimeError('Finish/cancel all tasks and reconcile resource release before maintenance')
        if connection.execute('PRAGMA integrity_check').fetchone()[0] != 'ok' or connection.execute('PRAGMA foreign_key_check').fetchone():
            raise ValueError('Database integrity or foreign keys failed')
    from .processes.identity import ProcessIdentity, inspect
    for relative, file in _files(database.workspace):
        if relative.startswith('tasks/') and relative.endswith('/identity.json'):
            with _io_path(file).open(encoding='utf-8') as stream:
                row = json.load(stream)
            identity = ProcessIdentity(**{key: row[key] for key in ('pid', 'process_create_time', 'executable')})
            if inspect(identity).state not in {'exited', 'mismatch'}:
                raise RuntimeError('A recorded Worker is still alive or its identity cannot be verified')


def _hash(file):
    digest = hashlib.sha256()
    with _io_path(file).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_workspace(workspace):
    database = Database(workspace)
    with database.read() as connection:
        counts = dict(connection.execute('SELECT state,count(*) FROM tasks GROUP BY state').fetchall())
        version = connection.execute('PRAGMA user_version').fetchone()[0]
    usage = shutil.disk_usage(database.workspace.root)
    return {'workspace': str(database.workspace.root), 'schema_version': version,
            'tasks': counts, 'disk_free_bytes': usage.free,
            'scope': 'database status only; external datasets and weights are not included in workspace backups'}


def backup_workspace(workspace, destination):
    database = Database(workspace)
    target = WorkspacePaths(destination)
    if target.root.is_relative_to(database.workspace.root) or database.workspace.root.is_relative_to(target.root):
        raise ValueError('Backup must be outside the workspace and its ancestor directories')
    if target.root.exists():
        raise FileExistsError('Backup destination must not exist')
    with offline(database.workspace):
        _idle(database)
        entries = [(relative, file) for relative, file in _files(database.workspace)
                   if relative not in SIDECARS and not relative.startswith('database_backups/')]
        required = sum(_io_path(file).stat().st_size for _, file in entries) + database.path.stat().st_size
        parent = target.root.parent
        while not parent.exists():
            parent = parent.parent
        if shutil.disk_usage(parent).free < required + 16 * 1024 * 1024:
            raise OSError('Insufficient free space for workspace backup')
        target.root.mkdir(parents=True, exist_ok=False)
        payload = WorkspacePaths(target.root / 'workspace')
        payload.root.mkdir()
        snapshot = payload.resolve(DATABASE_FILENAME, for_write=True)
        with database.read() as source, closing(sqlite3.connect(snapshot)) as copied:
            source.backup(copied)
            copied.execute('PRAGMA journal_mode=DELETE')
            if copied.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('Backup SQLite integrity check failed')
        for relative, file in entries:
            copied = payload.resolve(relative, for_write=True)
            _io_path(copied.parent).mkdir(parents=True, exist_ok=True)
            with _io_path(file).open('rb') as source, _io_path(copied).open('xb') as output:
                shutil.copyfileobj(source, output)
        files = [{'path': relative, 'bytes': _io_path(file).stat().st_size, 'sha256': _hash(file)}
                 for relative, file in _files(payload)]
        manifest = {'format_version': 1, 'schema_version': SCHEMA_VERSION, 'created_at': utc_now(),
                    'original_workspace': str(database.workspace.root), 'files': files,
                    'excluded': ['SQLite sidecars', 'database_backups/', 'external datasets/weights/output directories']}
        # Last publication is the complete-backup marker. Partial directories
        # are retained for diagnosis and cannot be restored.
        with (target.root / 'manifest.json').open('x', encoding='utf-8') as stream:
            json.dump(manifest, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        return {'backup': str(target.root), 'files': len(files), 'bytes': sum(item['bytes'] for item in files)}


def restore_workspace(workspace, source):
    target = workspace if isinstance(workspace, WorkspacePaths) else WorkspacePaths(workspace)
    backup = WorkspacePaths(source)
    if target.root.exists():
        raise FileExistsError('Restore never overwrites a workspace; preserve the old directory separately first')
    manifest_path = backup.resolve('manifest.json', must_exist=True, for_write=True)
    if manifest_path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError('Backup manifest is too large')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('format_version') != 1 or manifest.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Unsupported backup format or database version')
    if WorkspacePaths(manifest['original_workspace']).root != target.root:
        raise ValueError('Restore requires the original absolute workspace path; relocation is not supported')
    payload = WorkspacePaths(backup.root / 'workspace')
    entries = manifest['files']
    seen = set()
    for item in entries:
        relative = item['path']
        _existing_file(payload, relative)
        if relative in seen or (relative in SIDECARS and relative != DATABASE_FILENAME):
            raise ValueError('Duplicate or reserved backup member')
        seen.add(relative)
    if DATABASE_FILENAME not in seen or seen != {relative for relative, _ in _files(payload)}:
        raise ValueError('Backup manifest does not match its files')
    with offline(target):
        if target.root.exists():
            raise FileExistsError('Restore target appeared')
        staging = WorkspacePaths(target.root.parent / (target.root.name + '.restore-' + uuid4().hex[:8]))
        staging.root.mkdir(parents=True, exist_ok=False)
        for item in entries:
            original = _existing_file(payload, item['path'])
            copied = staging.resolve(item['path'], for_write=True)
            _io_path(copied.parent).mkdir(parents=True, exist_ok=True)
            with _io_path(original).open('rb') as src, _io_path(copied).open('xb') as dst:
                shutil.copyfileobj(src, dst)
            if _io_path(copied).stat().st_size != item['bytes'] or _hash(copied) != item['sha256']:
                raise ValueError('Backup file size/hash mismatch; incomplete restore retained without replacing target')
        database = Database(staging)
        # The standalone backup deliberately has DELETE journaling. Enable WAL
        # only on the restored copy, then apply the normal exact schema checks.
        with closing(sqlite3.connect(database.path)) as connection:
            Database._validate(connection)
            connection.execute('PRAGMA journal_mode=WAL')
        database.initialize()
        _idle(database)
        os.rename(staging.root, target.root)  # Windows refuses an existing target.
        return {'restored': str(target.root), 'files': len(entries), 'schema_version': SCHEMA_VERSION}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Explicit Windows workspace maintenance; no overwrite or relocation')
    parser.add_argument('action', choices=['inspect', 'backup', 'restore', 'migrate'])
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--source', type=Path)
    args = parser.parse_args(argv)
    try:
        paths = WorkspacePaths(args.workspace)
        if args.action == 'inspect':
            result = inspect_workspace(paths)
        elif args.action == 'backup':
            if args.destination is None:
                parser.error('backup requires --destination')
            result = backup_workspace(paths, args.destination)
        elif args.action == 'restore':
            if args.source is None:
                parser.error('restore requires --source')
            result = restore_workspace(paths, args.source)
        else:
            database = Database(paths)
            with offline(paths):
                if database.path.exists():
                    with closing(sqlite3.connect(database.path.as_uri() + '?mode=ro', uri=True)) as connection:
                        version = connection.execute('PRAGMA user_version').fetchone()[0]
                    if version == SCHEMA_VERSION:
                        _idle(database)
                elif paths.resolve('tasks').exists():
                    raise RuntimeError('Task evidence exists without its database; restore instead of initializing')
                database.initialize()
            result = inspect_workspace(paths)
    except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyError, TypeError) as error:
        parser.exit(2, f'Maintenance refused: {error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
