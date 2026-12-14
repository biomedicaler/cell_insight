"""Versioned execution preferences. Only future prepared inputs use new values."""
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Annotated

from pydantic import Field, StrictInt, StrictStr
from .contracts import Contract
from .input_files import local_path
from .repository import VersionConflict
from .worker_io import utc_now


class RuntimePolicy(Contract):
    python_executable: StrictStr = str(Path(sys.executable).resolve())
    allowed_input_roots: Annotated[list[StrictStr], Field(max_length=32)] = Field(default_factory=list)
    preflight_timeout_seconds: Annotated[StrictInt, Field(ge=1, le=30)] = 20
    max_manifest_rows: Annotated[StrictInt, Field(ge=1, le=10000)] = 10000


class SettingsUpdate(Contract):
    expected_version: Annotated[StrictInt, Field(ge=0)]
    values: RuntimePolicy


def checked_policy(policy):
    value = RuntimePolicy.model_validate(policy).model_dump()
    python = local_path(value['python_executable'])
    if not python.is_file() or python.name.lower() not in {'python.exe', 'python', 'python3'}:
        raise ValueError('Select an existing local Python executable')
    roots = [local_path(root) for root in value['allowed_input_roots']]
    if any(not root.is_dir() for root in roots):
        raise ValueError('Allowed input roots must be existing local directories')
    # Explicitly selected local interpreter, fixed probe; no shell or user code.
    probe = subprocess.run([str(python), '-I', '-B', '-c',
        'import sys,json;print(json.dumps(list(sys.version_info[:2])))'], capture_output=True,
        timeout=5, shell=False, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    if probe.returncode or len(probe.stdout) > 1024 or json.loads(probe.stdout) < [3, 10]:
        raise ValueError('Python 3.10 or newer is required; packages are checked at preflight')
    value.update(python_executable=str(python), allowed_input_roots=list(dict.fromkeys(map(str, roots))))
    return value


def read_settings(database):
    with database.read() as connection:
        row = connection.execute("SELECT * FROM settings WHERE key='execution'").fetchone()
    return {'version': row['version'] if row else 0,
            'values': RuntimePolicy.model_validate(json.loads(row['value_json']) if row else {}).model_dump(),
            'updated_at': row['updated_at'] if row else None}


def write_settings(database, expected_version, values):
    # Invoked on the Supervisor actor; validation/probing already finished.
    values = RuntimePolicy.model_validate(values).model_dump()
    with database.write() as connection:
        row = connection.execute("SELECT version FROM settings WHERE key='execution'").fetchone()
        version = row[0] if row else 0
        if version != expected_version:
            raise VersionConflict('Settings changed; reload before saving')
        now = utc_now()
        connection.execute("INSERT INTO settings(key,value_json,version,updated_at) VALUES('execution',?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json,version=excluded.version,updated_at=excluded.updated_at",
            (json.dumps(values, ensure_ascii=False, allow_nan=False), version+1, now))
    return read_settings(database)


class SettingsService:
    def __init__(self, database, supervisor, gate=None):
        self.database, self.supervisor, self.gate = database, supervisor, gate

    def snapshot(self):
        if self.gate:
            self.gate()
        return read_settings(self.database)

    def get(self):
        return {**self.snapshot(), 'schema': RuntimePolicy.model_json_schema(),
                'scope': 'future_preparations_only', 'control_python': str(Path(sys.executable).resolve())}

    def update(self, request):
        self.snapshot()
        request = SettingsUpdate.model_validate(request)
        value = checked_policy(request.values)
        return self.supervisor.call('update_settings', expected_version=request.expected_version, values=value)


def require_input_root(value, roots, base=None):
    path = local_path(value, base)
    if roots and not any(path.is_relative_to(local_path(root)) for root in roots):
        raise ValueError('Input path is outside allowed roots')
    return path
