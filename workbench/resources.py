"""Cached, bounded read-only observations. Never creates a CUDA context."""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import os
import shutil
import subprocess
import threading
import time
from .worker_io import utc_now


def collect(workspace):
    from .environment_probe import memory_available
    result = {'sampled_at': utc_now(), 'ram_available_bytes': None, 'disk_free_bytes': None,
              'gpus': [], 'gpu_status': 'unavailable', 'errors': []}
    try:
        result['ram_available_bytes'] = memory_available()
        result['disk_free_bytes'] = shutil.disk_usage(workspace).free
    except (OSError, AttributeError):
        result['errors'].append('HOST_RESOURCE_UNAVAILABLE')
    executable = shutil.which('nvidia-smi')
    if executable:
        try:
            observed = subprocess.run([executable, '--query-gpu=uuid,name,memory.used,memory.total,utilization.gpu',
                '--format=csv,noheader,nounits'], capture_output=True, timeout=2, shell=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            if observed.returncode or len(observed.stdout) > 65536:
                raise ValueError()
            def number(value):
                try:
                    value = int(value.strip())
                    return value if value >= 0 else None
                except ValueError:
                    return None
            for row in list(csv.reader(io.StringIO(observed.stdout.decode('utf-8', errors='replace'))))[:16]:
                if len(row) != 5:
                    raise ValueError()
                result['gpus'].append(dict(zip(('uuid','name','memory_used_mib','memory_total_mib','utilization_percent'),
                    [row[0].strip(), row[1].strip(), *[number(v) for v in row[2:]]])))
            result['gpu_status'] = 'observed'
        except (ValueError, OSError, subprocess.SubprocessError):
            result['errors'].append('GPU_OBSERVATION_UNAVAILABLE')
    return result


class ResourceService:
    def __init__(self, database, gate=None, collector=collect):
        self.database, self.gate, self.collector = database, gate, collector
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='resource-observer')
        self.lock = threading.Lock()
        self.pending, self.cached, self.checked = None, None, 0

    def get(self):
        if self.gate:
            self.gate()
        with self.lock:
            if self.pending is not None and self.pending.done():
                try:
                    self.cached = self.pending.result()
                except Exception:
                    self.cached = {'sampled_at': utc_now(), 'gpus': [], 'gpu_status': 'unavailable',
                        'ram_available_bytes': None, 'disk_free_bytes': None, 'errors': ['RESOURCE_OBSERVATION_FAILED']}
                self.pending, self.checked = None, time.monotonic()
            if self.pending is None and time.monotonic() - self.checked >= 2:
                self.pending = self.pool.submit(self.collector, self.database.workspace.root)
            value = dict(self.cached or {'sampled_at': None, 'gpus': [], 'gpu_status': 'unknown',
                'ram_available_bytes': None, 'disk_free_bytes': None, 'errors': []})
            value['refreshing'] = self.pending is not None
        with self.database.read() as connection:
            value['reservations'] = [dict(row) for row in connection.execute(
                'SELECT id AS task_id,state,health,reserved_resource FROM tasks WHERE reserved_resource IS NOT NULL')]
        return value

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
