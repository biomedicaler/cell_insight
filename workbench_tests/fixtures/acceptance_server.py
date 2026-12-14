"""Real uvicorn lifespan with test-only fixed executor injection, loopback only.

No fixture route is added to the application. Durable faults are enabled only
by this standalone test process, never by production configuration or HTTP.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from dataclasses import asdict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workbench.app import AppSettings, create_app
from workbench.supervisor import Supervisor
from workbench.worker_io import AttemptFiles
from workbench.processes.identity import observe_spawn
from workbench.processes.windows import worker_creation_flags


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18765)
    parser.add_argument('--seconds', type=float, default=120)
    parser.add_argument('--mode', choices=['normal', 'result_before_exit', 'burst'], default='normal')
    parser.add_argument('--fault', choices=['after_reserve', 'after_spawn', 'after_running',
        'after_finalizing', 'stop_committed'])
    args = parser.parse_args()
    root = args.root.resolve()
    if root.parent != (ROOT / 'frontend/.local').resolve() or not root.name.startswith('p116-'):
        raise ValueError('Expected owned frontend/.local/p116-* directory')
    if not 1 <= args.seconds <= 3900:
        raise ValueError('Bounded load duration required')
    root.mkdir(parents=True, exist_ok=True)

    def launch(launch, workspace):
        files = AttemptFiles(workspace, launch.task_id, launch.attempt_nonce)
        with files.path('stdout.log').open('ab', buffering=0) as out, files.path('stderr.log').open('ab', buffering=0) as err:
            child = subprocess.Popen([sys.executable, '-B', '-u', str(Path(__file__).with_name('acceptance_worker.py')),
                str(workspace.root), launch.task_id, launch.attempt_nonce, str(args.seconds), args.mode],
                cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1'),
                stdin=subprocess.DEVNULL, stdout=out, stderr=err, shell=False, close_fds=True,
                creationflags=worker_creation_flags())
        identity = observe_spawn(child, launch.executable)
        with (root / 'spawned.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'task_id': launch.task_id, 'nonce': launch.attempt_nonce,
                                     'identity': asdict(identity)}) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        return child

    def crash(stage, task_id):
        if stage == args.fault:
            (root / 'fault.json').write_text(json.dumps({'stage': stage, 'task_id': task_id}), encoding='utf-8')
            os._exit(73)

    def factory(workspace):
        actor = Supervisor(workspace, launcher=launch, poll_interval=.05, fault_hook=crash,
                           preflight=lambda _: {'passed': True, 'fingerprint': 'a' * 64})
        if args.fault == 'stop_committed':
            original = actor.repository.request_stop
            def stopped(*a, **kw):
                result = original(*a, **kw)
                crash('stop_committed', result.id)
                return result
            actor.repository.request_stop = stopped
        return actor

    import uvicorn
    app = create_app(AppSettings(root / 'workspace', port=args.port,
        session_token=os.environ['CELL_INSIGHT_WORKBENCH_SESSION'], enable_task_management=True,
        development_origins=('http://127.0.0.1:5173',)), supervisor_factory=factory)
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=args.port, lifespan='on',
        proxy_headers=False, access_log=False, server_header=False, log_level='warning', ws='websockets-sansio'))
    def shutdown():
        while not (root / 'shutdown').exists():
            time.sleep(.1)
        server.should_exit = True
    threading.Thread(target=shutdown, daemon=True).start()
    # Evidence only; never used for lifecycle decisions or termination.
    import platform
    import psutil
    (root / 'environment.json').write_text(json.dumps({'platform': platform.platform(),
        'python': sys.version, 'executable': sys.executable, 'logical_cpus': psutil.cpu_count(),
        'physical_cpus': psutil.cpu_count(logical=False), 'ram_bytes': psutil.virtual_memory().total,
        'api_pid': os.getpid(), 'sample_interval_seconds': 10}), encoding='utf-8')
    finished = threading.Event()
    def sample_memory():
        process = psutil.Process()
        while not finished.is_set():
            workers = []
            registry = root / 'spawned.jsonl'
            if registry.exists():
                for line in registry.read_text(encoding='utf-8').splitlines():
                    item = json.loads(line)
                    from workbench.processes.identity import ProcessIdentity, inspect
                    identity = ProcessIdentity(**item['identity'])
                    if inspect(identity).state == 'matched':
                        try:
                            workers.append({'pid': identity.pid, 'rss': psutil.Process(identity.pid).memory_info().rss})
                        except psutil.NoSuchProcess:
                            pass
            with (root / 'memory.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'timestamp': time.time(), 'api_rss': process.memory_info().rss,
                                          'workers': workers}) + '\n')
            finished.wait(10)
    monitor = threading.Thread(target=sample_memory, daemon=True)
    monitor.start()
    try:
        server.run()
    finally:
        finished.set()
        monitor.join(timeout=2)


if __name__ == '__main__':
    main()
