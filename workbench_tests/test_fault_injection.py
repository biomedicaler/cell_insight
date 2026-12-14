"""G5 real TCP/uvicorn process death at durable boundaries; no models imported."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
import unittest
from uuid import uuid4

import httpx

from workbench.worker_io import AttemptFiles, config_digest

ROOT = Path(__file__).resolve().parents[1]
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'INTERRUPTED'}
if os.name == 'nt':
    from workbench.processes.identity import ProcessIdentity, inspect, observe_spawn, terminate_verified


@unittest.skipUnless(os.name == 'nt', 'Real Windows lifecycle evidence required')
class ProcessFaultTests(unittest.TestCase):
    def setUp(self):
        # Intentionally retains the depth that exposed MAX_PATH control/ack IO.
        self.root = ROOT / 'frontend/.local' / ('p116-fault-' + uuid4().hex)
        self.root.mkdir(parents=True)
        with socket.socket() as candidate:
            candidate.bind(('127.0.0.1', 0))
            self.port = candidate.getsockname()[1]
        self.token = secrets.token_urlsafe(32)
        self.client = httpx.Client(base_url=f'http://127.0.0.1:{self.port}/api/v1',
            headers={'X-Workbench-Session': self.token}, timeout=5, trust_env=False)
        self.servers = []
        self.roots = {self.root}
        self.resource = {'requires_gpu': True, 'gpu_uuid': str(uuid4())}
        self.evidence = {'case': self.id(), 'observations': []}

    def wait(self, fn, timeout=25):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = fn()
            if value:
                return value
            time.sleep(.05)
        self.fail('Acceptance condition timed out; evidence: ' + str(self.root))

    def start(self, fault=None, seconds=120, mode='normal'):
        self.roots.add(self.root)
        (self.root / 'shutdown').unlink(missing_ok=True)
        args = [sys.executable, '-B', str(ROOT / 'workbench_tests/fixtures/acceptance_server.py'),
                '--root', str(self.root), '--port', str(self.port), '--seconds', str(seconds), '--mode', mode]
        if fault:
            args += ['--fault', fault]
        log = (self.root / f'server-{len(self.servers)}.log').open('ab', buffering=0)
        process = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            env=dict(os.environ, CELL_INSIGHT_WORKBENCH_SESSION=self.token, PYTHONIOENCODING='utf-8'),
            creationflags=subprocess.CREATE_NO_WINDOW, close_fds=True)
        log.close()
        identity = observe_spawn(process, sys.executable)
        self.servers.append((process, identity))
        def ready():
            if process.poll() is not None:
                self.fail('API exited before ready: ' + str(self.root))
            try:
                return self.client.get('/health').json().get('status') == 'ready'
            except httpx.HTTPError:
                return False
        self.wait(ready)
        return process, identity

    def api(self, route, body=None):
        response = self.client.get(route) if body is None else self.client.post(route, json=body,
            headers={'Idempotency-Key': str(uuid4())})
        self.assertIn(response.status_code, (200, 201, 202), response.text)
        return response.json()

    def create(self):
        config = {'fixture': 'process fault'}
        task = self.api('/tasks', {'model_name': 'fake', 'pipeline_type': 'fake',
            'input_config': config, 'resolved_config': config, 'config_digest': config_digest(config),
            'resource': self.resource})['task']
        try:
            self.api(f"/tasks/{task['id']}/submit", {'expected_version': task['version']})
        except httpx.HTTPError:
            pass  # Fault may happen after submit commits but before response delivery.
        return task

    def get(self, task):
        return self.api('/tasks/' + task['id'])

    def files(self, task):
        return self.root / 'workspace/tasks' / task['id'] / 'attempts' / task['attempt_nonce']

    def running(self, task):
        value = self.get(task)
        return value if value['state'] == 'RUNNING' and (self.files(value) / 'fixture.executed').exists() else None

    def finish(self, task):
        current = self.get(task)
        (self.files(current) / 'fixture.release').write_text('release', encoding='utf-8')
        def done():
            value = self.get(task)
            return value if value['state'] in TERMINAL and value['reserved_resource'] is None else None
        return self.wait(done)

    def spawns(self):
        file = self.root / 'spawned.jsonl'
        return [json.loads(line) for line in file.read_text(encoding='utf-8').splitlines()] if file.exists() else []

    def tearDown(self):
        for process, identity in reversed(self.servers):
            if inspect(identity).state == 'matched':
                (self.root / 'shutdown').write_text('stop', encoding='utf-8')
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    terminate_verified(identity)
            process.wait(timeout=8)
        cleanup = []
        owned = []
        for root in self.roots:
            file = root / 'spawned.jsonl'
            if file.exists():
                owned.extend(json.loads(line) for line in file.read_text(encoding='utf-8').splitlines())
        for spawn in owned:
            identity = ProcessIdentity(**spawn['identity'])
            before = inspect(identity).state
            if before == 'matched':
                terminate_verified(identity)
            after = inspect(identity).state
            cleanup.append({**spawn, 'before': before, 'after': after})
            self.assertIn(after, ('exited', 'mismatch'))
        self.client.close()
        self.evidence['cleanup'] = cleanup
        (self.root / 'evidence.json').write_text(json.dumps(self.evidence, indent=2), encoding='utf-8')

    def test_actual_lifespan_and_forced_api_restart_preserve_worker_and_queue(self):
        server, identity = self.start()
        first = self.create()
        first = self.wait(lambda: self.running(first))
        original = json.loads((self.files(first) / 'identity.json').read_text())
        second = self.create()
        for graceful in (True, False):
            if graceful:
                (self.root / 'shutdown').write_text('stop', encoding='utf-8')
                server.wait(timeout=10)
                self.assertEqual(server.returncode, 0)
            else:
                self.assertTrue(terminate_verified(identity))
                server.wait(timeout=5)
            worker = ProcessIdentity(original['pid'], original['process_create_time'], original['executable'])
            self.assertEqual(inspect(worker).state, 'matched')
            old_size = (self.files(first) / 'events.jsonl').stat().st_size
            self.wait(lambda: (self.files(first) / 'events.jsonl').stat().st_size > old_size)
            server, identity = self.start()
            restored = self.get(first)
            self.assertEqual(restored['attempt_nonce'], first['attempt_nonce'])
            self.assertEqual(json.loads((self.files(first) / 'identity.json').read_text()), original)
            waiting = self.get(second)
            self.assertEqual(waiting['state'], 'QUEUED')
            self.assertIsNone(waiting['attempt_nonce'])
            self.assertEqual(len(self.spawns()), 1)
            self.evidence['observations'].append({'graceful': graceful, 'worker': asdict(worker),
                'task': restored, 'queue': waiting})
        self.assertEqual(self.finish(first)['state'], 'COMPLETED')
        second = self.wait(lambda: self.running(second))
        self.assertEqual(self.finish(second)['state'], 'COMPLETED')
        self.assertEqual(len(self.spawns()), 2)

    def test_process_crashes_recover_each_durable_launch_boundary(self):
        original_root = self.root
        for index, stage in enumerate(('after_reserve', 'after_spawn', 'after_running', 'after_finalizing')):
            with self.subTest(stage=stage):
                self.root = original_root.with_name(original_root.name + '-' + str(index))
                self.root.mkdir()
                process, _ = self.start(stage, seconds=1 if stage == 'after_finalizing' else 120)
                task = self.create()
                process.wait(timeout=20)
                self.assertEqual(process.returncode, 73)
                self.start(seconds=1)
                current = self.get(task)
                if current['state'] not in TERMINAL:
                    current = self.wait(lambda: self.get(task) if self.get(task)['attempt_nonce'] else None)
                    current = self.finish(current)
                self.assertEqual(current['state'], 'COMPLETED')
                self.assertEqual(len(self.spawns()), 1)
                self.evidence['observations'].append({'stage': stage, 'task': current, 'spawns': self.spawns()})
                (self.root / 'shutdown').write_text('stop', encoding='utf-8')
                self.servers[-1][0].wait(timeout=8)
        # Preserve all identities for cleanup even if a later assertion fails.

    def test_stop_committed_before_control_is_replayed_after_real_process_crash(self):
        process, _ = self.start('stop_committed')
        task = self.create()
        task = self.wait(lambda: self.running(task))
        request = {'expected_version': task['version'], 'request_id': str(uuid4()),
                   'mode': 'boundary', 'save_checkpoint': False}
        self.assertGreaterEqual(len(str(self.files(task) / 'control' / (request['request_id'] + '.json'))), 260)
        try:
            self.api(f"/tasks/{task['id']}/stop", request)
        except httpx.HTTPError:
            pass
        process.wait(timeout=10)
        self.assertEqual(process.returncode, 73)
        protocol = AttemptFiles(self.root / 'workspace', task['id'], task['attempt_nonce'])
        # Ordinary Path.exists can falsely report absence beyond MAX_PATH.
        # Use the validated protocol reader for both absence and replay.
        self.assertNotIn(request['request_id'], [item.request_id for item in protocol.read_controls()])
        self.start()
        final = self.wait(lambda: self.get(task) if self.get(task)['state'] in TERMINAL else None)
        self.assertEqual(final['state'], 'CANCELLED')
        self.assertEqual(final['stop_request_id'], request['request_id'])
        self.assertIsNotNone(final['stop_ack_at'])
        self.assertIn(request['request_id'], [item.request_id for item in protocol.read_controls()])
        self.assertEqual(len(self.spawns()), 1)
        self.evidence['observations'].append(final)

    def test_result_on_disk_does_not_release_live_worker_reservation(self):
        self.start(seconds=1, mode='result_before_exit')
        task = self.create()
        task = self.wait(lambda: self.running(task))
        files = self.files(task)
        self.wait(lambda: (files / 'result.json').exists())
        second = self.create()
        time.sleep(.3)
        current = self.get(task)
        self.assertNotIn(current['state'], TERMINAL)
        self.assertIsNotNone(current['reserved_resource'])
        self.assertIsNone(self.get(second)['attempt_nonce'])
        (files / 'fixture.exit').write_text('exit', encoding='utf-8')
        self.wait(lambda: self.get(task)['state'] == 'COMPLETED')
        second = self.wait(lambda: self.running(second))
        (self.files(second) / 'fixture.exit').write_text('exit', encoding='utf-8')
        self.assertEqual(self.finish(second)['state'], 'COMPLETED')
        self.evidence['observations'].append(current)

    def test_real_slow_socket_does_not_block_local_worker_events(self):
        from websockets.sync.client import connect
        self.start(seconds=20, mode='burst')
        task = self.create()
        task = self.wait(lambda: self.running(task))
        files = self.files(task)
        ticket = self.api('/ws/tickets', {})['ticket']
        with connect(f'ws://127.0.0.1:{self.port}/api/v1/ws/events',
                origin=f'http://127.0.0.1:{self.port}',
                subprotocols=['cell-insight.v1', 'ticket.' + ticket],
                max_queue=1, close_timeout=1, proxy=None) as stream:
            stream.send(json.dumps({'op': 'subscribe', 'task_ids': [task['id']], 'after_event_id': 0}))
            self.assertEqual(json.loads(stream.recv(timeout=5))['type'], 'snapshot')
            # Stop consuming frames. The real socket reader's one-frame queue
            # fills, while Worker writes only to its local JSONL and log files.
            before = files.joinpath('events.jsonl').stat().st_size
            time.sleep(6)
            after = files.joinpath('events.jsonl').stat().st_size
            self.assertGreater(after - before, 256 * 1024)
            self.assertEqual(self.get(task)['state'], 'RUNNING')
            self.evidence['observations'].append({'paused_seconds': 6, 'jsonl_growth_bytes': after - before,
                'client_max_queue': 1, 'transport': 'real TCP websocket', 'server_close_code': stream.close_code})
        self.assertEqual(self.finish(task)['state'], 'COMPLETED')


@unittest.skipUnless(os.name == 'nt', 'Requires real process termination')
class CheckpointProcessFaultTests(unittest.TestCase):
    def test_kill_after_weights_before_manifest_keeps_previous_checkpoint_loadable(self):
        root = ROOT / 'frontend/.local' / ('p116-c-' + uuid4().hex[:8])
        root.mkdir(parents=True)
        with (root / 'child.log').open('wb') as log:
            process = subprocess.Popen([sys.executable, '-B', str(ROOT / 'workbench_tests/fixtures/checkpoint_crash.py'),
                str(root)], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONIOENCODING='utf-8'),
                creationflags=subprocess.CREATE_NO_WINDOW, close_fds=True)
        identity = observe_spawn(process, sys.executable)
        try:
            deadline = time.monotonic() + 35
            while not (root / 'at_commit.json').exists() and time.monotonic() < deadline:
                self.assertIsNone(process.poll(), (root / 'child.log').read_text(encoding='utf-8', errors='replace')[-2000:])
                time.sleep(.05)
            self.assertTrue((root / 'at_commit.json').exists())
            before = json.loads((root / 'before.json').read_text(encoding='utf-8'))
            partial = json.loads((root / 'at_commit.json').read_text(encoding='utf-8'))
            self.assertTrue(terminate_verified(identity))
            process.wait(timeout=5)
            import torch
            from src.training.checkpoint_bundle import file_info, verify_bundle
            from src.utils.local_paths import io_path
            self.assertEqual(file_info(before['alias']), before['alias_info'])
            verify_bundle(before['commit']['manifest_path'])
            self.assertEqual(torch.load(before['alias'], weights_only=True)['epoch'], 0)
            self.assertFalse(io_path(Path(partial['directory']) / 'manifest.json').exists())
            manifests = list((root / 'checkpoints/checkpoint_versions').glob('*/manifest.json'))
            self.assertEqual(len(manifests), 1)
            (root / 'evidence.json').write_text(json.dumps({'identity': asdict(identity),
                'process_state': inspect(identity).state, 'before': before, 'partial': partial,
                'committed_manifests': len(manifests), 'loaded_epoch': 0}, indent=2), encoding='utf-8')
        finally:
            if inspect(identity).state == 'matched':
                terminate_verified(identity)
            process.wait(timeout=5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
