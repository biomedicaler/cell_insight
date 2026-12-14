"""Opt-in installed-wheel Windows/CPU acceptance through the real CLI and TCP.

Uses fresh temporary data, never user data or CUDA. No source checkout import.
Run with the direct training Python and --install pointing to a fresh pip target.
"""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    installed = args.install.resolve()
    sys.path.insert(0, str(installed))
    import workbench
    assert Path(workbench.__file__).is_relative_to(installed), workbench.__file__
    from workbench.processes.identity import observe, observe_spawn, inspect, terminate_verified, ProcessIdentity
    from workbench.processes.locks import ResourceLock
    from workbench.worker_io import AttemptFiles
    import httpx
    import psutil
    import numpy as np
    import pandas as pd
    import tifffile
    root = Path(tempfile.mkdtemp(prefix='p117-installed-')).resolve()
    workspace = root / 'workspace'
    data = root / 'data'
    data.mkdir()
    rows = []
    for i, split in enumerate(('train', 'train', 'val')):
        tifffile.imwrite(data / f'image{i}.tif', np.arange(1024, dtype=np.uint16).reshape(32, 32))
        tifffile.imwrite(data / f'label{i}.tif', (np.indices((32, 32))[0] > 16).astype(np.uint8))
        rows.append({'image_path': f'image{i}.tif', 'mask_path': f'label{i}.tif', 'split': split})
    pd.DataFrame(rows).to_csv(data / 'input.csv', index=False)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    token = secrets.token_urlsafe(32)
    environment = dict(os.environ, PYTHONPATH=str(installed), CELL_INSIGHT_WORKBENCH_SESSION=token,
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONIOENCODING='utf-8')
    command = [sys.executable, '-B', '-m', 'workbench', '--workspace', str(workspace),
               '--enable-task-management', '--serve-ui', '--port', str(port)]
    servers, workers, evidence = [], [], {'root': str(root), 'installed': str(installed), 'python': sys.executable, 'passed': False}
    client = httpx.Client(base_url=f'http://127.0.0.1:{port}/api/v1', timeout=90,
                          headers={'X-Workbench-Session': token})

    def api(route, body=None):
        response = client.get(route) if body is None else client.post(route, json=body, headers={'Idempotency-Key': str(uuid4())})
        if response.is_error:
            raise RuntimeError(f'{route}: {response.status_code} {response.text}')
        return response.json()

    def wait(fn, timeout=180):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            value = fn()
            if value:
                return value
            time.sleep(.15)
        raise TimeoutError('Installed release probe timed out; evidence retained at ' + str(root))

    def start():
        with (root / f'api-{len(servers)}.log').open('wb') as log:
            process = subprocess.Popen(command, cwd=installed, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
        identity = observe_spawn(process, sys.executable)
        servers.append((process, identity))
        def ready():
            if process.poll() is not None:
                raise RuntimeError('Installed API exited; inspect API log at ' + str(root))
            try:
                return api('/health')['status'] == 'ready'
            except httpx.HTTPError:
                return False
        wait(ready, 30)
        return process, identity

    def current(task):
        return api('/tasks/' + task['id'])

    def terminal(task):
        def settled():
            row = current(task)
            return row if row['state'] in {'COMPLETED', 'CANCELLED', 'FAILED', 'INTERRUPTED'} and row['reserved_resource'] is None else None
        return wait(settled)

    def submit(task):
        return api(f"/tasks/{task['id']}/submit", {'expected_version': current(task)['version']})

    def stop(task, mode):
        request_id = str(uuid4())
        for _ in range(30):
            try:
                api(f"/tasks/{task['id']}/stop", {'expected_version': current(task)['version'],
                    'request_id': request_id, 'mode': mode, 'save_checkpoint': mode == 'boundary'})
                return terminal(task)
            except RuntimeError as error:
                if ': 409 ' not in str(error):
                    raise
        raise RuntimeError('Stop CAS did not settle')

    def identity(task):
        row = current(task)
        files = AttemptFiles(workspace, row['id'], row['attempt_nonce'])
        value = json.loads(files.path('identity.json').read_text())
        result = ProcessIdentity(**{key: value[key] for key in ('pid', 'process_create_time', 'executable')})
        workers.append(result)
        return result, files

    try:
        process, server_identity = start()
        assert httpx.get(f'http://127.0.0.1:{port}/training/new').status_code == 200
        with (root / 'duplicate.log').open('wb') as log:
            duplicate = subprocess.run(command[:-1] + [str(port + 1 if port < 65535 else port - 1)],
                cwd=installed, env=environment, stdout=log, stderr=log, timeout=30,
                creationflags=subprocess.CREATE_NO_WINDOW)
        assert duplicate.returncode != 0
        schema = api('/configurations/schema?model_name=unet&mode=train')
        config = {'device': 'cpu', 'seed': 31, 'csv': {'csv_path': str(data/'input.csv'), 'data_root': str(data)},
                  'model': {'architecture': 'unet', 'pretrained_model': None},
                  'training': {'epochs': 200, 'batch_size': 2, 'num_workers': 1, 'persistent_workers': True},
                  'lr_scheduler': {'config': {'max_epochs': 200}},
                  'logging': {'level': 'WARNING', 'step_frequency': 1, 'epoch_frequency': 1},
                  'checkpoint': {'enabled': True, 'save_frequency': 999, 'save_best': False},
                  'transform': {'target_size': [32, 32], 'enable_augmentation': False},
                  'wandb': {'enabled': False}, 'inference': {'run_after_train': False}}
        def create():
            prepared = api('/training-inputs', {'configuration': {'model_name': 'unet', 'schema_hash': schema['schema_hash'], 'authored': config}})
            assert prepared['report']['passed'], prepared
            return api('/training-inputs/' + prepared['preparation_id'] + '/tasks', {})['task']
        task, queued = create(), create()
        submit(task)
        wait(lambda: api(f"/runs/{task['run_id']}/metrics?axis=epoch")['raw_count'] > 0)
        worker, files = identity(task)
        children = [observe(child.pid) for child in psutil.Process(worker.pid).children(recursive=True)]
        assert children, 'Must observe actual DataLoader children'
        submit(queued)
        assert current(queued)['attempt_nonce'] is None
        size = files.path('events.jsonl').stat().st_size
        assert terminate_verified(server_identity)
        process.wait(timeout=10)
        wait(lambda: files.path('events.jsonl').stat().st_size > size, 20)
        assert inspect(worker).state == 'matched'
        lock = ResourceLock('cpu:heavy')
        acquired = lock.acquire()
        if acquired:
            lock.release()
        assert not acquired
        wrong = replace(worker, process_create_time=str(int(worker.process_create_time) + 1))
        assert inspect(wrong).state == 'mismatch' and not terminate_verified(wrong)
        start()
        assert current(task)['attempt_nonce'] == files.attempt_nonce
        assert inspect(worker).state == 'matched' and current(queued)['attempt_nonce'] is None
        api(f"/tasks/{queued['id']}/cancel", {'expected_version': current(queued)['version'], 'request_id': str(uuid4())})
        stopped = stop(task, 'boundary')
        assert stopped['state'] == 'CANCELLED' and stopped['stop_ack_at']
        assert all(inspect(item).state in {'exited', 'mismatch'} for item in [worker, *children])
        result = api(f"/runs/{task['run_id']}/results")
        artifacts = api(f"/artifacts?run_id={task['run_id']}")['items']
        source = next(item for item in artifacts if 'pin' in item['allowed_actions'])
        pin_task = api(f"/artifacts/{source['id']}/pin", {})['task']
        submit(pin_task)
        assert terminal(pin_task)['state'] == 'COMPLETED'
        pin = next(item for item in api('/artifacts')['items'] if item['task_id'] == pin_task['id'])
        resumed = []
        for mode in ('full', 'weights_only'):
            epochs = result['training_results']['data']['results']['epochs_trained'] + 1 if mode == 'full' else 1
            new = api(f"/runs/{task['run_id']}/resume", {'checkpoint_artifact_id': pin['id'],
                      'mode': mode, 'overrides': {'training.epochs': epochs}})['task']
            submit(new)
            final = terminal(new)
            assert final['state'] == 'COMPLETED', final
            assert not api(f"/runs/{new['run_id']}/results")['status_disagreement']
            resumed.append(final)
        forced = create()
        submit(forced)
        wait(lambda: api(f"/runs/{forced['run_id']}/metrics?axis=epoch")['raw_count'] > 0)
        forced_identity, _ = identity(forced)
        forced_children = [observe(child.pid) for child in psutil.Process(forced_identity.pid).children(recursive=True)]
        assert forced_children
        forced_result = stop(forced, 'force')
        assert forced_result['state'] == 'CANCELLED' and forced_result['stop_ack_at'] is None
        assert all(inspect(item).state in {'exited', 'mismatch'} for item in [forced_identity, *forced_children])
        evidence.update(execution_passed=True, duplicate_exit=duplicate.returncode, stopped=stopped, resumed=resumed,
                        forced=forced_result, worker=asdict(worker), dataloader_children=[asdict(c) for c in children],
                        forced_children=[asdict(c) for c in forced_children], tasks=api('/tasks')['items'])
    finally:
        # Test ownership only; API shutdown is never used as a request to cancel.
        for process, identity_value in reversed(servers):
            if inspect(identity_value).state == 'matched':
                terminate_verified(identity_value)
            process.wait(timeout=10)
        # Include any production attempt created before a failing assertion.
        for file in (workspace / 'tasks').glob('*/attempts/*/identity.json'):
            row = json.loads(file.read_text())
            candidate = ProcessIdentity(**{key: row[key] for key in ('pid', 'process_create_time', 'executable')})
            if candidate not in workers:
                workers.append(candidate)
        for worker in workers:
            if inspect(worker).state == 'matched':
                terminate_verified(worker)
        client.close()
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    if evidence.get('execution_passed'):
        def maintenance(*arguments):
            result = subprocess.run([sys.executable, '-B', '-m', 'workbench', *arguments], cwd=installed,
                env=environment, capture_output=True, text=True, encoding='utf-8', timeout=90,
                creationflags=subprocess.CREATE_NO_WINDOW)
            assert result.returncode == 0, result.stderr
            return json.loads(result.stdout)
        try:
            evidence['backup'] = maintenance('backup', '--workspace', str(workspace), '--destination', str(root / 'backup'))
            preserved = root / 'preserved-original'
            assert workspace.resolve().parent == root and preserved.parent == root and not preserved.exists()
            workspace.rename(preserved)
            evidence['restore'] = maintenance('restore', '--workspace', str(workspace), '--source', str(root / 'backup'))
            evidence['inspection'] = maintenance('inspect', '--workspace', str(workspace))
            client = httpx.Client(base_url=f'http://127.0.0.1:{port}/api/v1', timeout=90, headers={'X-Workbench-Session': token})
            process, server_identity = start()
            try:
                restored_tasks = api('/tasks')['items']
                assert {row['id'] for row in restored_tasks} == {row['id'] for row in evidence['tasks']}
                assert all(row['reserved_resource'] is None for row in restored_tasks)
                assert api(f"/runs/{task['run_id']}/results")['execution_outcome'] == 'cancelled'
                evidence['restored_query_passed'] = True
            finally:
                terminate_verified(server_identity)
                process.wait(timeout=10)
                client.close()
            evidence['workers_after_cleanup'] = [{'identity': asdict(worker), 'state': inspect(worker).state} for worker in workers]
            assert all(item['state'] in {'exited', 'mismatch'} for item in evidence['workers_after_cleanup'])
            evidence['passed'] = True
        finally:
            args.report.write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    print(json.dumps({'root': str(root), 'passed': evidence['passed']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
