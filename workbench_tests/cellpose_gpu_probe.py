"""Opt-in G5 acceptance using supplied Cellpose data and an installed release.

prepare writes a derived CSV/flows without changing source files. run performs
real bounded CUDA optimization, API restart, boundary stop, pin and two resumes.
Not collected by the unit suite. Outputs (including failures) stay under --root.
"""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
import traceback
from uuid import uuid4


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def prepare(args):
    import csv
    from collections import Counter
    import numpy as np
    import tifffile
    import torch
    import fastremap
    import yaml
    from src.models.cellpose.dynamics import masks_to_flows_gpu
    from tools.combine_mask_flows import combine_flow_and_mask
    from workbench.processes.locks import ResourceLock
    from uuid import UUID

    args.root.mkdir(parents=True, exist_ok=False)
    flows = args.root / 'flows'
    flows.mkdir()
    with args.csv.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert rows and all(row['split'] == 'train' for row in rows), 'This probe expects an all-train source; never rewrites splits'
    sources = {str(args.csv): sha256(args.csv), str(args.weights): sha256(args.weights)}
    weight = torch.load(args.weights, map_location='cpu', weights_only=True, mmap=True)
    from src.models.cellpose.vit_sam import Transformer
    with torch.device('meta'):
        net = Transformer(backbone='vit_l', ps=8, bsize=256)
    expected = net.state_dict()
    mismatch = {k: [list(v.shape), list(expected[k].shape)] for k, v in weight.items()
                if k in expected and v.shape != expected[k].shape}
    missing = sorted(set(expected) - set(weight))
    assert not mismatch and set(missing) <= {'diam_labels', 'diam_mean'}, (mismatch, missing)
    assert not (set(weight) - set(expected))
    weight_info = {'keys': len(weight), 'elements': sum(t.numel() for t in weight.values()),
                   'missing_nontrainable': missing, 'shape_mismatch': mismatch}
    del net, expected, weight
    gpu = str(UUID(str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')))
    inventory = []
    with ResourceLock('gpu:' + gpu):
        for index, row in enumerate(rows):
            for column in ('image_path', 'mask_path', 'nuc_channel_path', 'cellpose_pred_path', 'dino_pred_path'):
                suffix = row[column].replace('\\', '/').split('/gt/', 1)[1]
                path = (args.data_root / suffix).resolve()
                assert path.is_relative_to(args.data_root) and path.is_file(), path
                row[column] = str(path)
                sources[str(path)] = sha256(path)
            mask = tifffile.imread(row['mask_path'])
            image = tifffile.imread(row['image_path'])
            assert image.ndim == mask.ndim == 2 and image.shape == mask.shape
            # Renumber only an in-memory copy, matching tools/mask_to_flows.py.
            labels = fastremap.renumber(mask.astype(np.int32), in_place=True)[0]
            started = time.monotonic()
            flow = masks_to_flows_gpu(labels, device=torch.device('cuda:0'))
            combined = combine_flow_and_mask(flow.transpose(1, 2, 0), mask)
            assert combined.shape == (3, *mask.shape) and np.isfinite(combined).all()
            path = flows / f'{index:03d}-{Path(row["mask_path"]).stem}.npy'
            np.save(path, combined)
            row['flow_path'] = str(path)
            inventory.append({'source_row': index + 2, 'image': row['image_path'], 'shape': list(mask.shape),
                              'instances': int(len(np.unique(mask)) - (0 in mask)), 'flow': str(path),
                              'flow_sha256': sha256(path), 'seconds': time.monotonic() - started})
            print(f'prepared {index + 1}/{len(rows)}: {path.name}', flush=True)
    derived = args.root / 'gt_windows_flows.csv'
    with derived.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    config = {'device': 'cuda:0', 'seed': 31,
              'csv': {'csv_path': str(derived), 'data_root': str(args.data_root),
                      'label_type': 'flow', 'target_key': 'flow_path'},
              'pipeline': {'type': 'cellpose'},
              'model': {'net_type': 'vit_sam', 'backbone': 'vit_l', 'patch_size': 8, 'bsize': 256,
                        'pretrained_model': str(args.weights), 'use_bfloat16': True},
              'training': {'epochs': 50, 'batch_size': 1, 'epoch_samples': 1, 'num_workers': 1,
                           'persistent_workers': True, 'use_amp': False, 'use_bfloat16': True,
                           'lora': {'enabled': True, 'r': 4, 'lora_alpha': 8, 'bias': 'none',
                                    'target_modules': ['qkv', 'attn.proj', 'lin1', 'lin2'],
                                    'modules_to_save': None},
                           'optimizer': {'type': 'adam', 'lr': 0.00001}},
              'lr_scheduler': {'enabled': True, 'type': 'step', 'config': {'step_size': 10, 'max_epochs': 50}},
              'cache': {'enabled': False},
              'validation': {'validate_train': False, 'validate_val': False},
              'transform': {'target_size': [256, 256], 'enable_augmentation': False},
              'checkpoint': {'enabled': True, 'save_frequency': 999, 'save_best': False},
              'logging': {'level': 'INFO', 'step_frequency': 1, 'epoch_frequency': 1},
              'wandb': {'enabled': False}, 'inference': {'run_after_train': False}}
    (args.root / 'acceptance.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    assert all(sha256(path) == digest for path, digest in sources.items()), 'Source changed during preparation'
    save(args.root / 'inputs.json', {'source_hashes': sources, 'gpu_uuid': gpu, 'weight': weight_info,
         'rows': len(rows), 'unique_images': len({row['image_path'] for row in rows}),
         'cell_types': dict(Counter(row['cell_type'] for row in rows)),
         'sample_weights': sorted({row['sample_weight'] for row in rows}),
         'derived_csv_sha256': sha256(derived), 'samples': inventory,
         'precision': 'BF16 model and BF16 autocast; FP16 AMP off', 'lora': config['training']['lora']})


def run(args):
    import httpx
    import psutil
    import yaml
    from workbench.processes.identity import observe, observe_spawn, inspect, terminate_verified, ProcessIdentity
    from workbench.processes.locks import ResourceLock
    from workbench.worker_io import AttemptFiles
    from websockets.sync.client import connect

    report = args.root / 'report.json'
    assert not report.exists(), 'Use a fresh --root for each execution; preserve failure evidence'
    inputs = json.loads((args.root / 'inputs.json').read_text(encoding='utf-8'))
    config = yaml.safe_load((args.root / 'acceptance.yaml').read_text(encoding='utf-8'))
    assert all(sha256(path) == digest for path, digest in inputs['source_hashes'].items())
    assert sha256(config['csv']['csv_path']) == inputs['derived_csv_sha256']
    assert all(sha256(item['flow']) == item['flow_sha256'] for item in inputs['samples'])
    workspace = args.root / 'workspace'
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    token = secrets.token_urlsafe(32)
    environment = dict(os.environ, PYTHONPATH=str(args.install), CELL_INSIGHT_WORKBENCH_SESSION=token,
                       PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    command = [sys.executable, '-B', '-m', 'workbench', '--workspace', str(workspace),
               '--enable-task-management', '--serve-ui', '--port', str(port)]
    servers, workers, children = [], [], []
    evidence = {'passed': False, 'root': str(args.root), 'installed': str(args.install), 'python': sys.executable,
                'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'workspace': str(workspace)}
    client = httpx.Client(base_url=f'http://127.0.0.1:{port}/api/v1', timeout=180,
                          headers={'X-Workbench-Session': token})

    def api(route, body=None):
        response = client.get(route) if body is None else client.post(route, json=body, headers={'Idempotency-Key': str(uuid4())})
        if response.is_error:
            raise RuntimeError(f'{route}: {response.status_code} {response.text}')
        return response.json()

    def wait(fn, timeout=600):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            value = fn()
            if value:
                return value
            time.sleep(.4)
        raise TimeoutError('G5 probe timed out; evidence retained at ' + str(args.root))

    def start():
        with (args.root / f'api-{len(servers)}.log').open('wb') as log:
            process = subprocess.Popen(command, cwd=args.install, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
        identity = observe_spawn(process, sys.executable)
        servers.append((process, identity))
        def ready():
            if process.poll() is not None:
                raise RuntimeError('Installed API exited')
            try:
                return api('/health')['status'] == 'ready'
            except httpx.HTTPError:
                return False
        wait(ready, 45)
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

    def first_epoch(task):
        row = current(task)
        if row['state'] in {'FAILED', 'INTERRUPTED', 'CANCELLED'}:
            raise RuntimeError('Training failed before first epoch: ' + json.dumps(row))
        return api(f"/runs/{task['run_id']}/metrics?axis=epoch")['raw_count'] > 0

    def ws_replay(task):
        ticket = api('/ws/tickets', {})['ticket']
        with connect(f'ws://127.0.0.1:{port}/api/v1/ws/events', origin=f'http://127.0.0.1:{port}',
                     subprotocols=['cell-insight.v1', 'ticket.' + ticket], open_timeout=15) as ws:
            ws.send(json.dumps({'op': 'subscribe', 'task_ids': [task['id']], 'after_event_id': 0}))
            frames = []
            for _ in range(100):
                frame = json.loads(ws.recv(timeout=20))
                frames.append(frame)
                if 'metric.batch' in json.dumps(frame):
                    return frames
            raise AssertionError('No real training metric replayed over WebSocket')

    try:
        process, server_identity = start()
        schema = api('/configurations/schema?model_name=cellpose&mode=train')
        prepared = api('/training-inputs', {'configuration': {'model_name': 'cellpose', 'schema_hash': schema['schema_hash'], 'authored': config},
                                            'trusted_weight_paths': [str(args.weights)]})
        save(args.root / 'preflight.json', prepared)
        assert prepared['report']['passed'], prepared['report']
        task = api('/training-inputs/' + prepared['preparation_id'] + '/tasks', {})['task']
        evidence['parent'] = task
        save(report, evidence)
        submit(task)
        print('submitted real Cellpose CUDA parent ' + task['id'], flush=True)
        wait(lambda: first_epoch(task))
        row = current(task)
        files = AttemptFiles(workspace, row['id'], row['attempt_nonce'])
        identity_value = json.loads(files.path('identity.json').read_text())
        worker = ProcessIdentity(**{key: identity_value[key] for key in ('pid', 'process_create_time', 'executable')})
        workers.append(worker)
        children = [observe(c.pid) for c in psutil.Process(worker.pid).children(recursive=True)]
        assert children, 'Must observe an actual DataLoader child'
        evidence['ws_before_restart'] = ws_replay(task)
        size = files.path('events.jsonl').stat().st_size
        assert terminate_verified(server_identity)
        process.wait(timeout=10)
        wait(lambda: files.path('events.jsonl').stat().st_size > size, 60)
        assert inspect(worker).state == 'matched'
        lock = ResourceLock('gpu:' + inputs['gpu_uuid'])
        acquired = lock.acquire()
        if acquired:
            lock.release()
        assert not acquired
        wrong = replace(worker, process_create_time=str(int(worker.process_create_time) + 1))
        assert inspect(wrong).state == 'mismatch' and not terminate_verified(wrong)
        start()
        assert current(task)['attempt_nonce'] == files.attempt_nonce
        evidence['ws_after_restart'] = ws_replay(task)
        print('GPU Worker survived API restart, lock held, WebSocket replay verified', flush=True)
        request_id = str(uuid4())
        for attempt in range(30):
            try:
                api(f"/tasks/{task['id']}/stop", {'expected_version': current(task)['version'], 'request_id': request_id,
                                                 'mode': 'boundary', 'save_checkpoint': True})
                break
            except RuntimeError as error:
                if ': 409 ' not in str(error) or attempt == 29:
                    raise
        stopped = terminal(task)
        evidence['stopped'] = stopped
        assert stopped['state'] == 'CANCELLED' and stopped['stop_ack_at'], stopped
        assert all(inspect(item).state in {'exited', 'mismatch'} for item in [worker, *children])
        result = api(f"/runs/{task['run_id']}/results")
        evidence['parent_result'] = result
        assert result['execution_outcome'] == 'cancelled' and not result['status_disagreement']
        candidates = [item for item in api(f"/artifacts?run_id={task['run_id']}")['items'] if 'pin' in item['allowed_actions']]
        stopped_artifact = result['pipeline_record']['data']['stop']['checkpoint_artifact_id']
        source = next(item for item in candidates if item['id'] == stopped_artifact)
        evidence['selected_source'] = source
        pin_task = api(f"/artifacts/{source['id']}/pin", {})['task']
        submit(pin_task)
        assert terminal(pin_task)['state'] == 'COMPLETED'
        pin = next(item for item in api('/artifacts')['items'] if item['task_id'] == pin_task['id'])
        evidence.update(pin=pin, resumed=[])
        save(report, evidence)
        for mode in ('full', 'weights_only'):
            epochs = result['training_results']['data']['results']['epochs_trained'] + 1 if mode == 'full' else 1
            resumed = api(f"/runs/{task['run_id']}/resume", {'checkpoint_artifact_id': pin['id'], 'mode': mode,
                                                           'overrides': {'training.epochs': epochs}})
            new = resumed['task']
            submit(new)
            final = terminal(new)
            resumed_result = api(f"/runs/{new['run_id']}/results")
            evidence['resumed'].append({'mode': mode, 'task': final, 'result': resumed_result})
            save(report, evidence)
            assert final['state'] == 'COMPLETED' and not resumed_result['status_disagreement'], final
            print(mode + ' real CUDA resume COMPLETED', flush=True)
        evidence.update(execution_passed=True, worker=asdict(worker), dataloader_children=[asdict(c) for c in children],
                        tasks=api('/tasks')['items'])
        assert all(row['reserved_resource'] is None for row in evidence['tasks'])
        evidence['sources_unchanged'] = all(sha256(path) == digest for path, digest in inputs['source_hashes'].items())
        assert evidence['sources_unchanged']
    except BaseException:
        evidence['error'] = traceback.format_exc()
        raise
    finally:
        for process, identity in reversed(servers):
            if inspect(identity).state == 'matched':
                terminate_verified(identity)
            process.wait(timeout=15)
        for path in (workspace / 'tasks').glob('*/attempts/*/identity.json'):
            value = json.loads(path.read_text())
            identity = ProcessIdentity(**{key: value[key] for key in ('pid', 'process_create_time', 'executable')})
            if identity not in workers:
                workers.append(identity)
        for identity in workers:
            if inspect(identity).state == 'matched':
                terminate_verified(identity)
        wait(lambda: all(inspect(item).state in {'exited', 'mismatch'} for item in workers + children), 30)
        evidence['workers_after_cleanup'] = [{'identity': asdict(item), 'state': inspect(item).state} for item in workers + children]
        client.close()
        lock = ResourceLock('gpu:' + inputs['gpu_uuid'])
        acquired = lock.acquire()
        if acquired:
            lock.release()
        evidence['gpu_lock_released'] = acquired
        evidence['passed'] = bool(evidence.get('execution_passed') and acquired and evidence.get('sources_unchanged'))
        save(report, evidence)


def audit(args):
    """Read-only evidence cross-check after all real execution has finished."""
    import math
    import sqlite3
    import torch
    from safetensors.torch import load_file
    from src.training.checkpoint_bundle import verify_bundle
    from src.utils.local_paths import io_path
    report = json.loads((args.root / 'report.json').read_text(encoding='utf-8'))
    assert report['passed'], 'Execution must pass before acceptance audit'
    assert report['selected_source']['id'] == report['parent_result']['pipeline_record']['data']['stop']['checkpoint_artifact_id']
    workspace = Path(report['workspace'])
    evidence = {'passed': False, 'tasks': [], 'checkpoints': {}}
    connection = sqlite3.connect((workspace / 'workbench.sqlite3').as_uri() + '?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    try:
        assert connection.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert not connection.execute('PRAGMA foreign_key_check').fetchall()
        for task in connection.execute('SELECT * FROM tasks'):
            assert task['reserved_resource'] is None
            events_path = workspace / 'tasks' / task['id'] / 'attempts' / task['attempt_nonce'] / 'events.jsonl'
            events = [json.loads(line) for line in events_path.read_text(encoding='utf-8').splitlines()]
            assert [event['source_seq'] for event in events] == list(range(1, len(events) + 1))
            for event in events:
                stored = connection.execute('SELECT * FROM task_events WHERE producer_id=? AND source_seq=?',
                                             (event['task_id'] + ':' + event['attempt_nonce'], event['source_seq'])).fetchone()
                assert stored and stored['type'] == event['type'] and json.loads(stored['payload_json']) == event['payload']
            metrics = [metric for event in events if event['type'] == 'metric.batch' for metric in event['payload']['metrics']]
            stored_count = connection.execute('SELECT count(*) FROM metrics WHERE run_id=?', (task['run_id'],)).fetchone()[0]
            assert len(metrics) == stored_count
            assert all(metric['value_status'] != 'NONFINITE' for metric in metrics)
            loss = [m['value'] for m in metrics if m['name'] == 'loss' and m['axis'] == 'epoch' and m['split'] == 'train']
            if task['kind'] == 'train':
                assert loss and all(value is not None and math.isfinite(value) for value in loss)
            optimizer = [event['payload'] for event in events if event['type'] == 'task.progress'
                         and event['payload'].get('optimizer_updated')]
            evidence['tasks'].append({'id': task['id'], 'run_id': task['run_id'], 'state': task['state'],
                                      'source_events': len(events), 'metrics': len(metrics), 'loss': loss,
                                      'optimizer_updates': len(optimizer)})
        selected = {'parent': report['pin']}
        for resumed in report['resumed']:
            row = connection.execute("SELECT * FROM artifacts WHERE run_id=? AND kind='checkpoint' ORDER BY created_at DESC,id DESC LIMIT 1",
                                      (resumed['task']['run_id'],)).fetchone()
            selected[resumed['mode']] = dict(row)
        adapters = {}
        for name, artifact in selected.items():
            path = workspace / artifact['path']
            manifest = verify_bundle(path, expected_sha256=artifact['sha256'])
            checkpoint = torch.load(io_path(path.parent / manifest['entrypoint']), map_location='cpu', weights_only=True)
            state = checkpoint['additional_info']['training_state']
            optimizer_steps = sorted({int(item['step']) for item in checkpoint['optimizer_state_dict']['state'].values()})
            evidence['checkpoints'][name] = {'epoch': checkpoint['epoch'], 'global_step': state['global_step'],
                'optimizer_steps': optimizer_steps, 'scheduler_last_epoch': checkpoint['lr_scheduler_state_dict']['last_epoch'],
                'cuda_rng_count': len(state['cuda_rng']), 'manifest': str(path), 'sha256': artifact['sha256'],
                'adapter_path_length': len(str(path.parent / 'adapter' / 'adapter_model.safetensors'))}
            assert optimizer_steps and state['cuda_rng'] and checkpoint['use_lora']
            adapters[name] = load_file(str(io_path(path.parent / 'adapter' / 'adapter_model.safetensors')))
        parent, full, weights = (evidence['checkpoints'][key] for key in ('parent', 'full', 'weights_only'))
        assert full['epoch'] == parent['epoch'] + 1
        assert full['global_step'] == parent['global_step'] + 5
        assert full['optimizer_steps'] == [parent['global_step'] + 5]
        assert full['scheduler_last_epoch'] == parent['scheduler_last_epoch'] + 1
        assert weights['epoch'] == 0 and weights['global_step'] == 5 and weights['optimizer_steps'] == [5]
        assert weights['scheduler_last_epoch'] == 1
        for name in ('full', 'weights_only'):
            assert adapters[name].keys() == adapters['parent'].keys()
            changed = sum(not torch.equal(value, adapters['parent'][key]) for key, value in adapters[name].items())
            assert changed > 0
            evidence['checkpoints'][name]['changed_adapter_tensors'] = changed
        evidence.update(passed=True, sqlite_integrity='ok', foreign_key_errors=[])
    except BaseException:
        evidence['error'] = traceback.format_exc()
        raise
    finally:
        connection.close()
        save(args.root / 'postcheck.json', evidence)
    print('G5 read-only event/checkpoint audit PASS', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'audit'])
    for name in ('install', 'root', 'csv', 'data-root', 'weights'):
        parser.add_argument('--' + name, type=lambda s: Path(s).resolve(), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.install))
    import workbench
    assert Path(workbench.__file__).is_relative_to(args.install), workbench.__file__
    {'prepare': prepare, 'run': run, 'audit': audit}[args.mode](args)


if __name__ == '__main__':
    main()
