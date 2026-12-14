"""Test-only, loopback FastAPI with tiny synthetic CPU data and an owned workspace.

The sentinel stops only this server, after its owned tasks reach a terminal
state. It does not modify production settings or intercept API responses.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18765)
    args = parser.parse_args()
    directory = args.root.resolve()
    allowed = (ROOT / 'frontend/.local').resolve()
    if directory.parent != allowed or not directory.name.startswith(('p114-', 'p115-')):
        raise ValueError('Expected an owned frontend/.local/p114-* or p115-* directory')
    directory.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import pandas as pd
    import tifffile
    import yaml
    import uvicorn
    from workbench.app import AppSettings, create_app
    data = directory / '原始数据'
    data.mkdir()
    rows = []
    for index, split in enumerate(('train', 'train', 'val')):
        tifffile.imwrite(data / f'image{index}.tif', np.arange(1024, dtype=np.uint16).reshape(32, 32))
        tifffile.imwrite(data / f'label{index}.tif', (np.indices((32, 32))[0] > 16).astype(np.uint8))
        rows.append({'image_path': f'image{index}.tif', 'mask_path': f'label{index}.tif', 'split': split})
    csv = data / 'input.csv'
    pd.DataFrame(rows).to_csv(csv, index=False)
    config = {
        'device': 'cpu', 'seed': 31,
        'experiment': {'output_dir': str(directory / 'submitted-output')},
        'csv': {'csv_path': str(csv), 'data_root': str(data)},
        'model': {'architecture': 'unet', 'pretrained_model': None},
        'training': {'epochs': 1, 'batch_size': 2, 'num_workers': 0},
        'logging': {'level': 'WARNING', 'step_frequency': 1, 'epoch_frequency': 1},
        'checkpoint': {'enabled': False},
        'transform': {'target_size': [32, 32], 'enable_augmentation': False},
        'wandb': {'enabled': False}, 'inference': {'context_pad': 0},
    }
    (directory / 'input.yaml').write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
    settings = AppSettings(workspace=directory / '工作区 with spaces', port=args.port,
                           session_token=os.environ['CELL_INSIGHT_WORKBENCH_SESSION'],
                           development_origins=('http://127.0.0.1:5173',), enable_task_management=True)
    app = create_app(settings)
    class WireEvidence:
        def __init__(self, app):
            self.app = app
        async def __call__(self, scope, receive, send):
            if scope['type'] == 'websocket':
                # Deliberately excludes session/ticket values, including protocols.
                headers = scope.get('headers', [])
                record = {'client':scope.get('client'),'path':scope['path'],
                    'host':[v.decode('latin1') for k,v in headers if k.lower()==b'host'],
                    'origin':[v.decode('latin1') for k,v in headers if k.lower()==b'origin'],
                    'header_names':[k.decode('latin1') for k,v in headers],
                    'protocol_lengths':[len(p) for p in scope.get('subprotocols',[])]}
                with (directory / 'ws-boundary.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(record)+'\n')
            await self.app(scope, receive, send)
    app.add_middleware(WireEvidence)
    # Preserve the real response; surface hidden filesystem failures in test logs.
    original_save = app.state.configuration_service.save_preset
    def observed_save(*arguments, **keywords):
        try:
            return original_save(*arguments, **keywords)
        except OSError:
            import traceback
            traceback.print_exc()
            raise
    app.state.configuration_service.save_preset = observed_save
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=args.port, access_log=False,
        log_level='warning', proxy_headers=False, server_header=False, ws='websockets-sansio'))

    def shutdown_when_idle():
        while not (directory / 'shutdown').exists():
            time.sleep(.2)
        # Never abandon a detached Worker because a browser assertion failed.
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            actor = app.state.supervisor
            if actor.running:
                tasks = actor.call('list_tasks', limit=500, offset=0)
                active = [t for t in tasks if t.state.value not in {'COMPLETED', 'FAILED', 'CANCELLED', 'INTERRUPTED', 'CREATED'}]
                if active:
                    time.sleep(.5)
                    continue
                (directory / 'terminal-tasks.json').write_text(json.dumps(
                    [{'id': t.id, 'state': t.state.value} for t in tasks]), encoding='utf-8')
            server.should_exit = True
            return
        (directory / 'cleanup-incomplete.txt').write_text('Owned task is still active; server kept running for recovery.', encoding='utf-8')

    threading.Thread(target=shutdown_when_idle, daemon=True).start()
    server.run()


if __name__ == '__main__':
    main()
