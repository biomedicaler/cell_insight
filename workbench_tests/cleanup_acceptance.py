"""Reconcile an owned, bounded soak fixture after its API has exited.

Never launch a new Worker or kill a PID. Unknown/live processes fail cleanup.
The browser fixture publishes its private release marker before invoking this.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if root.parent != (ROOT / 'frontend/.local').resolve() or not root.name.startswith('p116-soak-'):
        raise ValueError('Expected owned soak evidence directory')
    from workbench.supervisor import Supervisor
    from workbench.processes.identity import ProcessIdentity, inspect
    from workbench.worker_io import AttemptFiles
    registry = root / 'spawned.jsonl'
    if registry.exists():
        for line in registry.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            files = AttemptFiles(root / 'workspace', row['task_id'], row['nonce'])
            files.path('fixture.release').write_text('owned fixture cleanup', encoding='utf-8')
    def no_new_worker(*args):
        raise RuntimeError('Cleanup may not launch a Worker')
    actor = Supervisor(root / 'workspace', launcher=no_new_worker)
    actor.start()
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            tasks = actor.call('list_tasks')
            if all(t.state.value in {'COMPLETED', 'FAILED', 'CANCELLED', 'INTERRUPTED'} and
                   t.reserved_resource is None for t in tasks):
                break
            time.sleep(.1)
        workers = []
        registry = root / 'spawned.jsonl'
        if registry.exists():
            for line in registry.read_text(encoding='utf-8').splitlines():
                row = json.loads(line)
                workers.append({**row, 'state': inspect(ProcessIdentity(**row['identity'])).state})
        complete = all(t.state.value in {'COMPLETED', 'FAILED', 'CANCELLED', 'INTERRUPTED'} and
                       t.reserved_resource is None for t in tasks) and all(w['state'] in {'exited', 'mismatch'} for w in workers)
        (root / 'cleanup.json').write_text(json.dumps({'complete': complete,
            'tasks': [t.model_dump(mode='json') for t in tasks], 'workers': workers}, indent=2), encoding='utf-8')
        if not complete:
            raise RuntimeError('Incomplete cleanup; exact evidence retained in cleanup.json')
    finally:
        actor.close()


if __name__ == '__main__':
    main()
