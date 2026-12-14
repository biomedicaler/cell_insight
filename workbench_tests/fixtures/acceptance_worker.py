"""P1-16 bounded telemetry load; real Worker protocol, no training or CUDA."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workbench.worker import ExecutionResult, run_worker
from workbench.worker_io import AttemptFiles


def execute(context, seconds, *, interval=.1):
    directory = context.files.path('fixture_run')
    directory.mkdir()
    context.emit('run.bound', {'pipeline_run_id': 'acceptance-' + context.launch.run_id,
                               'run_dir': str(directory)})
    context.set_phase('training')
    # Exclusive marker detects accidental execution after API takeover.
    with context.files.path('fixture.executed').open('x', encoding='utf-8') as marker:
        marker.write(str(os.getpid()))
    started = time.monotonic()
    count = 0
    while time.monotonic() - started < seconds:
        request = context.poll_controls()
        if request:
            context.apply_stop(request)
        if context.files.path('fixture.release').exists():
            break
        count += 1
        context.emit('metric.batch', {'metrics': [
            {'series_key': 'train/loss/epoch', 'name': 'loss', 'split': 'train',
             'axis': 'epoch', 'aggregation': 'mean', 'axis_value': count,
             'epoch': count, 'global_step': count, 'value': 1 / (count + 1), 'value_status': 'VALID'},
            {'series_key': 'train/lr/epoch', 'name': 'lr', 'split': 'train',
             'axis': 'epoch', 'aggregation': 'last', 'axis_value': count,
             'epoch': count, 'global_step': count, 'value': .001, 'value_status': 'VALID'}]})
        print(f'P116 count={count} generated_ms={time.time_ns() // 1000000} ' + 'x' * 960, flush=True)
        time.sleep(interval)
    context.files.path('fixture.load.json').write_text(json.dumps({
        'count': count, 'elapsed_seconds': time.monotonic() - started}), encoding='utf-8')
    return ExecutionResult(pipeline_run_id='acceptance-' + context.launch.run_id,
                           run_dir=str(directory), completion_reason='bounded fake load completed')


if __name__ == '__main__':
    workspace, task_id, nonce, duration, mode = sys.argv[1:]
    seconds = float(duration)
    if not 1 <= seconds <= 3900 or mode not in {'normal', 'result_before_exit', 'burst'}:
        raise ValueError('Invalid bounded acceptance fixture')
    if mode == 'result_before_exit':
        original = AttemptFiles.write_result
        def delayed_exit(files, result):
            original(files, result)
            deadline = time.monotonic() + 25
            while not files.path('fixture.exit').exists() and time.monotonic() < deadline:
                time.sleep(.05)
        AttemptFiles.write_result = delayed_exit
    code = run_worker(workspace, task_id, nonce, executor=lambda c: execute(c, seconds, interval=.001 if mode == 'burst' else .1),
                      ready_timeout=20, heartbeat_interval=.2)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
