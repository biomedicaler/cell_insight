"""Opt-in P1-16 CPU Cellpose-loop observer comparison using synthetic tiny model.

Not the user's Cellpose backbone/data/GPU acceptance. Subprocesses isolate RSS
and imports; alternate on/off ordering, warm up first, preserve actual outputs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))


def child(mode, epochs, output, profile=False, cpu=None):
    import hashlib
    import threading
    import psutil
    if cpu is not None:
        if cpu not in psutil.Process().cpu_affinity():
            raise ValueError('CPU is not available to this benchmark process')
        psutil.Process().cpu_affinity([cpu])
    import torch
    from test_execution_hooks import ExecutionHooksTests
    from workbench.contracts import LaunchFile, ResourceRequest
    from workbench.worker_io import AttemptFiles, EventWriter, config_digest, launch_digest, utc_now
    torch.set_num_threads(1)
    case = ExecutionHooksTests()
    case.setUp()
    try:
        case.execute(case.pipeline('cellpose', epochs=2))
        pipeline = case.pipeline('cellpose', epochs=epochs)
        writer = None
        if mode in {'on', 'uncached'}:
            if mode == 'uncached':
                # Diagnostic reproduction of the measured pre-fix behavior,
                # scoped to this child; no production configuration switch.
                from workbench import worker_io
                from pydantic import TypeAdapter
                from workbench.contracts import JSONObject
                class Uncached:
                    def validate_python(self, value):
                        return TypeAdapter(JSONObject).validate_python(value)
                worker_io._JSON_OBJECT = Uncached()
            files = AttemptFiles(case.root / 'events', str(uuid4()), str(uuid4()))
            submission = {'resolved_config': {'fixture': 'observer benchmark'}}
            values = dict(schema_version=1, task_id=files.task_id, run_id=str(uuid4()),
                attempt_nonce=files.attempt_nonce, kind='train', created_at=utc_now(),
                executable=str(Path(sys.executable).resolve()), cwd=str(ROOT), task_dir=str(files.directory),
                submission_path=str(files.path('submission.json')), resource=ResourceRequest().model_dump(mode='json'),
                config_digest=config_digest(submission['resolved_config']), launch_digest='0' * 64)
            values['launch_digest'] = launch_digest(values)
            launch = LaunchFile(**values)
            files.prepare(launch, submission)
            writer = EventWriter(files, launch)
        process = psutil.Process()
        baseline = process.memory_info().rss
        peak = [baseline]
        done = threading.Event()
        def sample():
            while not done.wait(.01):
                peak[0] = max(peak[0], process.memory_info().rss)
        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        before = time.perf_counter()
        profiler = None
        if profile:
            import cProfile
            profiler = cProfile.Profile()
            profiler.enable()
        try:
            case.execute(pipeline, writer.append if writer else None)
            if writer:
                writer.close()  # Includes durable final flush.
            elapsed = time.perf_counter() - before
        finally:
            if profiler is not None:
                profiler.disable()
                import pstats
                with output.with_suffix('.profile.txt').open('w', encoding='utf-8') as stream:
                    pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats('cumulative').print_stats(35)
            done.set()
            sampler.join()
            if writer:
                writer.close()
        digest = hashlib.sha256()
        for name, value in sorted(pipeline.model.state_dict().items()):
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        record = {'mode': mode, 'cpu_affinity': process.cpu_affinity(), 'epochs': epochs, 'training_samples': epochs * 5,
            'seconds': elapsed, 'samples_per_second': epochs * 5 / elapsed,
            'rss_baseline': baseline, 'rss_peak': peak[0], 'rss_delta': peak[0] - baseline,
            'events': writer.last_source_seq if writer else 0,
            'jsonl_bytes': files.path('events.jsonl').stat().st_size if writer else 0,
            'weights_sha256': digest.hexdigest()}
        output.write_text(json.dumps(record), encoding='utf-8')
    finally:
        case.doCleanups()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--child', choices=['on', 'off', 'uncached'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--repetitions', type=int, default=5)
    parser.add_argument('--profile', action='store_true', help='Diagnostic child only; timing includes profiler overhead')
    parser.add_argument('--cpu', type=int, help='Pin only each benchmark child to an available logical CPU')
    parser.add_argument('--include-uncached', action='store_true', help='Also reproduce pre-fix JSON schema compilation')
    args = parser.parse_args()
    if not 2 <= args.epochs <= 1000 or not 1 <= args.repetitions <= 10:
        parser.error('Benchmark must be bounded')
    if args.child:
        child(args.child, args.epochs, args.output, args.profile, args.cpu)
        return
    directory = ROOT / 'frontend/.local' / ('p116-observer-' + uuid4().hex[:8])
    directory.mkdir(parents=True)
    samples = []
    for repeat in range(args.repetitions):
        modes = ('off', 'on') if repeat % 2 == 0 else ('on', 'off')
        if args.include_uncached:
            import itertools
            modes = list(itertools.permutations(('off', 'on', 'uncached')))[repeat % 6]
        for mode in modes:
            output = directory / f'{repeat}-{mode}.json'
            with output.with_suffix('.log').open('wb') as log:
                command = [sys.executable, '-B', str(Path(__file__).resolve()), '--child', mode,
                    '--epochs', str(args.epochs), '--output', str(output)]
                if args.cpu is not None:
                    command += ['--cpu', str(args.cpu)]
                subprocess.run(command, cwd=ROOT, check=True,
                    timeout=180, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                    env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONIOENCODING='utf-8'),
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            samples.append({'repeat': repeat, **json.loads(output.read_text(encoding='utf-8'))})
    off = statistics.median(s['seconds'] for s in samples if s['mode'] == 'off')
    on = statistics.median(s['seconds'] for s in samples if s['mode'] == 'on')
    equal = len({s['weights_sha256'] for s in samples}) == 1
    report = {'scope': 'CPU CellposePipeline + 1x1 Conv2d synthetic fixture, not actual Cellpose backbone',
        'python': sys.version, 'samples': samples, 'median_off_seconds': off, 'median_on_seconds': on,
        'elapsed_overhead_percent': (on / off - 1) * 100, 'weights_equal': equal}
    if args.include_uncached:
        uncached = statistics.median(s['seconds'] for s in samples if s['mode'] == 'uncached')
        report.update(median_uncached_seconds=uncached, uncached_overhead_percent=(uncached / off - 1) * 100)
    (directory / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(str(directory), flush=True)
    if not equal:
        raise AssertionError('Observer changed deterministic model weights')


if __name__ == '__main__':
    main()
