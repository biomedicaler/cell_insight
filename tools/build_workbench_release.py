"""Build a wheel from an allowlisted staging tree and a freshly built UI.

Run after `pnpm build` in frontend. No dependency installation or network access.
Runtime workspaces, tests, source maps, secrets and model weights are excluded.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'dist')
    args = parser.parse_args(argv)
    ui = ROOT / 'frontend/dist'
    if not (ui / 'index.html').is_file():
        parser.error('Run frontend pnpm build first; frontend/dist/index.html is missing')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cellinsight-wheel-') as temporary:
        stage = Path(temporary)
        for name in ('setup.py', 'README.md', 'train_models.py', 'predict.py', 'evaluate.py'):
            shutil.copy2(ROOT / name, stage / name)
        # Only runtime Python packages and explicitly required package metadata.
        for package in ('src', 'tools', 'workbench'):
            for source in (ROOT / package).rglob('*.py'):
                relative = source.relative_to(ROOT)
                destination = stage / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
        for relative in ('src/models/cellpose/config.yaml', 'src/models/unet/config.yaml',
                         'workbench/migrations/001_phase1.sql'):
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, destination)
        static = stage / 'workbench/static'
        static.mkdir()
        shutil.copy2(ui / 'index.html', static / 'index.html')
        assets = static / 'assets'
        assets.mkdir()
        for source in (ui / 'assets').iterdir():
            if not source.is_file() or source.suffix not in {'.js', '.css', '.svg', '.png', '.ico', '.woff', '.woff2'}:
                raise ValueError(f'Unexpected built asset: {source.name}')
            shutil.copy2(source, assets / source.name)
        wheels = stage / 'wheels'
        subprocess.run([sys.executable, '-m', 'pip', 'wheel', str(stage), '--no-deps',
                        '--no-build-isolation', '--no-index', '--wheel-dir', str(wheels)], check=True,
                       env=dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK='1'))
        wheel, = wheels.glob('*.whl')
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
            required = {'workbench/static/index.html', 'workbench/migrations/001_phase1.sql',
                        'src/models/cellpose/config.yaml', 'src/models/unet/config.yaml',
                        'src/utils/config_spec.py', 'workbench/configuration/ui_metadata.py',
                        'tools/validate_dataset.py'}
            if not required <= set(names) or any(name.startswith(('tests/', 'workbench_tests/')) for name in names):
                raise ValueError('Release package content check failed')
        destination = output / wheel.name
        with wheel.open('rb') as source, destination.open('xb') as target:
            shutil.copyfileobj(source, target)
        report = {'wheel': wheel.name, 'sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
                  'files': names, 'scope': 'local candidate; actual Cellpose GPU acceptance deferred'}
        with (output / (wheel.name + '.json')).open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
        print(destination)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
