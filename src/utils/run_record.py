"""Local experiment records shared by train, predict, evaluate and export."""
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import yaml
from .config import PROJECT_ROOT
from .atomic_files import atomic_bytes
from .local_paths import io_path


def _git(*args):
    result = subprocess.run(['git', *args], cwd=PROJECT_ROOT, capture_output=True,
                            text=True, encoding='utf-8', errors='replace')
    return result.stdout.strip() if result.returncode == 0 else None


def create_run(config, mode, command=None):
    """Allocate a new directory; never rewrite the input experiment YAML."""
    name = config['experiment']['name'] or config['model']['name']
    safe_name = ''.join(c if c.isalnum() or c in '-_' else '_' for c in name)
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S.%fZ}_{mode}_{safe_name}_{uuid4().hex[:8]}"
    run_dir = Path(config['experiment']['output_dir']) / run_id
    io_path(run_dir).mkdir(parents=True, exist_ok=False)
    for section, key, suffix in [('checkpoint','save_dir','checkpoints'),
                                 ('logging','log_dir','logs'),
                                 ('inference','output_dir','predictions'),
                                 ('evaluation','output_dir','evaluation'),
                                 ('export','output_dir','export')]:
        if config[section][key] is None:
            config[section][key] = str(run_dir / suffix)
    if config['wandb']['name'] is None:
        config['wandb']['name'] = run_id
    source = getattr(config, 'source', None)
    if source:
        atomic_bytes(run_dir/'input_config.yaml', config.input_bytes)
    else:
        atomic_bytes(run_dir/'input_config.yaml', yaml.safe_dump(getattr(config,'supplied',{}),
                allow_unicode=True, sort_keys=False).encode('utf-8'))
    atomic_bytes(run_dir/'resolved_config.yaml', yaml.safe_dump(dict(config),
                allow_unicode=True, sort_keys=False).encode('utf-8'))
    # Hash source/config files, including untracked files; no weights or datasets.
    paths = (_git('ls-files','-c','-o','--exclude-standard') or '').splitlines()
    hashes = {}
    for relative in sorted(set(paths)):
        path = PROJECT_ROOT / relative
        if path.suffix in {'.py','.yaml','.yml','.toml'} and path.is_file() and not path.is_relative_to(run_dir):
            if 'outputs' not in path.parts and '.venv' not in path.parts:
                hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = {'run_id':run_id, 'mode':mode, 'status':'created', 'source_config':source,
                'command':list(command if command is not None else sys.argv),
                'cli_overrides':getattr(config,'overrides',{}),
                'git':{'commit':_git('rev-parse','HEAD'),'branch':_git('branch','--show-current'),
                       'status':_git('status','--short'), 'source_sha256':hashes},
                'resume_checkpoint':config['checkpoint']['load_checkpoint']['path']}
    write_record(run_dir,'run.json',metadata)
    return run_dir


def write_record(run_dir, filename, value):
    atomic_bytes(Path(run_dir)/filename, json.dumps(value,ensure_ascii=False,indent=2,default=str).encode('utf-8'))


def finish_run(run_dir, error=None, *, outcome=None, stop=None):
    """Persist a local outcome; a cooperative stop is not ordinary completion.

    Legacy callers may finalize twice. A later no-argument completion cannot
    erase a cancellation or failure; a subsequent error still makes FAILED.
    Worker ack/result/exit evidence is owned by the Workbench adapter.
    """
    if outcome not in (None, 'completed', 'cancelled'):
        raise ValueError('Unsupported Run outcome')
    if outcome == 'cancelled' and (error is not None or not isinstance(stop, dict)):
        raise ValueError('Cancellation requires safe-point evidence and no error')
    path=Path(run_dir)/'run.json'
    record=json.loads(io_path(path).read_text(encoding='utf-8'))
    if error is not None or record.get('status') == 'failed':
        status = 'failed'
    elif outcome == 'cancelled' or record.get('status') == 'cancelled':
        status = 'cancelled'
    else:
        status = 'completed'
    record.update(status=status,
                  finished_at=datetime.now(timezone.utc).isoformat())
    if stop is not None:
        record['stop'] = stop
    if error is not None:
        record['error']=str(error)
    write_record(run_dir,'run.json',record)
