"""Bounded CPU serialization only: kill between weight write and manifest commit."""
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    if root.parent != (ROOT / 'frontend/.local').resolve() or not root.name.startswith('p116-c-'):
        raise ValueError('Expected owned checkpoint acceptance directory')
    import torch
    from src.training.checkpoint_manager import CheckpointManager
    from src.training.checkpoint_bundle import file_info
    from src.utils.atomic_files import atomic_bytes
    def atomic_json(path, value):
        atomic_bytes(path, json.dumps(value).encode('utf-8'))
    torch.set_num_threads(1)
    manager = CheckpointManager({'save_dir': str(root / 'checkpoints'), 'max_checkpoints': 1})
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    alias = manager.save_checkpoint(model, optimizer, None, 0, {'loss': 1.}, True)
    atomic_json(root / 'before.json', {'alias': alias, 'alias_info': file_info(alias), 'commit': manager.last_commit})
    def before_manifest(directory, **kwargs):
        atomic_json(root / 'at_commit.json', {'directory': str(directory), 'version': kwargs['version']})
        time.sleep(40)
        raise TimeoutError('Kill fixture was not terminated at its bounded boundary')
    with patch('src.training.checkpoint_manager.commit_manifest', before_manifest):
        manager.save_checkpoint(model, optimizer, None, 1, {'loss': .5}, True)
