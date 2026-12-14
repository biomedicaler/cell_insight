"""Bounded P1-00 child/spawn/grandchild fixture. No project or ML imports."""
from pathlib import Path
import os
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windows_probe import atomic_json, launch
from windows_native import process_identity, in_job


def run(directory, nonce, role):
    directory = Path(directory)
    identity = {**process_identity(), "nonce": nonce, "role": role,
                "parent_pid": os.getppid(), "in_job": in_job()}
    atomic_json(directory / (role + ".identity.json"), identity)
    if role == "child":
        launch(Path(__file__), [directory, nonce, "grandchild"], directory, "grandchild")
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        time.sleep(0.1)


if __name__ == "__main__":
    run(*sys.argv[1:])
