"""Fixed configuration source fingerprints; no Git, model or runtime probing."""
from __future__ import annotations

import hashlib
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILES = (
    "src/utils/config.py", "src/utils/config_spec.py", "src/utils/defaults.py",
    "workbench/configuration/schema.py", "workbench/configuration/ui_metadata.py",
    "workbench/configuration/resolution.py", "workbench/configuration/helper.py",
    "workbench/configuration/revision.py",
    "workbench/configuration/service.py", "workbench/configuration/presets.py",
    "workbench/configuration/diff.py", "workbench/api/configurations.py",
)


class RevisionChanged(RuntimeError):
    """Loaded configuration code and disk no longer share one revision."""


def source_revision():
    digest = hashlib.sha256()
    for relative in SOURCE_FILES:
        encoded = relative.encode("utf-8")
        content = (SOURCE_ROOT / relative).read_bytes()
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


# Captured before the resolver is imported by helper.py. Never silently update
# a live process's source identity after edits; start a fresh API/helper instead.
LOADED_REVISION = source_revision()


class RevisionGuard:
    def __init__(self):
        self._revision = LOADED_REVISION

    @property
    def revision(self):
        return self._revision

    def check(self):
        try:
            actual = source_revision()
        except OSError as error:
            raise RevisionChanged("Configuration source is unavailable; restart after restoring it") from error
        if actual != self._revision:
            raise RevisionChanged("Configuration source changed; restart the application")
        return self._revision
