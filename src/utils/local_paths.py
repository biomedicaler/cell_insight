"""Internal Win32 long-path spelling, after caller-owned path validation.

Never use this helper to authorize user paths; WorkspacePaths/local_path keep
their existing UNC/device/junction policy. Serialized paths stay ordinary.
"""
import os
from pathlib import Path


def plain_path(path):
    value = str(path)
    if os.name == "nt" and value.startswith("\\\\?\\") and len(value) > 6 and value[5:7] == ":\\":
        value = value[4:]
    return Path(value)


def io_path(path):
    path = Path(path)
    value = str(path)
    if os.name == "nt" and not value.startswith("\\\\"):
        value = str(path.absolute())
        if len(value) >= 240:
            return Path("\\\\?\\" + value)
    return path
