from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def application_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def resolve_executable(name: str, configured_path: str | None = None) -> str | None:
    if configured_path:
        candidate = Path(os.path.expandvars(configured_path)).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())
    bundled = application_root() / (name + (".exe" if os.name == "nt" else ""))
    if bundled.is_file():
        return str(bundled)
    return shutil.which(name) or (shutil.which(name + ".exe") if os.name == "nt" else None)


def executable_version(path: str, timeout: float = 5.0) -> str:
    try:
        result = subprocess.run(
            [path, "-version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Could not run media executable '{path}': {exc}") from exc
    output = result.stdout or result.stderr
    return output.splitlines()[0] if output else "Version information unavailable"
