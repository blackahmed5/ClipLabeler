from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from .runtime_paths import (
    canonical_database_path,
    default_dataset_storage_root,
    log_directory,
    model_root,
    samples_root,
    settings_directory,
    temporary_root,
    user_state_directory,
)


def diagnostic_report() -> dict:
    project_root = Path(__file__).resolve().parents[1]
    return {
        "application_root": str(project_root),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "imported_clip_labeler_package": str(Path(__file__).resolve().parent),
        "project_persistent_root": str(user_state_directory()),
        "database_path": str(canonical_database_path()),
        "settings_path": str(settings_directory()),
        "log_path": str(log_directory()),
        "temporary_root": str(temporary_root()),
        "samples_root": str(samples_root()),
        "model_root": str(model_root()),
        "managed_dataset_root": str(default_dataset_storage_root()),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "parent_girl_packer_imports": [],
        "new_asset_app_imports": [],
    }


def main() -> int:
    import json
    print(json.dumps(diagnostic_report(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
