# Clip Labeler

Clip Labeler is an independent PySide6 application for clip annotation and dataset preparation.

It does not use the Girl Packer or NewAssetApp source trees at runtime.

## Manual environment setup

Phase 1 does not create or install a virtual environment.

```powershell
py -3.11 -m venv .venv_clip_labeler
.\.venv_clip_labeler\Scripts\python.exe -m pip install -r requirements\requirements-runtime.txt
.\.venv_clip_labeler\Scripts\python.exe -m pip install -r requirements\requirements-dev.txt
```

PyTorch CPU builds may require a separately approved wheel-index command. This project does not guess CUDA or download model files.

## Launch

```powershell
.\run_app.ps1
```

`run_clip_labeler.ps1` delegates to `run_app.ps1`. Both require `.venv_clip_labeler`; they never fall back to `.venv_girlpacker`.

## Independent data paths

All Clip Labeler persistent storage is resolved from the repository root,
independent of the current working directory and environment variables:

- Database: `data/clip_labeler.sqlite3`
- Settings: `config/settings.ini`
- Logs and temporary files: `logs/` and `temp/`
- Sample videos: `samples/`

Project-local storage is resolved from the installed Clip Labeler package root:

- `models/registry/`
- `models/yolo/checkpoints/` and `models/yolo/class_maps/`
- `models/action/checkpoints/` and `models/action/class_maps/`
- `models/action/candidates/` and model activation metadata
- `models/datasets/yolo_action_event/`
- `models/datasets/action_group_classifier/`

The two managed dataset task trees are independent, versioned storage owners.
Their manifests retain split, provenance, and class-map metadata. No dataset is
created or copied unless an explicit workflow requests it.

The project-local database was copied from the Clip Labeler-owned database in
the protected Girl Packer tree. The original remains unchanged; only the
project-local copy is used by this application. The runtime does not read
Girl Packer configuration or fall back to an external database.

## Model and data boundary

Phase 1 does not copy checkpoints, the production database, source videos, or datasets. The model registry points only to the Clip Labeler model root and reports missing assets clearly. Model, database, and dataset migration require separate approval.

## Diagnostic

```powershell
.\.venv_clip_labeler\Scripts\python.exe -m clip_labeler.diagnostics
```

The diagnostic is read-only and does not load models, create datasets, or clean
temporary directories. It reports the project-local database, settings, logs,
samples, temporary, and model roots.
