# Phase 1.1 — Interpreter and Dependency Verification

Date: 2026-11-30

## Result

**PASS:** Clip Labeler runs from its dedicated environment and its application
modules import from the standalone project. No dependency on the Girl Packer
virtual environment was found.

## Interpreter

| Fact | Verified value |
|---|---|
| Python executable | `F:\My Tools\New folder\ClipLabeler\.venv_clip_labeler\Scripts\python.exe` |
| Python version | 3.11.9 |
| `sys.prefix` | `F:\My Tools\New folder\ClipLabeler\.venv_clip_labeler` |
| `sys.base_prefix` | `C:\Users\asker\AppData\Local\Programs\Python\Python311` |
| Application package | `F:\My Tools\New folder\ClipLabeler\clip_labeler` |
| Old environment on `sys.path` | No `.venv_girlpacker` entry |

The base prefix supplies the global Python standard library. The only
third-party site-packages path on `sys.path` is the dedicated Clip Labeler
environment.

## Installed dependencies

`pip check` returned `No broken requirements found`.

| Requirement | Installed version | Role |
|---|---:|---|
| PySide6 | 6.6.1 | GUI |
| opencv-python | 4.8.1.78 | Video/image processing and inference |
| numpy | 1.24.3 | Image/model operations |
| Pillow | 10.0.1 | Image handling |
| PyYAML | 6.0.1 | Configuration and dataset metadata |
| torch | 2.0.1 | CNN runtime and training |
| torchvision | 0.15.2 | CNN architecture and transforms |
| ultralytics | 8.0.186 | YOLO runtime |
| pytest | 9.0.2 | Development/test dependency |

The runtime pins are in `requirements/requirements-runtime.txt`; the
development file adds pytest. FFmpeg and FFprobe are external system
executables, not Python packages; their discovery is verified in
`03_STORAGE_AND_PATH_VERIFICATION.md`.

## Import verification

Using the dedicated interpreter, all 45 importable modules discovered beneath
`clip_labeler/` imported successfully. Every module's resolved `__file__` was
under `F:\My Tools\New folder\ClipLabeler\clip_labeler`. The actual import
origins and search details are in
`02_RUNTIME_IMPORT_VERIFICATION.md`.

No packages were installed or upgraded during this verification. Python
bytecode-cache directories were removed during temporary-artifact cleanup; no
installed package source, distribution metadata, or version was changed.

## Remaining compatibility caveat

The local model registry records YOLO checkpoint metadata version 8.3.204,
while the independent runtime installs Ultralytics 8.0.186. No checkpoint is
present in the new model root, and this verification intentionally did not load
or execute one. Therefore the environment is complete for application imports,
but actual YOLO checkpoint/runtime compatibility remains unverified until an
approved model is available for a separate, controlled test.
