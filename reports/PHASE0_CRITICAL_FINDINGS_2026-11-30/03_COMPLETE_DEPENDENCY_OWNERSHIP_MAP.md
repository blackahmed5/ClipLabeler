# 3. Complete Dependency and Ownership Map

## Scope and method

Parsed every `clip_labeler/**/*.py` file for direct imports and checked the relevant imported module headers. A Pylance import scan was also run, but Pylance scanned the entire VS Code repository workspace; its unresolved `build_proposal` result belongs to that wider workspace and was not attributed to Clip Labeler. The package-specific AST walk found no such import.

## Dependency graph

```text
Clip Labeler entry points / Qt UI
  clip_labeler.run_app -> clip_labeler.app
    -> clip_labeler.workflow / inference / proposals
      -> repository ai.model_registry
      -> repository ai.pipeline
        -> ai.model_registry
        -> ai.action_review
        -> ai.taxonomy_fusion
        -> utils.executable_resolver
        -> tools.logger
        -> ai.yolo.yolo_model / ai.yolo.yolo_utils
      -> ai.temporal_segments
    -> clip_labeler.action_dataset
      -> ai.yolo.yolo_utils (crop extraction)
      -> ai.model_registry
    -> clip_labeler.action_training
      -> ai.cnn.cnn_model (ResNet-18 constructor)
      -> ai.model_registry
      -> utils.executable_resolver
    -> clip_labeler.dataset_inspection / dataset_builder / read_only_audit
      -> ai.dataset_audit
      -> ai.model_registry
  runtime paths:
    config.yaml (repository root), ai/models/ (repository root),
    ai/datasets/ (configured default), ffmpeg.exe/ffprobe.exe or PATH
  process environment:
    .venv_girlpacker, current root as working directory,
    LOCALAPPDATA / XDG_DATA_HOME / HOME, inherited PATH and worker variables
```

## Repository-level imports

| Imported module | Used by Clip Labeler for | Ownership classification | Isolation action |
|---|---|---|---|
| `ai.model_registry` | YOLO/Action/Asset model specs, class IDs, checkpoint paths, Action candidate resolution | **Girl Packer legacy dependency**; header calls it the model metadata for Girl Packer | Extract an application-neutral contract and create a Clip Labeler-owned registry with the same verified hashes/contracts. |
| `ai.pipeline` | YOLO and Action-crop inference | **Girl Packer legacy dependency** | Port or wrap behind a Clip Labeler-owned inference interface; remove its root-config/root-model assumptions. |
| `ai.action_review` | Action prediction mode/disabled/experimental gate | **Girl Packer legacy dependency**, with generic review semantics | Extract the mode contract into Clip Labeler; preserve `experimental_unvalidated`. |
| `ai.action_tag_taxonomy` | Main Tag to Action training candidates | **Girl Packer legacy dependency** | Move only after owner-approved mapping/version review; it is taxonomy-specific, not generic. |
| `ai.temporal_segments` | Grouping proposal detections into temporal clip proposals | **Shared generic algorithm, currently legacy-owned** | Extract into a tested, dependency-light module with Clip Labeler ownership. |
| `ai.yolo.yolo_utils` | YOLO postprocessing and action-event crop extraction | **Shared generic vision utility, currently legacy-owned** | Extract with contract tests for box convention, color order, and clipping. |
| `ai.cnn.cnn_model` | `create_pytorch_model` for Action candidate training | **Girl Packer legacy training code** | Replace with a Clip Labeler-owned ResNet-18 factory; do not import a broad legacy trainer. |
| `ai.dataset_audit` | YOLO/ImageFolder validation and difference-hash helpers | **Shared generic audit utility, currently legacy-owned** | Extract reusable validators, keeping Clip Labeler-owned target schemas separate. |
| `utils.executable_resolver` | Resolve FFmpeg/FFprobe and `application_root()` | **Generic utility tied to the legacy application root** | Replace with Clip Labeler package-root resolution and a per-app executable policy. |
| `tools.logger` (transitive) | Imported by legacy pipeline/model helpers | **Girl Packer legacy dependency** | Replace with stdlib logging or an owned logging adapter. |
| `ai.taxonomy_fusion` (transitive through pipeline) | Existing model-label mapping support | **Girl Packer taxonomy dependency** | Do not reuse as Clip Labeler Main Tag mapping without explicit versioned mapping review. |

No direct imports from Girl Packer GUI/workflow/database modules or NewAssetApp modules were found in `clip_labeler/**/*.py`. The shared `ai/`, `utils/`, root configuration, root environment, and model directories nevertheless create runtime coupling.

## Clip Labeler-owned modules

The package's application-specific modules are under `clip_labeler/`: `app`, `db`, `workflow`, `taxonomy`, `media`, `runtime_paths`, `exports`, `dataset_builder`, `dataset_inspection`, `action_dataset`, `action_training`, `proposals`, `inference`, and `ui/`. They currently have imports into the root-level legacy packages described above.

## Runtime and training dependencies

| Dependency | Use | Classification |
|---|---|---|
| Python 3.11 | Application and tests | Third-party runtime |
| PySide6 (Qt Widgets/Core/Multimedia/MultimediaWidgets) | Desktop UI and media player | Third-party runtime |
| OpenCV (`cv2`) | Frame decode, image processing, crops | Third-party runtime |
| Pillow | Image validation/transforms | Third-party runtime |
| PyYAML | Lazy loading of repository `config.yaml` | Third-party runtime |
| NumPy | Frame arrays and transitively used model code | Third-party runtime |
| Ultralytics | YOLO loading and inference | Third-party runtime |
| PyTorch + torchvision | Action inference and candidate training | Runtime for CNN; training needed for candidate workflow |
| FFmpeg/FFprobe | Media probing, extraction/export | External executables resolved from bundled app root or `PATH` |
| pytest | Test runner | Test-only |
| `sqlite3`, `json`, `pathlib`, `subprocess`, threading, etc. | Standard-library behavior | Python standard library |

The audited environment has Python 3.11.9, PySide6 6.6.1, OpenCV 4.8.1, Pillow 10.0.1, PyYAML 6.0.1, Ultralytics 8.0.186, torch 2.0.1+cpu, and torchvision 0.15.2+cpu. Both `opencv-python` 4.8.1.78 and `opencv-python-headless` 4.11.0.86 are installed; both provide `cv2`, so a clean isolated environment should choose one distribution.

No Clip Labeler-specific dependency manifest was found. The root `requirements_final_compatible.txt` is a broader Girl Packer dependency list, not a Clip Labeler contract.

## Paths, configuration, and environment

- Launcher: root `run_app.ps1` resolves repository root and invokes `.venv_girlpacker\Scripts\python.exe`.
- Runtime working directory: launcher pushes repository root before executing the package.
- Python import path: `PYTHONPATH` was unset; interpreter search paths include this repository and `.venv_girlpacker`.
- Inference config: `clip_labeler/inference.py` and `clip_labeler/proposals.py` default to repository-root `config.yaml`.
- Model registry: `ai/model_registry.py` resolves weights as `application_root()/ai/models/...`.
- Dataset config: `clip_labeler/config.json` has `../ai/datasets`, resolved to repository-root `ai/datasets`.
- Actual legacy dataset folders: `clip_labeler/ai/datasets/...` (not the configured default root).
- Database: package-relative `clip_labeler/data/clip_labeler.sqlite3`.
- Temporary media: `clip_labeler/temp/`.
- User settings: `%LOCALAPPDATA%\GirlPacker\ClipLabeler` (or `$XDG_DATA_HOME/girlpacker/clip-labeler`; fallback under `~/.local/share/girlpacker/clip-labeler`). This is a separate ClipLabeler child directory, but remains under a GirlPacker namespace.
- Executables: repository-bundled `ffmpeg.exe`/`ffprobe.exe` or inherited `PATH`.
- Child proposal process inherits the environment; it sets CPU thread bounds (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`).
- Root `config.yaml` also contains unrelated image-processing model paths; Clip Labeler reads only the inference configuration it uses, but shares the file.

## Isolation consequence

Changing only the virtual environment is insufficient. Model registry, inference, model candidates, taxonomy mapping, dataset root, FFmpeg root, and configuration all resolve through the parent repository. The active `config.yaml` and registry currently point to the same YOLO checkpoint, but they are separate path authorities and must be unified before migration.
