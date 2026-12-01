# Phase 1.1 — Runtime Import Verification

Date: 2026-11-30

## Result

**PASS:** Application imports are resolved from the standalone Clip Labeler
project and its dedicated environment. No live import from repository-level
`ai/`, `utils/`, `tools/`, Girl Packer, or NewAssetApp was observed.

## Runtime evidence

The dedicated interpreter imported every module discovered under
`clip_labeler/` (45 modules). Each module's actual `module.__file__` resolved
beneath:

`F:\My Tools\New folder\ClipLabeler\clip_labeler`

Representative origins:

| Imported module | Resolved file |
|---|---|
| `clip_labeler` | `clip_labeler/__init__.py` |
| `clip_labeler.app` | `clip_labeler/app.py` |
| `clip_labeler.db` | `clip_labeler/db.py` |
| `clip_labeler.runtime_paths` | `clip_labeler/runtime_paths.py` |
| `clip_labeler.inference` | `clip_labeler/inference.py` |
| `clip_labeler.dataset_builder` | `clip_labeler/dataset_builder.py` |
| `clip_labeler.dataset_inspection` | `clip_labeler/dataset_inspection.py` |
| `clip_labeler.support.model_registry` | `clip_labeler/support/model_registry.py` |
| `clip_labeler.support.pipeline` | `clip_labeler/support/pipeline.py` |
| `clip_labeler.support.yolo.yolo_model` | `clip_labeler/support/yolo/yolo_model.py` |
| `clip_labeler.support.cnn.cnn_model` | `clip_labeler/support/cnn/cnn_model.py` |
| `clip_labeler.ui.video_workspace` | `clip_labeler/ui/video_workspace.py` |

The full import sweep also included the application's Action dataset/training
modules, audit and export modules, taxonomy resources, UI workers, and other
support modules. All imported without resolving to the original project.

## Source search and import scan

| Check | Result |
|---|---|
| `ai`, `utils`, or `tools` imports in application Python | None |
| Girl Packer or NewAssetApp imports in application Python | None |
| Absolute paths into the original repository in application Python | None |
| Diagnostics `parent_girl_packer_imports` | `[]` |
| Diagnostics `new_asset_app_imports` | `[]` |
| `.venv_girlpacker` on dedicated interpreter `sys.path` | No |

The diagnostics and source check were run in the standalone project; a
directory-name match alone was not treated as proof of a runtime dependency.

Pylance's workspace import scan reported an unresolved `build_proposal` and
additional module names not present in Clip Labeler's source. A source search
found no `build_proposal` reference in the project; the only text occurrences
were in `.gitignore` and the earlier Phase 0 report. The broad editor scan is
therefore not attributed to Clip Labeler. The dedicated-interpreter import
sweep is the runtime evidence.

## Filesystem and documentation findings

- The first path trace found inference defaults being resolved relative to the
  application directory instead of the isolated model directory. This was
  corrected: `support.pipeline` now resolves relative model paths beneath
  `model_root()`, `inference.yaml` uses registry-relative paths, and
  `YOLOModel.train` obtains its initial checkpoint from the model registry.
  A regression test verifies YOLO, Asset CNN, Action CNN, and class-map
  resolution against the disposable model root. This checks paths only; no
  model was loaded or trained.
- The nested package README still described `.venv_girlpacker`, repository
  `ai/models`, and legacy database/dataset paths. It was corrected to describe
  `.venv_clip_labeler` and the isolated per-user data home.
- The initial copy included an unused portable `mpv.net` distribution, unused
  GUI screenshots, and a copied legacy `requirements_final_compatible.txt`.
  No application reference to the binaries or screenshots was found. Those
  copies were removed; the original Girl Packer files were not touched.
- The updated copy manifest excludes virtual environments, generated caches,
  and the manifest itself. Its current entry count is 102; it is not an
  inventory of installed third-party packages.

The model registry, runtime path resolver, launchers, and independent package
are described in `clip_labeler/support/model_registry.py`,
`clip_labeler/runtime_paths.py`, and `run_app.ps1`.
