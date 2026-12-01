# Runtime Path and External Reference Audit

Date: 2026-12-01

## Runtime storage paths

`clip_labeler.runtime_paths` resolves all default persistent application state
from the repository root:

- Database: `<project>/data/clip_labeler.sqlite3`
- Settings: `<project>/config/settings.ini`
- Logs: `<project>/logs/`
- Temporary files: `<project>/temp/`
- Samples: `<project>/samples/`
- Models and managed datasets: `<project>/models/`

`CLIP_LABELER_HOME`, `LOCALAPPDATA`, XDG variables, and the current working
directory do not redirect these paths. The project-local negative-path tests
set sentinel environment roots and verify that the application does not
resolve its persistent paths there. Model resolution remains under the same
project-local registry; there is no fallback to AppData, Girl Packer, or
NewAssetApp.

The diagnostics report resolved the application root, data, settings, log,
temporary, sample, and model roots under `F:\My Tools\New folder\ClipLabeler`.
The active interpreter remains
`F:\My Tools\New folder\ClipLabeler\.venv_clip_labeler\Scripts\python.exe`.
`run_app.ps1` resolves its own directory and uses that interpreter.

Source and runtime configuration were searched for AppData Clip Labeler paths,
absolute C-drive paths, Girl Packer paths, and NewAssetApp paths. No such
runtime path was found in the application source, scripts, or config. The
remaining `LOCALAPPDATA`/`CLIP_LABELER_HOME` strings in tests deliberately
exercise the negative-path behavior. README text documents that those
environment variables are ignored. Older migration reports are archival.

## Database path-reference classification

Active media paths used by Clip Labeler were rebased to verified project files:
all 3 `source_videos.source_path` values and their active metadata `path`
values now point to `samples/`. The one available legacy export was copied to
the project and its active output path updated.

The copied database retains historical path strings that are provenance, not
file-loading instructions:

| Historical field | Remaining references | Runtime treatment |
|---|---:|---|
| Model-suggestion checkpoint references | 7 records, referring to the former Girl Packer YOLO/Action checkpoints | Display/provenance only; the registry does not load these paths |
| Model-suggestion class-map references | One old Action class-map path; one symbolic YOLO class reference | Provenance only |
| Proposal-run and clip-proposal provenance | 5 proposal runs; 84 provenance rows retain old checkpoint/source identity strings | Historical evidence; not used to resolve active source media or model files |
| Video-export records | Two output paths point to exports that no longer exist; one path is now project-local | The application writes export history; it does not load these old output paths |
| Video-export metadata | Three source-path strings retain the original source location | Historical export metadata |
| Model manifest source fields | Original Girl Packer source locations are retained | Audit provenance; runtime registry uses project-relative checkpoint/class-map entries |

These values were not rewritten where doing so would alter historical
provenance. No missing export was manufactured. They do not constitute a
runtime dependency or a model-loading fallback. The registered optional Asset
classifier has no project-local checkpoint or class map and remains
unavailable at its reported project-local path; no alternate checkpoint is
silently loaded.

## Action safety

The Action manifest still records `inference_state =
experimental_unvalidated`, `crop_input_format_confirmed = false`, nine classes,
the existing ResNet-18 state-dict architecture, and the existing preprocessing
configuration. No candidate or activation file was created, no Action model
was activated, and no confidence threshold was changed.
