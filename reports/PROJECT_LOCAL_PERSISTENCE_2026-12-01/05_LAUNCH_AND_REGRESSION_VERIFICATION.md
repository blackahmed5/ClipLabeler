# Launch and Regression Verification

Date: 2026-12-01

## Runtime checks

- `run_app.ps1 --version` completed with `Clip Labeler taxonomy v2`.
- The full application was launched offscreen through the actual
  `run_app.ps1` script using the project interpreter and project database. The
  GUI event loop exited with code 0. The log records startup and clean
  event-loop exit under `logs/clip_labeler.log`.
- Diagnostics reported the project-local database, settings, logs, temporary,
  samples, and model roots, and the active interpreter under `.venv_clip_labeler`.
- All 20 sample videos opened and returned first, midpoint, and final frames.
  An invalid MP4 produced an explicit FFmpeg/FFprobe `MediaError`; unsupported
  extensions were excluded from sample discovery.
- The project-path tests verified environment-variable isolation and missing
  project-model recovery without loading an external sentinel checkpoint.
- The import-dialog test verified that the initial directory is project
  `samples/`; it does not constrain the user's subsequent file selection.

## Regression suite

Final command:

```powershell
.\.venv_clip_labeler\Scripts\python.exe -m pytest tests\clip_labeler -q -p no:cacheprovider --ignore=tests\clip_labeler\test_action_training.py
```

Result: **254 passed, 2 skipped, 32 subtests passed** in 389.60 seconds.
`test_action_training.py` was excluded to avoid running training or candidate
activation workflows.

The first full run exposed three test-fixture cleanup failures because tests
released their isolated project-root patch before closing their windows. The
tests now retain that isolated root through teardown; all three focused cases
passed, followed by the successful full rerun. No application-path behavior
was weakened to address the fixture issue.

## Data preservation

The protected source database still has SHA-256
`7e8a4c9d91af9474dc711744f2b4f309c50d31d74b57e9291627689e4363495e`.
The active project copy retains all original user-data table row counts.
Fingerprints for clips, clip annotations, frame annotations, model
suggestions, and suggestion decisions match the exact pre-migration backup.
The only data-path edits are the three verified active source-video paths and
the one existing export output path. The app's standard schema/taxonomy
migrations affected only the project copy.

No training, Action activation, candidate creation, dataset construction,
annotation editing, or Girl Packer/NewAssetApp write occurred.
