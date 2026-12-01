# Phase 1.1 — Storage and Path Verification

Date: 2026-11-30

## Result

**PASS:** Diagnostics and the GUI smoke test used a disposable Clip Labeler
home. No path resolved to the Girl Packer production database or its model or
dataset directories.

## Diagnostics output

Run with the dedicated interpreter and a temporary `CLIP_LABELER_HOME`:

| Diagnostic | Resolved value |
|---|---|
| Application root | `F:\My Tools\New folder\ClipLabeler` |
| Python executable | `F:\My Tools\New folder\ClipLabeler\.venv_clip_labeler\Scripts\python.exe` |
| Python version | `3.11.9` |
| Database | `<temporary-home>\database\clip_labeler.sqlite3` |
| Settings | `<temporary-home>\settings` |
| Logs | `<temporary-home>\logs` |
| Temporary files | `<temporary-home>\temp` |
| Model root | `<temporary-home>\models` |
| Managed datasets | `<temporary-home>\datasets` |
| FFmpeg | `F:\ffmpeg-8.0-essentials_build\bin\ffmpeg.EXE` |
| FFprobe | `F:\ffmpeg-8.0-essentials_build\bin\ffprobe.EXE` |
| Girl Packer imports reported by diagnostics | `[]` |
| NewAssetApp imports reported by diagnostics | `[]` |

The diagnostic report itself produced zero files. The temporary root used for
the run was removed afterward. `CLIP_LABELER_HOME` provides an explicit
override; the Windows default is under `%LOCALAPPDATA%\ClipLabeler`.

## Production database protection

The original database was opened read-only for verification:

- Path: `F:\My Tools\New folder\Girl Packer1\clip_labeler\data\clip_labeler.sqlite3`
- SHA-256: `7e8a4c9d91af9474dc711744f2b4f309c50d31d74b57e9291627689e4363495e`
- SQLite `user_version`: `7`

The GUI smoke test's database was instead
`<temporary-home>\database\clip_labeler.sqlite3`. Application startup
initialized only this disposable database; no migration or write was directed
to the original database. The production hash and schema version were
rechecked after testing.

## Model and dataset roots

The standalone registry resolves checkpoints beneath the Clip Labeler model
root. That root contained no model files during diagnostics or GUI startup;
the application did not load an external model. Managed datasets default
beneath the Clip Labeler data home. No production dataset path was selected as
a fallback.

The inference pipeline's relative paths were corrected to resolve beneath
`model_root()`, consistently with the registry. A focused regression test
confirmed that configured YOLO, Asset CNN, Action CNN, and class-map paths
resolve beneath the disposable model root. This verifies path resolution only,
not checkpoint compatibility or inference.

No model checkpoint, database, or source dataset was copied into the
standalone application. Test-generated media, databases, and application data
were kept in temporary directories and removed.

## GUI smoke test storage assertions

The smoke test confirmed that the database path was inside the disposable
home, the model root contained zero files, the application closed its SQLite
connection, and no files remained in the temporary-resource directory. Full
startup/shutdown details are in
`06_GUI_STARTUP_SMOKE_TEST.md`.
