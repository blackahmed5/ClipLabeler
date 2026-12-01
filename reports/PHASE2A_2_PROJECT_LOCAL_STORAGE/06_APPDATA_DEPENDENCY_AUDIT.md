# 06 — AppData Dependency Audit

Source and test code were searched for `AppData\Local\ClipLabeler`, `LOCALAPPDATA` model paths, and model roots derived from user-state paths.

Results:

- No application source/configuration runtime reference points model storage into AppData.
- `model_root()` is repository-local.
- The default dataset root is repository-local.
- `LOCALAPPDATA` remains a user-state choice for database, settings, logs, and temporary files. This is intentionally separate from model storage.
- Historical Phase 2A reports retain the absolute AppData paths that accurately described the prior state at the time they were written. They are archival documentation only.
- AppData `settings.ini` was preserved unchanged (SHA-256 `625044d70a8dd16ae642aa308b910c0fdd54613869110476d964792188284f90`).

Final AppData Clip Labeler inventory: `settings.ini` and an empty `temp\` directory. The old `models\` tree was removed after hash verification.
