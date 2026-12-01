# Phase 1.1 — GUI Startup Smoke Test

Date: 2026-11-30

## Result

**PASS:** The standalone application started, constructed its workspace,
showed a visible Qt window, and shut down cleanly using the dedicated
interpreter and a disposable Clip Labeler home.

## Procedure and assertions

- Interpreter: `F:\My Tools\New folder\ClipLabeler\.venv_clip_labeler\Scripts\python.exe`
- Qt backend: offscreen; this was a controlled startup/shutdown smoke test, not
  a manual visual acceptance review.
- `CLIP_LABELER_HOME`: a unique directory beneath the system temporary
  directory.
- Database: created/initialized only inside that disposable home.
- `window.show()` followed by event processing made `window.isVisible()` true.
- The unified workspace was constructed.
- The resolved database path matched the disposable-home canonical database
  path.
- The model root contained zero files; no external model was loaded.
- No inference, training, candidate activation, export, or dataset collection
  was started.
- `window.close()` completed shutdown within the timeout.
- The database connection was closed (`window.database._connection is None`).
- No temporary thumbnail/resource files remained.
- The disposable home was removed after the smoke test.

The GUI process necessarily initialized the disposable database for startup;
this did not target or migrate the Girl Packer production database. The
production database remained at schema version 7 with its recorded SHA-256.

## Outcome

```text
VISIBLE_AFTER_SHOW=True
WORKSPACE_CONSTRUCTED=True
DATABASE_WITHIN_DISPOSABLE_HOME=True
MODEL_FILES_PRESENT=0
SHUTDOWN_COMPLETE=True
DATABASE_CONNECTION_CLOSED=True
TEMPORARY_RESOURCES_REMAINING=0
```
