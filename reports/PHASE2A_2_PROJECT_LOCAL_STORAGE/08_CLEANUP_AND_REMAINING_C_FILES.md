# 08 — Cleanup and Remaining C: Files

Before cleanup, all five source files in `C:\Users\asker\AppData\Local\ClipLabeler\models\` were rehashed and compared with verified project copies and manifest records. No model-serving Clip Labeler process was running. The observed Python processes were VS Code language servers, not application processes.

After verification, removed only the four verified artifacts and old manifest, then removed the now-empty model directories.

Final Clip Labeler AppData contents:

| Path | State |
|---|---|
| `settings.ini` | Preserved; SHA-256 `625044d70a8dd16ae642aa308b910c0fdd54613869110476d964792188284f90` |
| `temp\` | Preserved, empty |
| `models\` | Removed after verified files were removed |

No unrelated Windows or application files were touched. No model-related file remains in the Clip Labeler AppData tree.
