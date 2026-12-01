# Phase 1.1 — Original Project Protection

Date: 2026-11-30

## Result

No source change, database migration, model copy, training operation, or
dataset operation was directed at the original Girl Packer project or
NewAssetApp.

## Database verification

Original production database:

`F:\My Tools\New folder\Girl Packer1\clip_labeler\data\clip_labeler.sqlite3`

- SHA-256 before/after verification: `7e8a4c9d91af9474dc711744f2b4f309c50d31d74b57e9291627689e4363495e`
- SQLite `user_version`: `7`
- Access used for the final hash/schema check: read-only.

All application, diagnostic, GUI, and test databases were under disposable
Clip Labeler or test-specific temporary roots.

## Original model verification

SHA-256 hashes were re-read from the original `ai/models/` tree and match the
previously recorded values:

| Original file | SHA-256 |
|---|---|
| `best.pt` | `57449664aa24427c703770ae155a361da252f26be4840242aae95f3017df58ea` |
| `action_classifier.pth` | `58624b3756c79fac0cb41dd94d36bea3533e69afe7359a2ac0187e9f45ce68ef` |
| `action_class_map.json` | `71e261be64fd6fca4a40a1647194c408b19f7caea53f63660065b9c8caa3947a` |
| `asset_classifier.pth` | `eb1251dade9293098e327f3e708bf92f0c5fc09c272c6cddb0f4f04f210ae6d2` |
| `asset_class_map.json` | `6ac9c2276686265f933c37832f909ada87cc85337b3f16c33134b5dc571decbe` |

No model files were copied into the standalone project. The YOLO inference
test remained skipped because the new Clip Labeler model root is empty.

## Source and dataset limitations

- The original Git working tree had pre-existing dirty/untracked paths before
  this verification. The recorded before/after status for the relevant source
  paths was unchanged; none of those pre-existing edits was reverted.
- No NewAssetApp file was edited.
- No production dataset was copied, modified, exported, or collected. Tests
  that create image/video/dataset fixtures wrote under temporary roots.
- A complete pre-Phase-1 hash manifest for every original dataset file was not
  captured. Therefore cryptographic before/after equality for the full source
  dataset trees cannot be asserted. The verified fact is that this work
  performed no write operation to those trees.

## Standalone-only cleanup and test edits

Changes were confined to `F:\My Tools\New folder\ClipLabeler`:

- `tests/clip_labeler/test_launcher.py` exercises the dedicated launcher from
  outside the project working directory.
- `tests/clip_labeler/test_video_workspace.py` isolates each test's
  application-data root and provides a temporary synthetic video when the
  source clip is absent.
- `tests/clip_labeler/test_runtime_paths.py` verifies inference-config model
  and class-map paths use the Clip Labeler model root.
- `clip_labeler/support/pipeline.py`, `clip_labeler/inference.yaml`,
  `clip_labeler/support/yolo/yolo_model.py`, and
  `clip_labeler/support/model_registry.py` now consistently use the independent
  model root for inference and the initial YOLO training checkpoint.
- `clip_labeler/README.md` now documents the standalone environment and data
  roots.
- Unreferenced copied `mpv.net` binaries, GUI screenshots, and
  `requirements_final_compatible.txt` were removed from the destination only.
- The source-copy manifest was refreshed to exclude virtual environments,
  generated Python caches, pytest cache, and itself.

During temporary-artifact cleanup, directories named `__pycache__` were
removed recursively from the standalone project, including bytecode caches
inside the user-provisioned `.venv_clip_labeler`. This was a cache-only change:
no installed package source, metadata, or version was altered, and `pip check`
still passed. It is disclosed because the environment was user-managed.
