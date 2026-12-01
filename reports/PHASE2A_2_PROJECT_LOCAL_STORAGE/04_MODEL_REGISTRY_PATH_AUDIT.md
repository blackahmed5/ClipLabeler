# 04 — Model Registry Path Audit

`model_root()` now resolves to `<repository>\models`. It no longer derives from `user_state_directory()` or any environment variable.

Verified registry resolutions:

- YOLO checkpoint: `<repository>\models\yolo\checkpoints\best.pt`
- Action checkpoint: `<repository>\models\action\checkpoints\action_classifier.pth`
- Action class map: `<repository>\models\action\class_maps\action_class_map.json`
- YOLO map: `<repository>\models\yolo\class_maps\yolo_class_map.json`
- Manifest: `<repository>\models\registry\model_manifest.json`

Action candidate checkpoints, activation state, and class-map resolution are rooted through the same `model_root()` function. No candidate activation file exists. Missing registered assets resolve to their project-local expected path and report unavailable; no AppData, Girl Packer, or NewAssetApp fallback is used.

Dataset defaults are project-local at `<repository>\models\datasets`. Config-file and persisted UI dataset roots are rejected if they resolve outside the Clip Labeler project. Deliberate temporary roots remain available to isolated test/service injection.

`run_app.ps1` resolves the repository from its own script location and invokes only `.venv_clip_labeler\Scripts\python.exe`.
