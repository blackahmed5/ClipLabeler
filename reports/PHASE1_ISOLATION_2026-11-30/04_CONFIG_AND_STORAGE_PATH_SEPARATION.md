# 04 - Configuration and Storage Path Separation

Clip Labeler now owns:

- `clip_labeler/config.json`
- `clip_labeler/inference.yaml`
- `clip_labeler/runtime_paths.py`

The independent user-data home is selected by `CLIP_LABELER_HOME`, then Windows `LOCALAPPDATA/ClipLabeler`, XDG, or Unix local-share data.

Canonical paths:

- Database: `<user home>/database/clip_labeler.sqlite3`
- Settings: `<user home>/settings`
- Logs: `<user home>/logs`
- Temporary files: `<user home>/temp`
- Models: `<user home>/models`
- Managed datasets: `<user home>/datasets`

No module uses the old `GirlPacker/ClipLabeler` namespace or `clip_labeler/ai/datasets` default.
