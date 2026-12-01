# 09 — Manual Dependency Actions

No dependencies were installed, upgraded, downgraded, or removed.

## Ultralytics compatibility

The YOLO checkpoint metadata reports Ultralytics 8.3.204, while the installed Clip Labeler runtime uses 8.0.186.

Observed technical result:

- Checkpoint loaded successfully under 8.0.186
- 32 classes matched by ID and name
- Synthetic 640×640 BGR inference succeeded

No dependency change is required to report this technical result. The user should decide separately whether a runtime upgrade proposal is warranted for production compatibility policy.

No external downloads or weight downloads occurred.
