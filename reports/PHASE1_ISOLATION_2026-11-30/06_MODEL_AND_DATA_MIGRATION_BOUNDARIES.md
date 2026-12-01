# 06 - Model and Data Migration Boundaries

Phase 1 establishes paths but does not transfer artifacts.

No model checkpoint, class-map file, candidate, activation state, SQLite database, source video, legacy dataset, managed dataset, or dataset manifest was copied.

The model registry resolves:

- YOLO: `<model root>/yolo/checkpoints/best.pt`
- Action: `<model root>/action/checkpoints/action_classifier.pth`
- Asset: `<model root>/asset/checkpoints/asset_classifier.pth`

Missing models remain unavailable with explicit path diagnostics. Model, database, and dataset migration are future authorized operations.
