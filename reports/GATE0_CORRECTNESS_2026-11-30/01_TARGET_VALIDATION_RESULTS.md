# Gate 0.1 - Training Target Validation

## Status

**Resolved in Clip Labeler code and isolated audit tests.** The production record was not changed.

## Target contract

The database record `training_datasets.id=6236ffd490c74e799803e72d4810adfd` stores target `yolo_detection_v1:1`, kind `object_detection`, and model type `yolo`. The versioned registry defines that same detection task, model, ordered labels, and input/output contracts. The earlier validator incorrectly treated all targets as classification targets.

`clip_labeler/model_targets.py` now resolves target IDs and versions through the registry and maps each registered task to its expected dataset kind. `clip_labeler/read_only_audit.py` validates the database's registered target-version contract against the code registry, then checks the dataset's kind, model, ordered labels, and input/output contracts. Detection targets are not coerced to classification. Clip-level classification labels are rejected for object-detection datasets; the target's labels must come from verified frame annotations.

## Regression coverage

`tests/clip_labeler/test_read_only_audit.py` now covers:

- Registered YOLO and Action targets being accepted.
- A YOLO target with clip-level classification labels being rejected.
- Unknown target IDs being rejected.
- Invalid target metadata and contract mismatches being rejected.

## Production-state verification

The database was opened read-only after testing. `PRAGMA user_version` remains **7**, and its SHA-256 remains:

`7e8a4c9d91af9474dc711744f2b4f309c50d31d74b57e9291627689e4363495e`

No migration, export, deletion, or other write was performed against the production database. The draft's status, timestamps, zero versions/examples/exports, and existing metadata remain unchanged. The record's creator and original purpose remain unknown.

## Risk and remaining decision

**Risk: High if a future validator regresses; current production impact is an audit false-positive, not evidence of corrupted data.** Retain the draft unchanged. Any future archival or data-path decision requires owner approval and is outside Gate 0.
