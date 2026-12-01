# 1. Unsupported Training Dataset Target

## Resolution

**The production record is a valid, registered YOLO detection target. The read-only validator has an incomplete target-kind allowlist. Do not edit or delete the record.**

### Exact record

Database: `clip_labeler/data/clip_labeler.sqlite3` (opened with SQLite `mode=ro`).

| Field | Stored value |
|---|---|
| `id` | `6236ffd490c74e799803e72d4810adfd` |
| `name` | `New Training Dataset` |
| `model_type` | `yolo` |
| `status` | `draft` |
| `created_at` / `updated_at` | `2026-11-18 03:13:11` |
| `annotation_dataset_id` | `ee0d4eb6daac414faad428672eb2abc8` |
| `taxonomy_version_id` | `clip-labeler.video-tags:v2` |
| `target_definition_json.kind` | `object_detection` |
| `target_definition_json.target_id` | `yolo_detection_v1` |
| `target_definition_json.target_version` | `1` |
| `metadata_json` | `{"target_id":"yolo_detection_v1","target_version":"1"}` |
| `training_config_json` | `{"epochs":25,"split_ratio":0.8}` |

The full target definition carries the exact 32-label YOLO order and the BGR/frame input and YOLO box-label output contracts.

## Associations and lifecycle

- One matching `model_target_versions` record exists for `(yolo_detection_v1, 1)`.
- Training dataset state is `draft`.
- `training_dataset_labels`: 0.
- `training_dataset_versions`: 0.
- `training_examples`: 0.
- `dataset_exports`: 0.
- No text file, JSON manifest, or report other than the earlier audit references this dataset ID. No dataset export directory/manifest is associated with it.
- The production DB has no registered dataset-version rows to inspect; this is an unexported draft, not a completed dataset.

The record is therefore **not obsolete based on available evidence**. Its draft state and registered target contract indicate a valid but currently unused or unfinished dataset definition. There is no actor/action log that identifies who created it.

## Why the validator rejects it

- `clip_labeler/model_targets.py`: `MODEL_TARGETS` registers `yolo_detection_v1` and `action_group_frame_v1`. The YOLO target declares `task="object_detection"`.
- `clip_labeler/exports.py`, `TrainingDatasetService.create_dataset`: stores `kind="object_detection"` for a YOLO target, and `kind="single_label"` for the Action target.
- `clip_labeler/read_only_audit.py`, `_check_training_labels`: accepts only `"single_label"` and `"multi_label"`. It rejects `"object_detection"` before checking whether the target ID exists in the versioned registry.
- `clip_labeler/db.py`: `training_datasets.target_definition_json` is JSON text. There is no SQL constraint on the JSON `kind` value. The DDL does not declare this value invalid.
- The exporter validates `target_id`, target version/labels, and `target.model_id == dataset.model_type`; the YOLO exporter specifically accepts `yolo_detection_v1`. It does not use this validator's two-value `kind` allowlist.
- No taxonomy definition or database migration defines `object_detection` as an invalid label kind. The target kind is part of the exporter contract, not an annotation taxonomy enum.

## Cause and impact

**Severity: High (audit false-positive, not evidence of corrupted production data).**

The validator uses a generic classification-only allowlist for a registry that also contains an object-detection task. Consequently, the audit marks the database invalid even though this record matches the current YOLO model target.

## Resolution proposal

1. Keep the production row unchanged.
2. Update the validator to resolve `target_id` against the versioned model-target registry and validate the expected `kind`, model type, label order, and version against that target contract. If a target-kind enum remains, add the registered detection kind rather than mapping it to a classification kind.
3. Add an isolated-fixture audit test for `yolo_detection_v1` / `object_detection` and one negative test for an unknown/inconsistent target. Do not run that test against the production DB.
4. Separately decide whether the empty draft should be retained, renamed, or archived only after the owner confirms intent. No such decision or data edit is part of this phase.

## Unresolved

- The creator and original purpose cannot be recovered from current columns/metadata.
- The row has no examples or version; it is not currently producing training data.
- The production DB is schema version 7 although current code contains migrations through version 9. See report 02; this audit did not migrate it.
