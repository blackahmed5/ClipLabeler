# Training Dataset Inventory

## Current project-local contents

| Model/task owner | Expected project location | Observed state |
|---|---|---|
| YOLO action-event dataset | `models/datasets/yolo_action_event/` (task versions would live below it) | Directory exists but is empty. No `data.yaml`, images, labels, manifest, version, or training report was found. |
| Action-group CNN dataset | `models/datasets/action_group_classifier/` (task versions would live below it) | Directory exists but is empty. No manifest, sample images, version, or training report was found. |
| Legacy Action ImageFolder | `<configured dataset root>/action_classifier_data/`; current default root is `models/datasets/` | Not present. The configured-root setting is absent, so the project default applies. |
| Asset CNN training data | No populated registered Asset dataset path | No Asset training images or checkpoint/map were found. |

Across the project scan, no raster training images were found. The `samples/` directory contains 20 video files, but no training manifests, splits, labels, or provenance link them to any model dataset. They are source/sample media, not evidence of a training dataset, and were not treated as training examples.

No project-local `data.yaml`, `data_classes.yaml`, dataset manifest, image split list, notebook, CSV/JSONL training manifest, or model training report was found outside excluded environment/cache folders. The weights/artifact scan found only the two registered checkpoints listed in [`MODEL_INVENTORY.md`](./MODEL_INVENTORY.md).

## Database-backed training records

The read-only database query found:

- 1 `training_datasets` row, model type `yolo`, name `New Training Dataset`, status `draft`, target `yolo_detection_v1`.
- 0 `training_dataset_versions`, 0 `training_dataset_labels`, and 0 `training_examples`.
- The YOLO training record has a configured 0.8 split ratio, but no examples or materialized split files. This setting is not evidence that a split was produced.
- `managed_action_samples` and `legacy_action_sample_reviews` each contain 0 rows.
- The database separately contains 6 clip-annotation rows and 1 frame-annotation row; these are not exported training examples or a versioned training dataset.

## Source-code dataset contracts

- YOLO managed exports are task-owned under `models/datasets/yolo_action_event/` and produce trainer-compatible `data.yaml`/image/label output. The current export contract describes train and validation paths. No current project-local export exists.
- Managed Action data belongs under `models/datasets/action_group_classifier/`, with provenance-bearing manifests. Candidate training uses train and validation data; a separate legacy read-only ImageFolder path is selectable only explicitly. The current training service does not establish a held-out test evaluation from the absent data.
- The existing generic builder recognizes `train`, `validation`, and `test` split names, but that does not mean any such split files presently exist. The training code paths inspected use train/validation for fit/validation.
- No shared dataset or sample pool currently mixes YOLO and Action contents; both expected task roots are empty.

## Historical documentation discrepancy

The root [`README.md`](../../README.md) contains an older narrative claiming a `yolo_data/data_classes.yaml` dataset with 402 train and 251 validation images, plus historical training artifacts. The current project scan found no `yolo_data/` directory, no corresponding YAML/notebook/artifact files, and no training images. Those README figures are historical claims, not verified present-day contents; they were not used as current dataset evidence and the README was not edited.

No dataset was copied, repaired, generated, hashed, or migrated during this audit. No training was started.
