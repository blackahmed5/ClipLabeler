# 5. Legacy and Managed Dataset Findings

## Critical path mismatch

`clip_labeler/config.json` sets `dataset_root="../ai/datasets"`, which resolves to:

`F:\My Tools\New folder\Girl Packer1\ai\datasets`

That configured root does **not** exist. The legacy datasets actually inspected are under:

`F:\My Tools\New folder\Girl Packer1\clip_labeler\ai\datasets`

The default Developer Mode audit paths in `clip_labeler/app.py` resolve legacy YOLO to `<configured-root>/yolo_data/data_classes.yaml` and Action to `<configured-root>/action_classifier_data`. Thus, at the current default setting, those UI audits point at absent locations and do not inspect the nested legacy data. The previous manual audit supplied the nested path explicitly. Do not move or rewrite any data as part of this investigation.

## Legacy YOLO

Audited at `clip_labeler/ai/datasets/yolo_data/`:

- 402 train images; 251 validation images.
- 32-class mapping; no missing labels, orphan labels, unreadable images, or exact cross-split duplicates.
- One invalid normalized box at `dataset/labels/train/81585669_003_f6de.txt:8`:
  `5 0.550147 0.577764 0.000000 0.006762`
- Class ID 5 maps to `pussy`; its width is zero. No label was changed.
- `location_bar` is class 16: 0 train boxes, 1 validation box.
- The reason for this split/class omission is not recorded. No source-to-sample manifest, provenance manifest, or source video identity file was found under this legacy dataset. The nested folder has old run artifacts (`args.yaml`, `results.csv`, `best.pt`, `last.pt`) but no managed dataset manifest.
- Image names include numeric-leading and class-word-leading variants. Some common filename prefixes could be grouping hints, but the naming contract does not identify a source-video ID; source groups cannot be safely certified from current files.

**Verdict: REQUIRES DATA CLEANUP.**

Remediation estimate: one box must be reviewed against its source frame and corrected/retained by an authorized annotator; at least one valid `location_bar` train example must be collected and source-group split assigned. Before a training experiment, establish source IDs and re-run normalized-box, split, and leakage checks. Do not repair by editing the legacy label or moving the validation image.

## Legacy Action CNN

Audited at `clip_labeler/ai/datasets/action_classifier_data/`:

| Class | Train | Validation |
|---|---:|---:|
| action_group_cumshot | 115 | 28 |
| action_group_dildo_toy | 55 | 11 |
| action_group_fingering | 33 | 10 |
| action_group_intercourse | 125 | 26 |
| action_group_licking | 53 | 10 |
| action_group_manual_play | 53 | 12 |
| action_group_manual_stim | 96 | 20 |
| action_group_oral | 42 | 10 |
| action_group_undress | 75 | 20 |
| **Total** | **647** | **147** |

- All nine class directories and the exact canonical class map exist.
- 794 images are readable; audit found no corrupt, unknown-class, exact duplicate, or dHash near-duplicate candidates.
- Class imbalance ratio: 3.79 train; 2.8 validation.
- The 64-bit dHash check is image-level only; it does not check video-source grouping.
- 790 images contain EXIF, but the observed tags are overwhelmingly orientation/resolution metadata. No source-video path/hash or usable clip/frame identity was identified.
- Filenames contain numeric-looking prefixes and frame-like tokens. Prefix grouping yields 60 leading prefixes present in both splits, covering 371 train files and 118 validation files (489 files total). This is a **high-risk leakage signal** consistent with samples from the same source being split across train and validation, but no documented filename schema proves that the prefix is a source-video ID. Treat it as suspected source leakage until the original index or human-verified mapping establishes identity.
- The production DB currently has no `legacy_action_sample_reviews` table (schema is v7) and no review rows. Current code adds the review table in migration 8; the UI has a read-only image browser and an append-only label-correct/incorrect/ambiguous/unusable review workflow, but this phase did not migrate the DB or review images.
- The review decisions do not edit legacy labels or images. They can support human verification, not recover absent source provenance or silently relabel samples.

**Verdict: NOT READY for trustworthy evaluation/training conclusions.** Mechanical ImageFolder validation passes, but the split leakage signal, unknown source identity, and unverified semantic labels prevent a reliable held-out estimate. A small isolated technical smoke experiment is not the same as a defensible training dataset.

Safe remediation requires recovering the original source index (if it exists), verifying each class with a human, and rebuilding source-group splits in a new managed dataset. If source identities cannot be recovered, do not claim video-independent validation.

## Managed datasets and first complete workflow

No managed versions were found in either the configured root or the nested legacy root. The configured root is absent; the nested root contains only `yolo_data` and `action_classifier_data`, not `yolo_action_event/vN` or `action_group_classifier/vN`.

Production DB evidence:

- `training_datasets`: 1 draft YOLO target.
- `training_dataset_labels`: 0.
- `training_dataset_versions`: 0.
- `training_examples`: 0.
- `dataset_exports`: 0.
- `frame_annotations`: 1 (`location_office`, `ai_accepted_by_user`, review status `unverified`).
- 6 clip annotation revisions, all `unverified` / `needs_review`.
- No `managed_action_samples` table/rows yet (migration 9 is pending); 7 suggestions exist, but only one frame annotation is persisted and it is not eligible verified action-event evidence.

### Managed YOLO prerequisites

1. Select and explicitly confirm a Clip Labeler-owned dataset root; do not point at absent `ai/datasets` by assumption.
2. Create/verify frame annotations with frame dimensions, timestamp, exact class ID/code, valid box, source hash, and human review status. Current frame annotation is unverified and is a `location_office` box.
3. Use existing `yolo_detection_v1` draft or a separately approved dataset definition.
4. Export via `TrainingDatasetService.export_managed`; inspect the generated manifest, source-group splits, class coverage, box validity, hashes, and database receipts.
5. Obtain explicit approval before later managed versions; do not train during the export.

There is not enough eligible evidence for a useful export now.

### Managed Action prerequisites

1. Human-verify and approve a Clip annotation whose Main Tag maps unambiguously to one of the nine Action classes.
2. Collect at least three distinct verified `action_event` frame annotations spanning at least one second, each with reproducible frame index/timestamp/hash and crop provenance.
3. Collect the complete three-crop group atomically into the managed Action builder; verify each receipt/file/hash and source-video split.
4. Repeat across enough independent source videos that every class is present in both train and validation; current candidate training requires this.

The current DB has no qualifying verified action-event frame group. Collection should not be attempted now.
