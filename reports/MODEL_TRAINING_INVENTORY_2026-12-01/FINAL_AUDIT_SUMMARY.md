# Final Model and Training-Data Audit Summary

Audit date: 2026-12-01  
Scope: read-only audit of the Clip Labeler project-local tree and its database.

## Findings

- **YOLO is the current primary model**: it is registered, its project-local checkpoint and class map hashes match the manifest, and the code invokes it on demand for Developer Mode clip suggestions and review-only proposal generation. Its semantic accuracy is not established.
- **Action is present and wired conditionally**: it classifies YOLO `action_event` crops when experimental inference is enabled. Its state remains `experimental_unvalidated`, the crop-format contract remains unconfirmed, and the one existing Action suggestion is marked corrected. It was not activated or run during this audit.
- **Asset is a registered but unavailable/unused entry**: its checkpoint and class map are missing, and no current app call site or dataset was found.
- **No current training dataset is available in the project**: the separate YOLO and Action managed dataset roots are empty, no training images/configs/manifests were found, and the database has only one draft YOLO dataset record with zero versions, labels, and examples.
- **Historical records retain external checkpoint strings**: all 7 stored model suggestions and all 5 proposal runs reference Girl Packer checkpoint paths; 84 clip-provenance records also contain the historical path. These are database provenance strings, not the current registry path. The current runtime registry resolves to `F:\\My Tools\\New folder\\ClipLabeler\\models`. One proposal row remains marked `running` in the database; the audit did not check processes or change it.
- **Documentation is stale relative to current files**: the root README describes a YOLO dataset and historical artifacts that were not present in the project scan. Those claims were not treated as current evidence.

## Verification and scope

- Database `integrity_check`: `ok`; foreign-key violations: 0.
- Both present checkpoints and registered class maps match their manifest/source digests; the duplicate Action resource map has the same digest.
- YOLO archive CRC check passed. Existing manifest metadata records technical loading and synthetic inference for YOLO and Action; this audit did not rerun inference.
- No checkpoint was loaded, no training or activation occurred, and no database, model, source, dataset, README, or existing report was modified.
- Girl Packer and NewAssetApp trees were not inspected or changed. Historical path strings were read only from the Clip Labeler database.

## Reports

1. [`MODEL_INVENTORY.md`](./MODEL_INVENTORY.md)
2. [`MODEL_USAGE_AND_CODE_REFERENCES.md`](./MODEL_USAGE_AND_CODE_REFERENCES.md)
3. [`TRAINING_DATASET_INVENTORY.md`](./TRAINING_DATASET_INVENTORY.md)
4. [`MODEL_DATASET_ASSOCIATIONS.md`](./MODEL_DATASET_ASSOCIATIONS.md)
5. [`DATA_INTEGRITY_AUDIT.md`](./DATA_INTEGRITY_AUDIT.md)
6. [`MODEL_READINESS_MATRIX.md`](./MODEL_READINESS_MATRIX.md)
7. [`USER_DECISIONS_REQUIRED.md`](./USER_DECISIONS_REQUIRED.md)

The inventory is complete. No model training, migration, activation, or cleanup was started.
