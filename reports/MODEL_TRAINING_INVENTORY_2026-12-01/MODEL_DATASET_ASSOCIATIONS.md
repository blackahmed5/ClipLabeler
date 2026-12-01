# Model and Dataset Associations

## Association matrix

| Model | Stored model artifacts | Explicit project dataset association | Current dataset state | Provenance / boundary |
|---|---|---|---|---|
| YOLO | Local checkpoint and 32-class map | One draft DB record (`model_type=yolo`, target `yolo_detection_v1`) and the intended managed owner `models/datasets/yolo_action_event/` | Metadata-only record: no versions, labels, examples, YAML, images, or labels on disk. | The DB record points to an annotation dataset ID but has no materialized split or dataset manifest. Existing proposal/suggestion records preserve historical Girl Packer checkpoint references. |
| Action CNN | Local checkpoint and nine-class map; identical duplicate class-map resource under package resources | Intended managed owner `models/datasets/action_group_classifier/`; optional legacy ImageFolder at `<dataset root>/action_classifier_data/` | Both managed and legacy data locations are absent/empty; database managed-sample and legacy-review counts are zero. | Managed code associates Action crops with source-video/frame/annotation evidence. No such sample manifests or images were found. Existing one Action suggestion is experimental and currently corrected. |
| Asset CNN | Checkpoint and class map absent | No current dataset record or populated task dataset found | No checkpoint, class map, sample files, or training metadata found. | Registry metadata describes an Asset task, but no current app call site or source dataset was found. |

## Dataset record detail

The single database training-dataset record is a draft YOLO object-detection target with 32 labels and `target_id=yolo_detection_v1`. Its annotation-dataset link is metadata only in the current training inventory: there are no training labels, examples, versions, or disk exports attached to it. A target contract marked ready for export is not the same as a present, validated, trainable dataset.

## Historical model provenance

Existing model-suggestion and proposal provenance rows identify Girl Packer checkpoint paths. This report treats those values as historical database strings only. It did not inspect the referenced external files, import any external dataset, or change stored provenance.

## Ownership conclusion

Current code defines separate storage owners for YOLO action-event data and Action-group data. The filesystem evidence shows neither owner currently contains data. There is no basis to associate the 20 sample videos with either training dataset, infer labels, or manufacture split assignments. No Girl Packer training data was imported.
