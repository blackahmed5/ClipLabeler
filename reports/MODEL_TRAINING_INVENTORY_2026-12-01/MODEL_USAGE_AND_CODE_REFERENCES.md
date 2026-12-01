# Model Usage and Code References

## What the current application can invoke

| Model | Current code path | Invocation conditions | Interpretation |
|---|---|---|---|
| YOLO | `ModelInferenceService.suggest_clip()` and `ProposalGenerationService.generate_for_source()` resolve the registered checkpoint; the pipeline runs frame detection. | On demand from Developer Mode model suggestions or the AI proposal workflow; not loaded just by opening the app. | The current primary detection model. It proposes boxes/classes and groups `action_event` detections for review; it does not assign human annotations automatically. |
| Action CNN | `suggest_clip()` calls `action_crop_result()` only for a YOLO detection labelled `action_event`. | `inference.yaml` currently enables experimental inference; the input crop is converted BGR-to-RGB and classified only if the mode is not disabled. | Wired and conditionally invoked, but remains `experimental_unvalidated`; the crop input-format contract is false/unconfirmed. This is not a validated or activated production classifier. |
| Asset CNN | Registry and lazy loader exist; `classify_asset_result()` and a crop helper are implemented. | No current in-project application workflow call site was found that invokes the helper/classifier. | Not a model the current workflow uses. Its checkpoint and map are also missing from the project. |

The YOLO and Action runtime paths are relative to `model_root()` in [`runtime_paths.py`](../../clip_labeler/runtime_paths.py). The registry resolves them under the project `models/` directory. Missing Asset artifacts are therefore project-local missing files, not grounds for a substitute checkpoint.

## Database evidence (read-only)

The active project database was opened through SQLite read-only mode. It passed `PRAGMA integrity_check` (`ok`) and `PRAGMA foreign_key_check` returned zero violations.

- `model_suggestions` contains 7 records: 6 YOLO detection suggestions (`verified_contract`) and 1 Action-group suggestion (`experimental_unvalidated`).
- The Action record's current status is `corrected`. Its stored decision history is reviewer activity, not a measure of model accuracy.
- The database has 5 proposal-generation records: 2 completed, 2 cancelled, and 1 still marked `running` in the persisted row. This is a stored status only; this audit did not check processes or amend the record.
- All 7 model-suggestion checkpoint references and all 5 proposal-run checkpoint references contain the historical Girl Packer model path. The 84 clip-provenance JSON records also contain that historical path. These rows predate the current project-local runtime resolution; the audit did not rewrite or resolve those paths against the protected tree.

The stale database references are significant provenance and should not be mistaken for the current model path: present code resolves checkpoints through the project-local registry; older prediction/proposal rows retain their original reference strings. Current code writes the checkpoint path used for new suggestions into the database, so new records should be project-local.

## Relevant source

- [`app.py`](../../clip_labeler/app.py): Developer Mode entry point for explicit clip suggestions.
- [`inference.py`](../../clip_labeler/inference.py): YOLO detection, conditional Action crop inference, and suggestion persistence.
- [`proposals.py`](../../clip_labeler/proposals.py): review-only YOLO proposal generation; its pipeline call disables the Action classifier.
- [`pipeline.py`](../../clip_labeler/support/pipeline.py): lazy model loading, class-map checks, preprocessing, and result status.
- [`action_review.py`](../../clip_labeler/support/action_review.py): Action's experimental/disabled/verified mode gate.
- [`model_registry.py`](../../clip_labeler/support/model_registry.py): registered model definitions, classes, and local paths.

No model was loaded and no inference or training was run for this report.
