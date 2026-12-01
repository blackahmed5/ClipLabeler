# 07 — Regression Test Results

Executed with `.venv_clip_labeler\Scripts\python.exe`:

```text
265 passed
10 skipped
32 subtests passed
2 failed
```

The two failures are in legacy `ActionTrainingWorkflowTests` setup:

1. `test_all_nine_classes_in_both_splits_train_and_activate_a_candidate`
   - Attempted to write an uncreated temporary `action/class_maps` directory.
2. `test_candidate_activation_is_atomic_and_resolves_only_the_action_checkpoint`
   - Tried to patch legacy module `ai.model_registry`, which is absent from the independent project.

No candidate or training operation was allowed or executed as part of this migration. The migrated YOLO and Action technical smoke tests passed independently.
