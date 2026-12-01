# Gate 0.5 - Test Results and Isolation

## Results

- Before implementation, the seven originally reported tests reproduced as **7 failed**.
- Focused Gate 0 regression run: **34 passed, 3 subtests passed**.
- Complete read-only audit test module: **12 passed**.
- Final safe Clip Labeler suite, after the last regression test: **271 passed, 1 skipped, 4 deselected, 32 subtests passed** in 367.47 seconds.
- `git diff --check` completed without whitespace errors. Git emitted line-ending conversion warnings for pre-existing files; no such warning was treated as a test failure.

## Skip and exclusions

The one skipped test was `tests/clip_labeler/test_dataset_inspection.py:939`. It requires creating a symlink; Windows returned `WinError 1314` because the process lacked the required privilege.

Four tests were deliberately deselected to honor the read-only/safety boundary:

- `test_all_nine_classes_in_both_splits_train_and_activate_a_candidate` (trains and activates a candidate).
- `test_candidate_activation_is_atomic_and_resolves_only_the_action_checkpoint` (activates a candidate).
- `test_abandoned_cleanup_does_not_remove_active_worker_directories` and `test_abandoned_cleanup_removes_old_directories_only_for_dead_processes` (exercise broad cleanup against the application temp root).

## Isolation safeguards

The test run used disposable `LOCALAPPDATA` and `YOLO_CONFIG_DIR` directories, disabled bytecode and pytest cache writes, and patched application startup cleanup to a no-op so existing app temp data could not be removed. The two test-owned temporary roots were removed after the runs. Tests that could train, activate models, or perform broad temp cleanup were not run.

The one remaining skip and four deselections are environment/safety constraints, not weakened or deleted tests. No test was skipped to conceal a failure.
