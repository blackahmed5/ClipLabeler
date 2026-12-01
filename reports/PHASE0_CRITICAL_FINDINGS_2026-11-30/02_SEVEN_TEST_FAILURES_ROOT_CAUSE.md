# 2. Seven Test Failures: Root Cause

## Reproduction

Ran only the seven named tests under `tests/clip_labeler/`, whose fixtures use temporary database paths and a temporary directory:

```text
7 failed in 10.27s
```

The failures reproduce. No production DB, source file, image, model, or project configuration was used as a test target.

## Individual findings

| Test | Result and mechanism | Test vs implementation | Real-workflow impact | Recommended fix / regression |
|---|---|---|---|---|
| `DatasetDatabaseIntegrationTests.test_fresh_migrations_apply_and_are_idempotent` (`tests/clip_labeler/test_database.py:64`) | Expects migration IDs and `user_version` only through 8. Current `_MIGRATIONS` in `clip_labeler/db.py` contains migration 9, `managed_action_sample_persistence`, creating `managed_action_samples` and its source/split index. Fresh temp DB correctly reports 1-9. | **Test stale**, migration 9 is a deliberate schema change. | No runtime failure. A false failing test blocks CI. | Update test to assert current migration 9 and its table/index; rerun idempotency against a fresh temp DB. Do not remove or renumber migration 9. |
| `DatasetDatabaseIntegrationTests.test_v3_migration_preserves_existing_v2_clip_and_annotation_rows` (`tests/clip_labeler/test_database.py:164`) | Builds a temporary DB from migrations 1-2, opens it with current code, then expects `PRAGMA user_version=8`; code correctly applies migrations 3-9 and returns 9. | **Test stale**. The production database is a separate matter and has not been migrated. | No runtime failure for migration logic shown; the test's final schema assertion is out of date. | Keep clip/annotation preservation assertions and expect version 9; also assert migration 9's managed-sample table exists while original records remain unchanged. |
| `VideoWorkspaceTests.test_disabling_developer_defers_page_disposal_until_callback_finishes` (`tests/clip_labeler/test_video_workspace.py:2559`) | Its successful fake worker returns `{"example_count": 0}`. `_training_export_completed` in `clip_labeler/app.py:4829` reads `result["path"]`, raising `KeyError` before `_schedule_developer_page_disposal()` at the end of the callback. Thus pending disposal never completes. | **Test double violates the worker's success contract**: actual `TrainingDatasetService._export_yolo_locked` returns `path`. **Implementation also lacks explicit malformed-result handling/final cleanup**, so the exception leaks and page cleanup stalls on an unexpected response. | Valid export result includes `path`; this test does not show a valid export is broken. A malformed worker result can still leave page state stale and raises uncaught in the Qt slot. | Give the success fake a valid `path`. Add a separate malformed-result test requiring an explicit UI error and `finally`-style worker/page cleanup; do not silently make a malformed response look successful. |
| `VideoWorkspaceTests.test_legacy_modifier_conflicts_are_visible_and_preserved_on_edit` (`tests/clip_labeler/test_video_workspace.py:1626`) | The test loads a conflict, then clicks Save without changing a field. `AnnotationEditor._save_annotation` returns when `has_unsaved_changes` is false; `_update_save_enabled` disables the button in that state. `set_clip` records the migrated display state as `_saved_state`. No signal is emitted and the test's `saved` list stays empty. | **Test setup is incomplete**: despite its name, it does not edit the annotation before saving. No-op save should not append an unnecessary revision. | The failure does not establish that an actual edit fails. The user must change a tag/modifier to create a revision. Preservation after a real edit remains to be explicitly tested. | Make a real unrelated/editable change before saving and verify the original revision remains unchanged and migration evidence persists. Add a separate assertion that unchanged Save is disabled/no-op. |
| `VideoWorkspaceTests.test_long_exports_run_without_blocking_the_gui_thread` (`tests/clip_labeler/test_video_workspace.py:2415`) | The mock `export_managed` returns only `{"example_count": 0}`. The success callback requires `path`, raising the same `KeyError`; the status remains “Preparing...” and no completion message appears. | **Test double is incomplete**, same callback-hardening concern as above. The real exporter returns `path`. | Valid worker contract is supported; malformed result handling is not robust. | Return the documented full result shape in the success-path fake; add a separate invalid-result test to ensure explicit failure reporting and controls/lifecycle cleanup. |
| `VideoWorkspaceTests.test_main_tag_groups_cover_canonical_tags_once_and_expand` (`tests/clip_labeler/test_video_workspace.py:1996`) | `MAIN_TAG_UI_SECTION_ORDER` has `"Girl Stimulation & Orgasm"` but `_MAIN_TAG_UI_GROUP_OVERRIDES` emits `"Girl Stimulation"`. `main_tag_selection_groups()` orders known names then appends unknown groups, so this group is appended rather than at its intended position and the tuple invariant fails. | **Implementation defect**: emitted group names and the ordering contract disagree. The test correctly catches the broken ordering invariant, although product wording should be confirmed. | The affected Main Tags appear in an unexpected/fallback section order; taxonomy IDs/labels are not rewritten. | Choose one canonical UI label and use it in the emitted group, section order, and parent hierarchy. Retain the canonical-tag coverage/order test and add an assertion for the affected group's position. |
| `VideoWorkspaceTests.test_mouse_annotation_selection_persists_without_code_entry` (`tests/clip_labeler/test_video_workspace.py:3273`) | The test creates a clip and selects its source, but never selects the clip in the Clip Browser. `_source_selected()` calls `_refresh_workspace_clips()` without a preferred clip; no current clip ID means `selected_id=None`; `ClipInspector.set_clip(None, ...)` hides the annotation editor. | **Test flow is incomplete** relative to the documented workflow: source and clip are selected separately. | Not a product bug on this evidence. The editor should remain hidden until a clip is selected; the README says the user selects source and clip when ready. | Click/select the created clip card before asserting editor visibility and mouse annotation behavior. Preserve a separate test that no clip means no active annotation editor. |

## Migration history decision

The source migration list has versions 1-9. Migration 8 is `legacy_action_sample_reviews`; migration 9 is `managed_action_sample_persistence`. The production DB at `clip_labeler/data/clip_labeler.sqlite3` is currently at `PRAGMA user_version=7` with rows 1-7 only. It does **not** contain either migration-8 review table or migration-9 managed sample table.

`DatasetDatabase.__init__` automatically calls `_migrate()`. Launching the application with the production path would apply pending migrations. It was intentionally not launched for this investigation.

**Important correction to the earlier health report:** its statement that the production DB had migrations 1-9 was incorrect. That count came from current source/test behavior, not a read-only query of the production DB.

## Priority

1. Reconcile test expectations with the current migration chain in isolated fixtures.
2. Fix the real Main Tag group-name/order mismatch.
3. Correct the two successful-export mocks and add malformed-result cleanup coverage.
4. Repair the two UI test flows so they perform the action they claim to test.
5. Before any application launch, back up and explicitly authorize migration of the v7 production DB.
