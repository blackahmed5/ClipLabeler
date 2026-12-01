# Phase 1.1 — All Skipped Tests Analysis

Date: 2026-11-30

## Summary

The earlier clean-install run reported **190 passed, 82 skipped, 4 deselected,
16 subtests passed**. Seventy-two skips were caused by a class-level requirement
for an excluded repository sample video, not by missing Python dependencies.

The test setup now creates a 30-second, 160x90 synthetic MP4 in a temporary
directory when the repository video is absent. It keeps the expected filename,
uses installed FFmpeg, preserves test assertions, and deletes the fixture at
class teardown. All 72 tests then ran successfully. The final safe suite
reported **263 passed, 10 skipped, 4 deselected, 32 subtests passed** after
adding a model-path regression test.

## The 72 original video-workspace skips

Each test below originally skipped with the same class setup reason:
`Repository sample video is unavailable.` This was a fixture-availability
guard, not an individual test failure.

```text
test_action_suggestion_filters_candidates_without_assigning_main_tag
test_add_clip_captures_current_player_position_and_preserves_playback
test_add_clip_uses_current_position_and_clamps_duration_and_source_end
test_affected_main_tag_sections_select_tags
test_all_pages_fit_target_and_minimum_window_sizes
test_annotation_editor_remains_hidden_without_selected_clip
test_annotation_selection_uses_shared_workspace_preview_and_inspector
test_batch_export_button_exports_only_checked_clip_ids
test_batch_export_status_shows_feeds_destination_before_worker_starts
test_boundary_validation_rejects_empty_short_and_out_of_source_intervals
test_browser_arrow_keys_navigate_visible_clips
test_browser_filters_all_review_states_and_empty_state
test_clearing_preview_releases_its_media_source
test_clip_inspector_tracks_unsaved_annotation_and_boundary_edits
test_close_requests_proposal_cancellation_and_waits_for_worker
test_close_waits_for_active_background_worker_before_database_cleanup
test_close_with_synthetic_unannotated_clip_is_not_reported_unsaved
test_collection_views_refresh_only_after_verified_persistence
test_dataset_inspector_refresh_preserves_version_and_sample_selection
test_dataset_inspectors_report_missing_root_without_creating_it
test_developer_disposal_waits_for_dataset_inspection_worker
test_developer_mode_navigation_persistence_and_fallback
test_disabling_developer_defers_page_disposal_until_callback_finishes
test_generate_proposals_worker_refreshes_timeline_and_clip_browser
test_generic_clothing_tags_are_visually_subgrouped_without_new_codes
test_grouped_main_tag_selector_saves_selection_from_group
test_historical_running_proposal_requires_explicit_restart
test_inference_runs_in_worker_with_thread_owned_database_connection
test_inspector_preview_shows_labels_lifecycle_and_editor_blocker
test_inspector_wheel_routes_to_nested_tag_list_or_inspector
test_interactive_proposal_cancellation_restores_controls
test_legacy_action_browser_preserves_split_and_previews_read_only_samples
test_legacy_modifier_conflicts_are_visible_and_preserved_on_edit
test_long_exports_run_without_blocking_the_gui_thread
test_main_tag_attributes_are_optional_through_save_and_reload
test_main_tag_dialog_selection_and_clear_mark_synthetic_clip_dirty
test_main_tag_groups_cover_canonical_tags_once_and_expand
test_main_tag_programmatic_restoration_does_not_mark_existing_annotation_dirty
test_main_tag_two_is_on_demand_and_owns_independent_attributes
test_main_window_opens_the_unified_clip_workspace
test_malformed_training_export_finishes_pending_developer_disposal
test_manual_proposal_creation_and_acceptance_persist
test_manual_proposal_default_is_ten_seconds_and_clamps_to_source
test_maximum_duration_setting_persists_and_updates_workspace
test_missing_managed_pools_and_legacy_indicators_are_distinct
test_mouse_annotation_selection_persists_without_code_entry
test_noop_annotation_save_does_not_create_revision
test_normal_startup_selects_default_dataset_without_reopening_work
test_persisted_dataset_root_override_is_restored_and_passed_to_both_inspectors
test_proposal_failure_restores_controls_and_allows_another_run
test_real_video_import_metadata_preview_seek_and_thumbnail_decode
test_selecting_browser_card_updates_timeline_preview_and_inspector
test_selection_lists_toggle_and_restore_values
test_shutdown_cancels_and_reaps_proposal_subprocess
test_single_export_failure_is_reported_without_success_fallback
test_single_export_quota_limited_collection_is_reported_separately
test_single_export_uses_directory_picker_and_previews_feeds_destination
test_tag_selection_dialog_fits_available_geometry
test_taxonomy_lists_enforce_required_tags_and_cardinality
test_timeline_renders_intervals_seeks_selects_and_edits_boundaries
test_timeline_zoom_scroll_rejected_filter_and_maximum_boundary_edit
test_training_export_callback_rejects_malformed_results_and_cleans_up
test_training_export_worker_exception_restores_controls
test_video_import_metadata_and_hash_run_in_a_worker
test_video_preview_clamps_explicit_playback_bounds
test_workspace_clip_selection_updates_shared_preview_position
test_workspace_preview_handles_missing_source_path
test_workspace_preview_pauses_when_navigating_to_settings
test_workspace_source_switch_updates_the_shared_preview
test_yolo_model_status_uses_registry_and_reports_missing_capabilities
test_yolo_training_dataset_audit_reports_blockers_before_any_training
test_yolo_training_readiness_audit_checks_temp_annotations_and_mapping
```

**Per-test classification:** all 72 had the same missing-sample skip at
`VideoWorkspaceTests.setUpClass`; none required a real model checkpoint or an
external legacy dataset to execute. The Action legacy-browser test creates
synthetic legacy samples in its own temporary directory. The YOLO status test
uses registry/fake-file behavior and does not execute a real checkpoint. The
class does require FFmpeg/FFprobe and the libx264 encoder to build its
disposable fixture. Those were available, and the final full-suite run passed
all 72 tests.

## The remaining 10 skips

These are the exact skip reasons confirmed by running the ten tests with
pytest's skip-reason output.

| Test(s) | Reason | Checkpoint / legacy data / executable / platform | Decision and safe alternative |
|---|---|---|---|
| `RealMediaIntegrationTests.test_repository_image_is_opened_and_decoded` | Repository sample JPG is unavailable. | No checkpoint. Requires a source image, not a legacy dataset or executable. Not platform-specific. | Expected while private source media is excluded. A generated temporary JPG can cover generic decode behavior, but would not verify the repository asset. |
| `RealMediaIntegrationTests.test_sample_video_metadata_frame_decode_and_webm_clip_export` | Repository sample video is unavailable. | No checkpoint. Requires source video and FFmpeg/FFprobe; these executables are present. | Expected until an approved source fixture is provided. A generated fixture must match the test's asserted 1920x1080/30.016-second metadata; a smaller synthetic clip is not an equivalent substitute. |
| `RealFeedbackAndDatasetIntegrationTests.test_batch_webm_export_writes_manifest_and_tracks_partial_failures` | Both repository sample videos are required. | No checkpoint. Requires two source videos and FFmpeg/FFprobe; no external managed/legacy dataset. | Expected. Could use tailored synthetic fixtures, but this was not validated for these source-specific integration assertions. |
| `RealFeedbackAndDatasetIntegrationTests.test_save_annotation_reuses_existing_revision_for_unchanged_label` | Both repository sample videos are required. | No checkpoint. Requires two source videos; no external legacy dataset. | Expected. Synthetic media is a safe future option if the test assertions remain meaningful. |
| `RealFeedbackAndDatasetIntegrationTests.test_explicit_review_of_unchanged_label_creates_superseding_revision` | Both repository sample videos are required. | No checkpoint. Requires two source videos; no external legacy dataset. | Expected. Synthetic media is a safe future option if the test assertions remain meaningful. |
| `RealFeedbackAndDatasetIntegrationTests.test_reviewing_historical_annotation_is_rejected` | Both repository sample videos are required. | No checkpoint. Requires two source videos; no external legacy dataset. | Expected. Synthetic media is a safe future option if the test assertions remain meaningful. |
| `RealFeedbackAndDatasetIntegrationTests.test_batch_webm_export_uses_selected_directory_feeds_folder` | Both repository sample videos are required. | No checkpoint. Requires two source videos and FFmpeg/FFprobe; no external legacy dataset. | Expected. Could use tailored synthetic fixtures, but this was not validated for these source-specific integration assertions. |
| `RealFeedbackAndDatasetIntegrationTests.test_separate_annotation_feedback_webm_and_model_specific_export` | Both repository sample videos are required. | No checkpoint. Requires two source videos and FFmpeg/FFprobe; no external legacy dataset. | Expected. Could use tailored synthetic fixtures, but this was not validated for these source-specific integration assertions. |
| `RealCheckpointInferenceTests.test_available_yolo_checkpoint_runs_on_sample_and_records_review_suggestions` | Clip Labeler-owned YOLO checkpoint is unavailable at the isolated model root. | Requires an approved checkpoint, source video, OpenCV, Ultralytics, and FFmpeg/FFprobe. Dependencies/executables are installed; no checkpoint or source video is present. | Expected. Keep skipped until an owner-approved checkpoint and fixture are provided. Do not substitute arbitrary weights or run inference in this phase. |
| `DatasetInspectionTests.test_symlink_crop_escape_is_not_opened` | Windows returned `WinError 1314` because symlink privilege is unavailable. | No checkpoint, legacy dataset, or external executable. Platform/permission-dependent. | Expected on this Windows account. Run the exact symlink case on a platform/account where symlinks are permitted; do not change system privileges for this verification. |

The nine media/model skips are expected consequences of intentionally excluding
source media and checkpoints. The symlink skip is an environment permission
constraint. None is caused by a missing Python dependency.

## Safe-suite exclusions

Four tests remained deselected because they perform Action model training,
candidate activation, or broad cleanup of worker directories. They were not
run in order to honor the Phase 1.1 safety boundary:

- `test_all_nine_classes_in_both_splits_train_and_activate_a_candidate`
- `test_candidate_activation_is_atomic_and_resolves_only_the_action_checkpoint`
- `test_abandoned_cleanup_does_not_remove_active_worker_directories`
- `test_abandoned_cleanup_removes_old_directories_only_for_dead_processes`

The full result and Gate 0 comparison are in
`05_TEST_COVERAGE_COMPARISON.md`.
