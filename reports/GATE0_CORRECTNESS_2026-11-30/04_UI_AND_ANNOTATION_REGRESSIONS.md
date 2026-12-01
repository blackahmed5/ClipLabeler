# Gate 0.4 - UI and Annotation Regressions

## Main Tag section order

`clip_labeler/ui/taxonomy_widgets.py` emitted the group name `Girl Stimulation` while the canonical UI ordering and parent hierarchy used `Girl Stimulation & Orgasm`. The mismatch appended the section outside its intended position. The override now emits the canonical ordered label. `test_main_tag_groups_cover_canonical_tags_once_and_expand` asserts the exact section set and position.

**Risk: Medium; resolved.** Taxonomy IDs and stored annotation labels were not changed.

## Legacy modifier persistence test

`test_legacy_modifier_conflicts_are_visible_and_preserved_on_edit` previously clicked Save without changing a field, although the editor correctly treats unchanged state as a no-op. The test now makes a real edit before asserting that the historical modifier conflict and migration metadata survive the new annotation revision. This tests edit persistence rather than requiring a no-op save to create a revision.

**Risk: Medium test-validity issue; resolved.** No annotation data was edited outside disposable test fixtures.

## Mouse annotation selection

`test_mouse_annotation_selection_persists_without_code_entry` previously selected a source but not an individual clip. The inspector correctly remained hidden without a selected clip. The test now first asserts the hidden state, clicks the clip card, and then verifies annotation editing and persistence.

**Risk: Low test-flow issue; resolved.** The UI's requirement to select a clip is preserved.

## Developer Mode disposal

The deferred-disposal test now returns a valid export result and verifies that the page remains available while the worker is active, then is disposed after callback completion. The invalid-result and worker-error paths are covered separately by callback hardening tests.

**Risk: Medium lifecycle regression; covered.** No production UI or export was run.
