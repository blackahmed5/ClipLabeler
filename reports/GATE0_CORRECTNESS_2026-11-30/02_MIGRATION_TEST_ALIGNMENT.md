# Gate 0.2 - Migration Test Alignment

## Status

**Resolved in isolated database tests. No production migration was run.**

## Migration history

The current source migration chain is versions 1 through 9. Migration 8 is `legacy_action_sample_reviews`; migration 9 is `managed_action_sample_persistence`, which adds the managed Action sample persistence schema. The production database remains at `user_version=7`; it has not received migrations 8 or 9.

The previous tests incorrectly expected a current fresh database and an upgraded v3 fixture to stop at version 8. The implementation and migration history were correct; those expectations were stale.

## Changes and evidence

`tests/clip_labeler/test_database.py` now verifies against version 9, including:

- Migration IDs 1-9 and `PRAGMA user_version=9` on a fresh fixture.
- The migration-9 managed sample table, source/split index, and foreign keys.
- Idempotent migration and preservation of existing fixture rows.
- A v3-to-current migration preserving the legacy clip and annotation rows.
- A fixture-path assertion that prevents the test database from resolving to the application database path.

The additional stale v8 expectation found in the same migration test module was also updated. The suite passed these tests on disposable databases.

## Safety and risk

**Risk: Critical if an application startup is allowed to migrate production without a planned backup.** No migration source was altered to satisfy the old expectations. No production launch or migration occurred. The production database must remain a v7 database until a separately approved, backed-up migration procedure is defined.
