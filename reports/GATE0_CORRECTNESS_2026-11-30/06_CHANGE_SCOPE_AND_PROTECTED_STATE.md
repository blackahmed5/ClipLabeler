# Gate 0.6 - Change Scope and Protected State

## Files changed for Gate 0

- `clip_labeler/model_targets.py` - version-aware model target lookup and task-to-dataset-kind mapping.
- `clip_labeler/read_only_audit.py` - registered target and stored contract validation, including detection-specific label handling.
- `clip_labeler/app.py` - training-export result validation and guaranteed callback cleanup.
- `clip_labeler/ui/taxonomy_widgets.py` - canonical Main Tag section name.
- `tests/clip_labeler/test_database.py` - schema-9 assertions and migration fixture isolation.
- `tests/clip_labeler/test_read_only_audit.py` - registered target and invalid contract regression cases.
- `tests/clip_labeler/test_video_workspace.py` - export, annotation, Main Tag ordering, clip selection, and disposal regression cases.

These files existed as untracked files in the pre-existing worktree; unrelated existing modifications and untracked files were preserved. No unrelated Girl Packer or NewAssetApp code was changed as part of Gate 0.

## Protected-state verification

Production database `clip_labeler/data/clip_labeler.sqlite3` was opened read-only after tests:

- `PRAGMA user_version`: **7**
- SHA-256: `7e8a4c9d91af9474dc711744f2b4f309c50d31d74b57e9291627689e4363495e`

Model files and class map were hashed after test completion and matched the values recorded during Phase 0:

| Artifact | SHA-256 |
|---|---|
| `ai/models/best.pt` | `57449664aa24427c703770ae155a361da252f26be4840242aae95f3017df58ea` |
| `ai/models/action_classifier.pth` | `58624b3756c79fac0cb41dd94d36bea3533e69afe7359a2ac0187e9f45ce68ef` |
| `ai/models/asset_classifier.pth` | `eb1251dade9293098e327f3e708bf92f0c5fc09c272c6cddb0f4f04f210ae6d2` |
| `ai/models/action_class_map.json` | `71e261be64fd6fca4a40a1647194c408b19f7caea53f63660065b9c8caa3947a` |

No production database, model, dataset, manifest, dependency/environment setup, or configuration was changed. No dataset export, model training, candidate activation, migration, or application launch was performed.

## Scope boundary

Gate 0 did not alter the dependency ownership map, isolation architecture, model registry paths, or data roots. The evidence and recommendations for those decisions remain in `reports/PHASE0_CRITICAL_FINDINGS_2026-11-30/`; they require a separate authorization before implementation.
