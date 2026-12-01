# Clip Labeler Phase 1.1 — Final Runtime Verification

Date: 2026-11-30

## Decision

**Phase 1.1 runtime verification: PASS, with stated limitations.**

Clip Labeler runs from its dedicated Python 3.11.9 environment, all 45
application modules import from the standalone project, its diagnostics and
GUI use isolated storage, and the maximum safe suite passed. No operation
used the original Girl Packer production database, models, or datasets.

This report does **not** authorize Phase 2. Stop here and wait for explicit
owner approval.

## Acceptance results

| Requirement | Result |
|---|---|
| Dedicated interpreter and dependency integrity | Pass; Python 3.11.9, dedicated prefix, `pip check` clean |
| Runtime import independence | Pass; 45 package modules imported from standalone project |
| No parent `ai/`, `utils/`, `tools/`, Girl Packer, or NewAssetApp imports | Pass |
| Database/settings/log/temp/model/dataset path separation | Pass |
| Inference/checkpoint path resolution | Pass; registry-relative paths use the isolated model root |
| FFmpeg and FFprobe discovery | Pass; external PATH locations recorded |
| Safe test suite | Pass; 263 passed, 10 skipped, 4 deselected, 32 subtests passed |
| GUI startup/workspace/shutdown | Pass; disposable database only, no models loaded |
| Original database/model protection | Pass; hashes match recorded values and DB remains schema v7 |
| Full source dataset cryptographic comparison | Limited; no pre-phase full-tree hash baseline exists |
| Actual checkpoint inference compatibility | Not verified; no standalone checkpoint was available |

## Final test result

```text
263 passed, 10 skipped, 4 deselected, 32 subtests passed in 160.03s
```

Seventy-two skips from the earlier clean-install run were eliminated by
generating and cleaning up a synthetic video fixture, without changing their
assertions. The remaining skips are nine real-media/model tests that require
excluded source inputs or a checkpoint, and one Windows symlink test blocked
by `WinError 1314`. The final count also includes a regression test that
verifies inference and class-map paths use the isolated model root. The four
deselections avoid training, candidate
activation, and broad cleanup operations.

## Confirmed path and integrity facts

- Dedicated interpreter:
  `F:\My Tools\New folder\ClipLabeler\.venv_clip_labeler\Scripts\python.exe`
- Standalone application root:
  `F:\My Tools\New folder\ClipLabeler`
- Runtime storage roots resolve under `CLIP_LABELER_HOME` (or its independent
  per-user default); no Girl Packer database fallback was observed.
- Relative inference and initial YOLO-training checkpoint paths resolve under
  the isolated model root; a regression test covers all three model types and
  both class maps.
- Original DB SHA-256:
  `7e8a4c9d91af9474dc711744f2b4f309c50d31d74b57e9291627689e4363495e`
- Original DB `user_version`: `7`
- Original model hashes match the values listed in
  `07_ORIGINAL_PROJECT_PROTECTION.md`.
- The standalone model root is empty; checkpoints were not migrated.

## Remaining risks and follow-up gates

1. **Model compatibility:** the registry records YOLO checkpoint metadata
   version 8.3.204, but the independent environment has Ultralytics 8.0.186.
   The path-resolution defect is fixed, but no checkpoint was loaded;
   compatibility must be established with an approved model before enabling
   inference.
2. **Real-media integration:** source videos/JPGs were intentionally excluded.
   The skipped tests should remain skipped until approved fixtures are
   available or individually receive isolated synthetic fixtures that preserve
   their asserted behavior.
3. **Windows symlink:** the symlink escape test needs a permitted symlink
   environment. No privilege change was made.
4. **Dataset integrity evidence:** the original dataset trees were not written
   by this work, but there is no complete pre-Phase-1 hash baseline to prove
   byte-for-byte equality.
5. **Editor import scan:** Pylance reported a broad-workspace unresolved
   `build_proposal`; no such Clip Labeler source import exists, and the
   dedicated-interpreter import sweep passed.
6. **Environment cache cleanup:** only generated `__pycache__` directories,
   including those within the user-created venv, were removed; package source
   and installed versions were not changed. This is disclosed in
   `07_ORIGINAL_PROJECT_PROTECTION.md`.

## Owner action

Review the eight reports in this directory. Do not migrate models, databases,
or datasets and do not start Phase 2 until the owner explicitly approves the
next phase.
