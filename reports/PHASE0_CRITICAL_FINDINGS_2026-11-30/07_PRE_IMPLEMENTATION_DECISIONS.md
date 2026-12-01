# 7. Pre-Implementation Decisions

## Confirmed findings and resolutions

| Finding | Risk | Decision/specification |
|---|---|---|
| Dataset `6236ffd490c74e799803e72d4810adfd` stores `kind=object_detection`, `target_id=yolo_detection_v1`, status `draft`; has zero examples/versions/exports and matching target version. | High audit false-positive | Keep the row unchanged. Make the validator target-registry-aware; never coerce object detection into a classification kind. |
| Production DB is schema version 7, source supports migrations 1-9. Migrations 8/9 are not applied. | Critical data-operation risk | Do not launch or migrate until an explicit, backed-up migration window. Future migration must run on approved backup/test copy first, then production with integrity and app-version checks. |
| Two migration tests expect 8 while current migrations contain 9. | Medium CI correctness | Update tests to the current migration contract, including schema-9 table assertions; do not alter migration history to satisfy stale tests. |
| Export callbacks are tested with fake results missing required `path`. | Medium | Fix the fake success payload and add explicit invalid-result/error cleanup coverage. Preserve visible failures; do not success-fallback. |
| Modifier test saves without changing a field. | Medium test validity | Make a real edit before asserting append-only migration preservation; separately verify no-op Save creates no revision. |
| Main Tag emitted group and order constant disagree. | Medium UI defect | Confirm canonical user-facing name and align emitted groups, order, and hierarchy. |
| Mouse annotation test selects source but not clip. | Low test validity | Select a Clip Browser card before asserting inspector/edit behavior. |
| Dataset default path resolves to missing repository-root `ai/datasets`; legacy datasets are nested under `clip_labeler/ai/datasets`. | Critical discoverability/data path | Choose the canonical Clip Labeler storage root before any collection. Do not move legacy files; provide explicit, read-only path selection/migration plan. |
| Action data has 60 numeric filename-prefix groups crossing train/val (489 files), without a documented prefix contract or source map. | Critical suspected leakage | Block claims of source-independent validation. Recover source index or treat as unverified. Human review alone does not establish split isolation. |
| YOLO label has one zero-width class-5 box; train has no `location_bar`. | High | Review the box against source frame; collect valid train examples with provenance; never edit/move legacy labels automatically. |
| YOLO checkpoint registry says metadata 8.3.204 but installed Ultralytics is 8.0.186. Action crop format is explicitly experimental. | High compatibility | Verify each checkpoint in an isolated runtime before migration; no claim of compatibility from file presence alone. Preserve Action experimental gate unless contract is verified. |
| No current managed dataset versions, no eligible verified Action frames, only one unverified `location_office` frame annotation. | High readiness | Do not run export/collection. First complete annotation verification and managed-root selection. |

## Recommended implementation order and dependencies

### Gate 0 — Correctness and safety specification

- Implement validator support for the registered detection target.
- Reconcile tests with migrations 1-9.
- Fix Main Tag UI ordering.
- Harden export-result validation/cleanup and correct its tests.
- Correct the two incomplete GUI test flows.
- Document that current production DB is v7 and obtain explicit authorization/backup for migrations.

**Depends on:** owner approval of the user-visible Main Tag section label and DB migration plan.

**Acceptance:** targeted tests pass using temporary DBs only; read-only validation accepts the existing YOLO draft; malformed async results surface an error and finish lifecycle cleanup.

### Gate 1 — Isolation boundary

- Establish dedicated Clip Labeler environment/requirements and launcher root.
- Separate config/settings/model/dataset/temp/DB path authorities.
- Remove implicit root `ai/` / `utils/` imports through owned adapters.

**Depends on:** decisions on separate repository/distribution, target roots, and third-party dependency set.

**Acceptance:** run from an environment without Girl Packer/NewAssetApp paths; import graph stays within Clip Labeler and approved third-party modules.

### Gate 2 — Model and data verification

- Confirm YOLO library/checkpoint compatibility, class map and BGR/letterbox contract.
- Confirm Action state-dict compatibility and crop contract; retain experimental status until verified.
- Establish source-ID mapping for legacy Action/Yolo samples or exclude source-uncertain samples from claims.
- Select explicit managed dataset root.

**Depends on:** Gate 1 and owner model-ownership approval.

**Acceptance:** source-group audit has no cross-split overlap; semantic labels have human review evidence; all artifact hashes and manifests match.

### Gate 3 — Managed datasets and application completion

- Create new managed YOLO versions only from reviewed frame annotations.
- Collect complete three-crop Action groups only from verified annotations/detections.
- Require class/source-group coverage and explicit export approval.
- Add cancellation, recovery, result-shape, model compatibility, and export interruption tests.

**Depends on:** Gates 0-2 and explicit authorization to write managed dataset versions.

**Acceptance:** manifest/database/file receipts reconcile, split grouping is source-based, no training occurs without separate authorization.

## Unresolved questions requiring owner evidence

1. Is the numeric first filename component in legacy Action data a stable source-video identifier? Is there an original CSV/database/source manifest to verify it?
2. Should the canonical storage root be a new user-selected external data directory, or should the current nested legacy tree remain the read-only source while new managed versions use another root?
3. Which user-facing Main Tag group label is intended: `"Girl Stimulation"` or `"Girl Stimulation & Orgasm"`?
4. Should YOLO and Action checkpoints be owned by Clip Labeler, and are their licenses/provenance cleared for independent distribution?
5. Should Asset CNN remain outside Clip Labeler? Current call-site evidence says it is not used by Clip Labeler workflows.
6. Is the v7 production database ready for migrations 8-9 after backup and staged validation? No migration was performed here.
7. Can a source index map the three DB source records and the legacy datasets to stable video hashes? Current legacy dataset files do not establish that mapping.

## Explicit non-actions

No source, test, database, dataset, model, dependency, environment, manifest, or application configuration was changed. No training, dataset export, dataset collection, GUI launch, or migration was run. Await explicit approval before implementation or data operations.
