# 6. Isolation Architecture Comparison

## Options

| Architecture | Development effort | Risk | Maintainability | Model compatibility | Tests | Future deployment | Ownership |
|---|---|---|---|---|---|---|---|
| **A. Separate environment/distribution; retain selected generic modules** | Low-Medium | Medium: generic package boundaries and root config/path assumptions can remain hidden | Medium if retained code is vendored/versioned; poor if imports continue to reach Girl Packer | Good only if checkpoint, class maps and preprocessing stay pinned | Needs contract tests at boundary | Good as a first installable desktop build | Partial; ownership remains mixed |
| **B. Independent repository and owned code/models/config/DB/dependencies** | High | High migration/rebase effort up front; low cross-project runtime coupling afterward | Best long term; clean releases and ownership | Strong if migration is hash/contract gated; large initial verification burden | Independent, hermetic suite | Best for standalone distribution | Complete |
| **C. Hybrid migration toward B** | Medium, staged | Lowest practical transition risk; temporary dual ownership is a known risk | Improves each phase; requires explicit sunset dates for adapters | Can preserve exact contracts while path authority is consolidated | Allows contract tests before each extraction | Supports early independent testing and later packaging | Target is full ownership; interim carefully bounded |

## Recommendation

Choose **C as the implementation sequence and B as the end state**.

This avoids a risky all-at-once move of code, checkpoints, and data. First create an isolated runtime and an owned path/registry boundary while leaving existing artifacts untouched. Then extract the specific required legacy modules behind behavior-preserving tests. Once inference, database, and dataset contracts pass in isolation, establish the separate Clip Labeler repository/distribution and retire legacy imports. Do not treat A as the final architecture: a new venv cannot isolate models, paths, Python imports, config, or release cadence if it still imports root `ai/` and `utils/`.

## Required target boundary

```text
ClipLabeler/
  .venv_clip_labeler/
  clip_labeler/                 # owned UI, DB, media, workflows
  clip_labeler_ai/              # owned contracts, inference adapters, mappings
  ai/models/                    # only approved Clip Labeler model artifacts
  ai/datasets/                  # explicit configured managed root
  data/                          # app DB/backups policy
  temp/                          # app-owned temporary data
  tests/
  requirements-clip-labeler.txt
  run_app.ps1
```

The target must not use a parent repository `config.yaml`, root `ai/`, root `utils/`, `.venv_girlpacker`, or a `GirlPacker` path namespace as an implicit fallback.

## Staged plan

1. **Phase 0 decisions:** accept the target-kind validator fix, correct test contracts and ordering defect, acknowledge production DB schema 7, settle configured dataset root and model ownership policy.
2. **Runtime isolation:** create a separately managed environment/dependency manifest and launcher. No external package installation is authorized by this report.
3. **Storage/config boundary:** define Clip Labeler package root, database path, settings namespace, temp root, model root, dataset root, and executable resolution. Read-only diagnostics must display these before operations.
4. **Legacy adapter extraction:** move only required generic contracts/utilities, one at a time, retaining class/box/preprocessing semantics. Avoid broad `ai` package copying.
5. **Model ownership:** validate checkpoint hashes/maps/preprocessing in the isolated runtime, then explicitly migrate approved YOLO and Action assets; retain a reversible Action activation/restore and add YOLO candidate/restore only if required.
6. **Independent release:** prove tests and launcher work without Girl Packer/NewAssetApp directories; then make Clip Labeler its own repository or independently versioned distribution.

## Acceptance criteria

- Clean installation and launch using only the Clip Labeler root and its own interpreter.
- No Clip Labeler runtime import or path-resolution dependency on root Girl Packer modules.
- No `PYTHONPATH`/CWD dependency; all roots displayed and explicit.
- Hash-identified models and exact class-map/preprocessing contracts pass real loading/inference checks in a disposable test context.
- Temporary DB/dataset tests and smoke tests leave production artifacts untouched.
- Girl Packer and NewAssetApp remain independently launchable and their environments/paths unchanged.
