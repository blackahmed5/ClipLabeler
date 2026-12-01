# Migration from Girl Packer

## Roots

- Source reference: `F:\My Tools\New folder\Girl Packer1`
- Independent project: `F:\My Tools\New folder\ClipLabeler`

The Girl Packer source remains unchanged. No production database, model checkpoint, candidate, source video, or dataset was copied.

## Module ownership

- Application modules remain under `clip_labeler/`.
- Required model, inference, audit, temporal, logging, executable, YOLO, CNN, and Action taxonomy support is under `clip_labeler/support/`.
- Runtime and storage authority is under `clip_labeler/runtime_paths.py`.
- Configuration is `clip_labeler/config.json` plus `clip_labeler/inference.yaml`.
- Production imports do not use `ai`, `utils`, `tools`, or another application package.

## Migrated resources

Only directly required resources were copied: taxonomy JSON, Action taxonomy/candidate mappings, Vid-tag filename metadata, the Action class map, and application source/tests/reports.

## Future migration

1. Create and approve a backup/staging plan.
2. Migrate approved model metadata/checkpoints to the Clip Labeler model root.
3. Create the independent database through a separate migration workflow.
4. Select and migrate datasets only after separate approval.

## Launch and dependencies

See `README.md`. FFmpeg and FFprobe use configured/PATH executables only; no implicit Girl Packer executable search is used.
