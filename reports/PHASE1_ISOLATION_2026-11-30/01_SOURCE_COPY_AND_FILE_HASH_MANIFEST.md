# 01 - Source Copy and File Hash Manifest

## Result

The independent project was created at `F:\My Tools\New folder\ClipLabeler`. The source working state was copied directly; Git clone/archive alone was not used.

The JSON inventory is `source_copy_manifest.json`, containing destination-relative paths, sizes, and SHA-256 values. It is regenerated after all source-separated edits and resource extraction.

## Included

- Clip Labeler Python source and UI
- Clip Labeler taxonomy resources
- Clip Labeler tests
- Gate 0 and Phase 0 reports
- Existing launchers and README, rewritten for the independent project
- Required extracted support modules

## Excluded

- `.venv_girlpacker` and all virtual environments
- Production SQLite database/WAL/SHM
- Source videos
- Legacy and managed training datasets
- Dataset manifests
- Model checkpoints
- Candidate checkpoints/activation state
- Application temporary directories and caches
