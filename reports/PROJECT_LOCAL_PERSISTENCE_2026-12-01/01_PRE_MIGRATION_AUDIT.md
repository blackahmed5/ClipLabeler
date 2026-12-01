# Project-Local Persistence — Pre-Migration Audit

Audit date: 2026-12-01

## Scope and baseline

This audit was captured before copying persistent state into the Clip Labeler
repository. No database or settings copy had been made at this point. The
protected Girl Packer source project and its database were read only.

The active interpreter is
`.venv_clip_labeler\Scripts\python.exe`. The project already contains
`models/`, `samples/`, `reports/`, and `tests/`. The project-local `data/`,
`config/`, `logs/`, and `temp/` directories did not yet exist.

## AppData inventory

`C:\Users\asker\AppData\Local\ClipLabeler\` contained:

| Path | Size | SHA-256 / status |
|---|---:|---|
| `settings.ini` | 32 bytes | `625044d70a8dd16ae642aa308b910c0fdd54613869110476d964792188284f90` |
| `temp\` | 0 files | Empty directory |

The AppData `models/` directory had already been removed after the verified
Phase 2A.2 model migration. No model files remained in this AppData tree.

## Database source inventory

The Clip Labeler-owned source database is inside the protected project:

`F:\My Tools\New folder\Girl Packer1\clip_labeler\data\clip_labeler.sqlite3`

| Size | SHA-256 | SQLite `user_version` |
|---:|---|---:|
| 1,683,456 bytes | `7e8a4c9d91af9474dc711744f2b4f309c50d31d74b57e9291627689e4363495e` | 7 |

It contains 20 tables, one annotation dataset, 86 clips, 6 clip annotations,
3 source-video records, 84 clip-proposal provenance records, 7 model
suggestions, 5 proposal runs, and 3 video-export records.

All three active `source_videos.source_path` records point to the source
project's `samples\` directory. Each was matched to a same-named project-local
sample and its file SHA-256 and size agree with the database metadata:

| Clip Labeler sample | Size | SHA-256 |
|---|---:|---|
| `StepMilf Lauren Phillips & Lilly Hall DOUBLE TEAM Stepbro to get World Series Tickets - S9-E5 - Pornhub.com.mp4` | 252,022,134 | `43633b3197b85ecb8ca2bcdff8162ec165dcd1ecb85107a913fcc9b08c74f3b9` |
| `Lilly Hall & Freya Von Doom - my Girlfriend’s Stepmom is a Cop. Freeuse behind Bars! - Pornhub.com.mp4` | 195,999,955 | `5181a320596f3d3710108a04204b42196704bc10622d4160dc0177a985930ffc` |
| `Full Video - Hijab Hookup - Middle-Eastern Stepmom Suspected Her Husband Is Cheating Fucks Her Stepson As Payback.mp4` | 222,493,470 | `8fb4b41b7e55769e1858a28407755060fff2947f8789ec5b71ee5f32124d9aa4` |

Two recorded video-export files no longer exist at their historical
Girl Packer output paths; one exists and is 283,277 bytes. The existing
artifact is subject to output-hash verification before any project-local copy.

Model checkpoint and class-map references in suggestion/proposal records, plus
path strings embedded in proposal provenance and historical export metadata,
are retained historical provenance. The active source-video paths and any
available export artifact will be handled separately from those historical
references.

## Sample inventory

The existing project `samples/` tree contained 20 non-empty MP4 files totaling
6,074,159,897 bytes. Each file had a recorded SHA-256, opened with OpenCV, and
returned its first frame during the pre-migration inventory. No dataset was
created, rebuilt, or imported during this audit.

## Existing runtime-path baseline

Before this migration, model and managed-dataset paths were project-local, but
database, settings, log, and temporary paths still derived from the
user-state/AppData resolver. The app's video-import dialog opened without a
project sample starting directory.

The launcher already resolved the project from its script location and used
the unchanged `.venv_clip_labeler\Scripts\python.exe`.

## Protection and migration boundary

- The Girl Packer database and all source-project files remain unchanged.
- No Girl Packer dataset, Girl Packer model, NewAssetApp file, annotation, or
  correction history was moved or modified.
- No model training, Action activation, or candidate creation was performed.
- The database and settings are to be copied with source and destination hashes
  recorded; the source database will remain untouched.
