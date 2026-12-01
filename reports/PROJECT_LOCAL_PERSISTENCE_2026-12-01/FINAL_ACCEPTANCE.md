# Final Acceptance — Project-Local Persistent Storage

Date: 2026-12-01

## Acceptance status

**Accepted for the project-local persistence and sample-integration scope.**
Clip Labeler now resolves its default persistent state, models, managed
datasets, samples, logs, and temporary files from its own project root on F:.
The app starts with the required `.venv_clip_labeler\Scripts\python.exe`.

## Acceptance checklist

| Requirement | Result |
|---|---|
| Database copied into the project with exact pre-migration backup | Pass |
| Project settings copied and hash-verified | Pass |
| Active video-source paths point to verified project samples | Pass |
| Existing model and class-map hashes still match | Pass |
| Default database/settings/log/temp/sample/model roots are project-local | Pass |
| AppData, XDG, and current-directory overrides cannot redirect state | Pass |
| Import dialog defaults to project `samples/` and still permits external selection | Pass |
| Sample discovery, hashes, and representative frame reads verified | Pass |
| Project interpreter and GUI startup verified | Pass |
| Safe regression suite | Pass: 254 passed, 2 skipped, 32 subtests |
| AppData Clip Labeler files safely removed after verification | Pass |
| Protected Girl Packer database unchanged | Pass |
| Training, Action activation, and candidate creation avoided | Pass |

## Final project storage

The active database is schema 9 at `data/clip_labeler.sqlite3`; the original
schema-7 byte-identical copy is retained at
`data/backups/clip_labeler_pre_project_relocation.sqlite3`. Settings are in
`config/settings.ini`, logs in `logs/`, temporary work in `temp/`, samples in
`samples/`, models in `models/`, and the one verified legacy export in
`exports/legacy/`.

All original user-data table counts were preserved. Clips, clip annotations,
frame annotations, suggestions, and suggestion-decision rows match the
pre-migration backup by fingerprint. Three active source-video paths were
updated only after content-hash matching. One extant legacy export was
verified and copied; two missing historical export files were not fabricated.

The source Girl Packer database remains byte-identical. No Girl Packer
database, dataset, model, or project file was written. The exact
`C:\Users\asker\AppData\Local\ClipLabeler\settings.ini` was copied and hash
verified before deletion. Its empty `temp\` directory and now-empty
ClipLabeler AppData directory were removed. Final inventory under that
ClipLabeler AppData path: **no files; directory absent**.

## Known historical/non-blocking items

- Historic model/proposal/export metadata retains original external path
  strings for provenance. They are not active model/source resolution paths;
  details are in the path-reference audit.
- Two prior export records point to files that no longer exist. Their records
  are preserved and no replacement files were fabricated.
- The optional Asset classifier has no project-local checkpoint or class map
  and is reported unavailable at its project-local registry paths. It does not
  fall back to another project or checkpoint.
- Action remains `experimental_unvalidated`; technical loading does not imply
  semantic validation.

No further phase was started.
