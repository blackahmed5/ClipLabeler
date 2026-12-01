# Migration and Hash Verification

Date: 2026-12-01

## Database and settings

The protected source database was verified before copying and remained
read-only. An exact backup was made before rebasing any paths or starting the
application.

| Artifact | Size | SHA-256 | Result |
|---|---:|---|---|
| Protected source database, schema 7 | 1,683,456 bytes | `7e8a4c9d91af9474dc711744f2b4f309c50d31d74b57e9291627689e4363495e` | Source remained unchanged |
| Project pre-migration backup | 1,683,456 bytes | `7e8a4c9d91af9474dc711744f2b4f309c50d31d74b57e9291627689e4363495e` | Byte-identical to source |
| Project active database after path rebasing and schema migration | 1,695,744 bytes | `d248f4748d0d4aac9129ad8e95ffd2d9db7f7d52c9c26b03b7da4b87b2d499dc` | Schema 9; project-local source paths |
| AppData settings source and project settings copy | 32 bytes each | `625044d70a8dd16ae642aa308b910c0fdd54613869110476d964792188284f90` | Byte-identical; source removed after verification |

The active database is `data/clip_labeler.sqlite3`; the exact schema-7
pre-migration backup is
`data/backups/clip_labeler_pre_project_relocation.sqlite3`. Standard
`DatasetDatabase` migrations advanced the active copy from schema 7 to 9,
adding the `legacy_action_sample_reviews` and `managed_action_samples` tables.
Both new tables are empty.

All original database table row counts were preserved except the expected
`schema_migrations` count, which advanced from 7 to 9. Important records are:
1 dataset, 86 clips, 6 clip annotations, 1 frame annotation, 3 source videos,
84 provenance rows, 7 model suggestions, 4 suggestion decisions, 5 proposal
runs, and 3 export records. Fingerprints for clips, clip annotations, frame
annotations, suggestions, and suggestion decisions matched the pre-migration
backup exactly. The normal application startup advanced the active dataset's
taxonomy version reference from v1 to v2; annotation and correction rows were
unchanged.

All three active source-video paths and their metadata paths were rebased only
after same-name, size, and SHA-256 checks against `samples/`. The one existing
legacy WebM export was copied to `exports/legacy/` and its active
`video_exports.output_path` was rebased:

| Artifact | Size | SHA-256 |
|---|---:|---|
| Project legacy export | 283,277 bytes | `cdfc5aab5a2a6b417ab91b8e4343d582be7d1994e53beddba6183e7b6c367cb9` |

Two other export files referenced by the source database were already absent.
They were not fabricated; their historical records remain unchanged.

## Model files

Existing project-local models were rehashed; all four required model/checkpoint
and class-map files still match their verified source hashes:

| Project path | Size | SHA-256 |
|---|---:|---|
| `models/yolo/checkpoints/best.pt` | 22,523,946 bytes | `57449664aa24427c703770ae155a361da252f26be4840242aae95f3017df58ea` |
| `models/action/checkpoints/action_classifier.pth` | 44,805,003 bytes | `58624b3756c79fac0cb41dd94d36bea3533e69afe7359a2ac0187e9f45ce68ef` |
| `models/action/class_maps/action_class_map.json` | 294 bytes | `71e261be64fd6fca4a40a1647194c408b19f7caea53f63660065b9c8caa3947a` |
| `models/yolo/class_maps/yolo_class_map.json` | 822 bytes | `656830d404e28d5ffca1e10813f4f3565e76fefb0819fcfd9b31236e0e832b46` |
| `models/registry/model_manifest.json` | 3,858 bytes | `88ba518e126a632cc561a7d8158ad9bd7986c2438b5c02fd01303b6b3d8017c8` |

No checkpoint, class ordering, model architecture, confidence threshold, or
Action activation state was changed.
