# Data Integrity Audit

## Checks performed

- Read-only inventory of model files, relevant metadata/configuration, dataset roots, project image files, and data-like manifests. Excluded `.venv_clip_labeler`, `.git`, `.pytest_cache`, and `__pycache__`.
- Read-only SQLite access to `data/clip_labeler.sqlite3`; `PRAGMA integrity_check` returned `ok`; `PRAGMA foreign_key_check` returned zero violations.
- SHA-256 calculation for current project model checkpoints and class maps.
- YOLO checkpoint ZIP CRC scan; it reported no corrupt entry.
- Read-only model manifest parsing and registry path resolution. All registered checkpoint paths resolve under the project `models/` root; Asset paths resolve locally but are missing.

## Hash results

| Artifact | SHA-256 | Result |
|---|---|---|
| `models/yolo/checkpoints/best.pt` | `57449664aa24427c703770ae155a361da252f26be4840242aae95f3017df58ea` | Matches manifest and previously recorded migration/source digest. |
| `models/yolo/class_maps/yolo_class_map.json` | `656830d404e28d5ffca1e10813f4f3565e76fefb0819fcfd9b31236e0e832b46` | Matches manifest and previously recorded migration/source digest. |
| `models/action/checkpoints/action_classifier.pth` | `58624b3756c79fac0cb41dd94d36bea3533e69afe7359a2ac0187e9f45ce68ef` | Matches manifest and previously recorded migration/source digest. |
| `models/action/class_maps/action_class_map.json` | `71e261be64fd6fca4a40a1647194c408b19f7caea53f63660065b9c8caa3947a` | Matches manifest and previously recorded migration/source digest. |
| `clip_labeler/support/resources/action_class_map.json` | `71e261be64fd6fca4a40a1647194c408b19f7caea53f63660065b9c8caa3947a` | Exact hash duplicate of the registered Action class map. |

The manifest itself was read and parsed; its SHA-256 at audit time was `88ba518e126a632cc561a7d8158ad9bd7986c2438b5c02fd01303b6b3d8017c8`. No manifest was rewritten.

## Dataset integrity and limitations

There are no current project-local dataset images or dataset manifests to validate for readability, hash coverage, label syntax, class distribution, split leakage, duplicate samples, or source-file provenance. The two task-specific managed dataset directories are empty, and the active legacy Action ImageFolder is absent. Consequently, no data integrity claim is made for historical dataset contents described in old documentation.

The YOLO training metadata row has no versions, labels, or examples. The database-level integrity result does not establish that model suggestion semantics, labels, or historical external checkpoint paths are valid.

## Non-actions

The audit did not open or deserialize model weights for prediction, run model or training code, inspect the Girl Packer/NewAssetApp trees, verify whether old DB references still exist externally, or modify any database/model/source/dataset files. Technical-load/synthetic-inference statements are taken from the project manifest's existing verification metadata, not newly executed here.
