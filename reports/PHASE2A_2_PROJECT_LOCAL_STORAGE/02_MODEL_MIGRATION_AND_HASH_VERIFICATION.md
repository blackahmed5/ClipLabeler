# 02 — Model Migration and Hash Verification

Each AppData model artifact was copied to the project-local `models/` path using a destination-side staging file. The staged file size and SHA-256 were verified before atomic publication. Source files were retained until project registry checks, inference smoke tests, negative fallback tests, and the safe regression suite passed.

| Artifact | Project-local destination | Bytes | SHA-256 | Result |
|---|---|---:|---|---|
| YOLO checkpoint | `models\yolo\checkpoints\best.pt` | 22,523,946 | `57449664aa24427c703770ae155a361da252f26be4840242aae95f3017df58ea` | Exact match |
| YOLO class map | `models\yolo\class_maps\yolo_class_map.json` | 822 | `656830d404e28d5ffca1e10813f4f3565e76fefb0819fcfd9b31236e0e832b46` | Exact match |
| Action checkpoint | `models\action\checkpoints\action_classifier.pth` | 44,805,003 | `58624b3756c79fac0cb41dd94d36bea3533e69afe7359a2ac0187e9f45ce68ef` | Exact match |
| Action class map | `models\action\class_maps\action_class_map.json` | 294 | `71e261be64fd6fca4a40a1647194c408b19f7caea53f63660065b9c8caa3947a` | Exact match |

The project manifest is `models\registry\model_manifest.json` (SHA-256 `88ba518e126a632cc561a7d8158ad9bd7986c2438b5c02fd01303b6b3d8017c8`). It records project-relative destination paths and verified hashes.

Only after all checks succeeded, the five old files (the four model artifacts and old manifest) were removed from AppData. No source checkpoints in Girl Packer were changed.
