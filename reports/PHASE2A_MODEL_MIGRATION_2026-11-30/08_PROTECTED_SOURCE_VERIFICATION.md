# 08 — Protected Source Verification

## Girl Packer source models

All original hashes remain unchanged:

| Artifact | Hash | Match |
|---|---|---|
| `ai\models\best.pt` | `57449664aa24427c703770ae155a361da252f26be4840242aae95f3017df58ea` | Yes |
| `ai\models\action_classifier.pth` | `58624b3756c79fac0cb41dd94d36bea3533e69afe7359a2ac0187e9f45ce68ef` | Yes |
| `ai\models\action_class_map.json` | `71e261be64fd6fca4a40a1647194c408b19f7caea53f63660065b9c8caa3947a` | Yes |

## Production database

- Path: `F:\My Tools\New folder\Girl Packer1\clip_labeler\data\clip_labeler.sqlite3`
- Baseline and post-migration SHA-256: `7e8a4c9d91af9474dc711744f2b4f309c50d31d74b57e9291627689e4363495e`
- `PRAGMA user_version`: 7 before and after
- Read-only access was used
- No migration or database write was executed

No dataset, training data, video, export, or legacy asset-writing path was used.
