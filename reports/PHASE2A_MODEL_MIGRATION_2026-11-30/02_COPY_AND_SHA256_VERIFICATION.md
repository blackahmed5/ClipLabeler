# 02 — Copy and SHA-256 Verification

Atomic hash-verified copies were published into the independent Clip Labeler model root:

- `C:\Users\asker\AppData\Local\ClipLabeler\models`

| Destination | Source hash | Final hash | Size (bytes) | Result |
|---|---|---|---:|---|
| `yolo\checkpoints\best.pt` | `57449664aa24427c703770ae155a361da252f26be4840242aae95f3017df58ea` | `57449664aa24427c703770ae155a361da252f26be4840242aae95f3017df58ea` | 22,523,946 | Match |
| `action\checkpoints\action_classifier.pth` | `58624b3756c79fac0cb41dd94d36bea3533e69afe7359a2ac0187e9f45ce68ef` | `58624b3756c79fac0cb41dd94d36bea3533e69afe7359a2ac0187e9f45ce68ef` | 44,805,003 | Match |
| `action\class_maps\action_class_map.json` | `71e261be64fd6fca4a40a1647194c408b19f7caea53f63660065b9c8caa3947a` | `71e261be64fd6fca4a40a1647194c408b19f7caea53f63660065b9c8caa3947a` | 294 | Match |

A canonical 32-class YOLO class-map file was generated from `YOLO_CLASSES`:

- `yolo\class_maps\yolo_class_map.json`
- SHA-256: `656830d404e28d5ffca1e10813f4f3565e76fefb0819fcfd9b31236e0e832b46`

The independent manifest is at `C:\Users\asker\AppData\Local\ClipLabeler\models\registry\model_manifest.json`.
