# 01 — Complete C: Model Inventory

Inventory scope: `C:\Users\asker\AppData\Local\ClipLabeler\` before cleanup.

The full tree contained only the following files:

| Relative path | Size (bytes) | SHA-256 | Classification |
|---|---:|---|---|
| `models\yolo\checkpoints\best.pt` | 22,523,946 | `57449664aa24427c703770ae155a361da252f26be4840242aae95f3017df58ea` | YOLO checkpoint |
| `models\yolo\class_maps\yolo_class_map.json` | 822 | `656830d404e28d5ffca1e10813f4f3565e76fefb0819fcfd9b31236e0e832b46` | YOLO class map |
| `models\action\checkpoints\action_classifier.pth` | 44,805,003 | `58624b3756c79fac0cb41dd94d36bea3533e69afe7359a2ac0187e9f45ce68ef` | Action checkpoint |
| `models\action\class_maps\action_class_map.json` | 294 | `71e261be64fd6fca4a40a1647194c408b19f7caea53f63660065b9c8caa3947a` | Action class map |
| `models\registry\model_manifest.json` | 3,303 | `32468d3fea9742b80dc540e4e7eb499cadf725852be64601bdcbc4f718f98375` | Model metadata/manifest |
| `settings.ini` | 32 | `625044d70a8dd16ae642aa308b910c0fdd54613869110476d964792188284f90` | User setting; not a model artifact |

The `temp` directory was empty. No candidate checkpoints, model configs, dataset files, training/validation/test splits, or additional model formats were present. The registry includes an Asset CNN spec, but no Asset checkpoint or class map existed in this Clip Labeler store; none was sourced or created.

The project source was searched for AppData model path use. Runtime code contains no hardcoded AppData model path. `LOCALAPPDATA` remains only in user-state path resolution for non-model state.

Historical reports from the earlier migration phase describe the then-current AppData storage. Those are historical records, not runtime configuration.
