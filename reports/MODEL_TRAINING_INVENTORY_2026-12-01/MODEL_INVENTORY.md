# Model Inventory

Audit date: 2026-12-01  
Scope: files inside the Clip Labeler project only. This is an inventory, not a model load, inference run, training run, or migration.

## Registered models and artifacts

| Model | Registry task | Project checkpoint | Checkpoint SHA-256 | Class map | Class-map SHA-256 | State |
|---|---|---|---|---|---|---|
| YOLO | Object detection, 32 classes | `models/yolo/checkpoints/best.pt` (22,523,946 bytes) | `57449664aa24427c703770ae155a361da252f26be4840242aae95f3017df58ea` | `models/yolo/class_maps/yolo_class_map.json` | `656830d404e28d5ffca1e10813f4f3565e76fefb0819fcfd9b31236e0e832b46` | Present; manifest records technical load and synthetic inference verification. Semantic validation is not recorded. |
| Action CNN | Action-group classification, 9 classes | `models/action/checkpoints/action_classifier.pth` (44,805,003 bytes) | `58624b3756c79fac0cb41dd94d36bea3533e69afe7359a2ac0187e9f45ce68ef` | `models/action/class_maps/action_class_map.json` | `71e261be64fd6fca4a40a1647194c408b19f7caea53f63660065b9c8caa3947a` | Present; manifest records strict state-dict loading and synthetic inference verification. `inference_state` remains `experimental_unvalidated`; crop format remains unconfirmed. |
| Asset CNN | Single-label asset classification, 26 classes | Expected at `models/asset/checkpoints/asset_classifier.pth` | Missing | Expected at `models/asset/class_maps/asset_class_map.json` | Missing | Registered placeholder; checkpoint and class map are absent. |

The action map at `clip_labeler/support/resources/action_class_map.json` is byte-identical to the registered Action map (same SHA-256). It is a duplicate code resource, not another trained model.

## Model metadata and input contracts

The project manifest is [`models/registry/model_manifest.json`](../../models/registry/model_manifest.json). The runtime model settings are in [`clip_labeler/inference.yaml`](../../clip_labeler/inference.yaml).

- **YOLO:** Ultralytics YOLO, 32 classes, variable `H x W x 3` `uint8` BGR input, native Ultralytics letterbox preprocessing. The manifest records metadata version 8.3.204 and installed runtime version 8.0.186, with technical load/synthetic inference verified and semantic validation not performed.
- **Action:** torchvision ResNet-18 state dict, nine outputs, `224 x 224` RGB input, `Resize(256)`, `CenterCrop(224)`, `ToTensor`, ImageNet normalization. Its prediction state is explicitly experimental and the detector-crop equivalence is unconfirmed.
- **Asset:** registry metadata describes a torchvision ResNet-18 and 26 outputs, but the corresponding project checkpoint and map were not found.

## File-format search

The project scan, excluding `.venv_clip_labeler`, `.git`, `.pytest_cache`, and `__pycache__`, found exactly two model-weight files: the YOLO `.pt` and Action `.pth` above. No `.ckpt`, `.onnx`, `.safetensors`, `.pb`, `.tflite`, `.engine`, or Darknet `.weights` artifacts were found. No candidate checkpoint or Action activation-state file/directory was found under `models/action/`.

The YOLO checkpoint is a readable ZIP-format PyTorch archive; its CRC test returned no bad entry. The manifest records prior technical load and synthetic inference checks for both present checkpoints. No model was loaded or inference executed as part of this audit.

## Scope and caveats

This report covers project-local files, not model files in Girl Packer, NewAssetApp, or other trees. Source-location strings in the manifest and historical database rows are provenance, not additional files inventoried here. Hashes above describe the current project-local files.

Code references: [`model_registry.py`](../../clip_labeler/support/model_registry.py), [`runtime_paths.py`](../../clip_labeler/runtime_paths.py), [`cnn_model.py`](../../clip_labeler/support/cnn/cnn_model.py).
