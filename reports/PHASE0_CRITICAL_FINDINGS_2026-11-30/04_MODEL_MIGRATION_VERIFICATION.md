# 4. Model Migration Verification

## Resolved checkpoint and mapping facts

Hashes below were read from disk with SHA-256. No model was copied, loaded, or run.

| Model | Resolved checkpoint | SHA-256 | Class-map source / SHA-256 | Registry architecture / input |
|---|---|---|---|---|
| YOLO | `F:\My Tools\New folder\Girl Packer1\ai\models\best.pt` (22,523,946 bytes) | `57449664aa24427c703770ae155a361da252f26be4840242aae95f3017df58ea` | No standalone runtime JSON map; `ai.model_registry.YOLO_CLASSES` has 32 ordered classes. Canonical serialized mapping hash: `a7ede8b9be61d0044e118bd933b9929402413606c8ff4019ed410cfebd793030`. Configured audit YAML `clip_labeler/ai/datasets/yolo_data/data_classes.yaml` hash: `a85a86e9018643858f5a737aac4dd18667ce05cf749c3cd28fc46f03e07c7ad7`. | Ultralytics YOLO, variable HxWx3 uint8 BGR; native Ultralytics letterbox. |
| Action CNN | `F:\My Tools\New folder\Girl Packer1\ai\models\action_classifier.pth` (44,805,003 bytes) | `58624b3756c79fac0cb41dd94d36bea3533e69afe7359a2ac0187e9f45ce68ef` | `ai/models/action_class_map.json` hash `71e261be64fd6fca4a40a1647194c408b19f7caea53f63660065b9c8caa3947a`; exact same hash as `clip_labeler/ai/datasets/action_classifier_data/action_class_map.json`. Nine classes and `action_group_frame_v1:1`. | torchvision ResNet-18 state_dict; 3x224x224 RGB. |
| Asset CNN | `ai/models/asset_classifier.pth` | `eb1251da de9293098e327f3e708bf92f0c5fc09c272c6cddb0f4f04f210ae6d2` (remove space: `eb1251dade9293098e327f3e708bf92f0c5fc09c272c6cddb0f4f210ae6d2`) | `ai/models/asset_class_map.json`; SHA-256 `6ac9c2276686265f933c37832f909ada87cc85337b3f16c33134b5dc571decbe` | torchvision ResNet-18 state_dict; 3x224x224 RGB. |

The Asset checkpoint SHA-256 without formatting is `eb1251dade9293098e327f3e708bf92f0c5fc09c272c6cddb0f4f210ae6d2`.

## Inference contracts

### YOLO

- `ai/model_registry.py`: 32 class order, checkpoint metadata version `8.3.204`, variable-size BGR NumPy input, Ultralytics letterbox, outputs boxes/class IDs/names/confidences.
- Root `config.yaml`: weights `ai/models/best.pt`, confidence threshold `0.25`.
- `ai/pipeline.py`: resolves configured relative model paths from `application_root()`, calls `ai.yolo.yolo_utils.detect_objects`, records class/box/frame identity, and caches by model file signature and threshold.
- `clip_labeler/inference.py` verifies/hashes `MODEL_REGISTRY["yolo"].resolved_checkpoint()`. `Pipeline` separately resolves `config.yaml` `weights_path`; they match in current configuration, but changing only one can make inference provenance describe a different checkpoint than the loaded checkpoint.
- Installed Ultralytics is 8.0.186 while registry metadata describes checkpoint metadata 8.3.204. Compatibility is **unverified**; the required model load was not run because importing/loading Ultralytics can initialize user configuration and the phase is strictly read-only.

### Action CNN

- `ai/model_registry.py`: ResNet-18, nine classes, 224x224 RGB, `Resize(256)`, `CenterCrop(224)`, tensor conversion, ImageNet mean/std normalization.
- `ai/pipeline.py`: receives BGR crop, converts to RGB, applies the transform, returns softmax top class/confidence.
- Root `config.yaml` has `experimental_inference_enabled: true` and `crop_input_format_confirmed: false`. Therefore Action inference is explicitly `experimental_unvalidated`, not verified.
- Installed torch 2.0.1+cpu and torchvision 0.15.2+cpu. State-dict loading/inference compatibility was not executed; registry metadata alone does not prove it.

## Registry resolution and activation

- Registry `application_root()` resolves to repository root, not the `clip_labeler` package.
- Current Action resolution is the shipped checkpoint because `ai/models/action_active.json` and `ai/models/candidates/action/` are absent.
- Action candidate activation validates candidate metadata, hashes and source-level validation; activation state is atomically replaced and retains history. `ActionModelActivationService.deactivate()` restores the shipped model while appending history.
- No YOLO candidate activation/restore registry was found. The standalone `YOLOModel.train` writes a caller-supplied path and is not guarded against selecting the active path.
- YOLO status UI intentionally checks registry metadata and file presence; it does not load or validate weights.
- Inference/model compatibility is therefore **not fully verified** even though files are present and checksums are recorded by suggestions.

## Other model files

- Clip Labeler code does not import or invoke BiRefNet or Real-ESRGAN. These appear in root-level image-processing configuration/model assets only.
- Asset CNN is represented in the shared `ai/pipeline` registry, but no current Clip Labeler call site invokes `classify_asset_result`; it is not required for the implemented Clip Labeler workflow.

## Migration conclusion

The checkpoints are physically repository-level shared legacy assets, not Clip Labeler-owned artifacts. A path-only redirect is not safe yet: inference config, registry resolution, candidate activation paths, class-map references, metadata/provenance, and tests are separate sources of truth. Preserve exact checkpoint hashes, class order, preprocessing, threshold, and the Action experimental gate when moving ownership. Verify both models in an isolated runtime and temporary config before switching production references.
