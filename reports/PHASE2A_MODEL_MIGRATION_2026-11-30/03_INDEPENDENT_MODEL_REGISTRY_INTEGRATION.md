# 03 — Independent Model Registry Integration

The existing Clip Labeler model registry already resolves checkpoints below `model_root()`:

- YOLO: `C:\Users\asker\AppData\Local\ClipLabeler\models\yolo\checkpoints\best.pt`
- Action checkpoint: `C:\Users\asker\AppData\Local\ClipLabeler\models\action\checkpoints\action_classifier.pth`
- Action class map: `C:\Users\asker\AppData\Local\ClipLabeler\models\action\class_maps\action_class_map.json`

Neither resolved checkpoint nor class map contains a Girl Packer path.

The YOLO registry reports:

- 32 classes
- BGR NumPy input
- Ultralytics native letterbox preprocessing
- Confidence threshold remains 0.25

The Action registry reports:

- ResNet-18 state_dict architecture
- Nine classes
- 224×224 RGB input
- Resize 256, CenterCrop 224, ToTensor, and ImageNet normalization
- `inference_state`: `experimental_unvalidated`
- `crop_input_format_confirmed`: false

No candidate activation state or candidate directory was created, and no shipped model was overwritten.
