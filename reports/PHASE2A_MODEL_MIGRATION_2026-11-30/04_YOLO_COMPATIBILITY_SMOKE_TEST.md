# 04 — YOLO Compatibility Smoke Test

## Technical result

- Load: successful
- Independent checkpoint resolution: confirmed
- Reported class count: 32
- Exact 32-class ID/name order: confirmed
- Synthetic 640×640 uint8 BGR frame: successful
- Prediction output: one Ultralytics `Results` object
- No Girl Packer checkpoint path was used

## Runtime compatibility

- Checkpoint metadata: Ultralytics 8.3.204
- Installed runtime: Ultralytics 8.0.186
- The older installed runtime loaded the checkpoint and produced synthetic inference successfully.

This result is technical compatibility only. It does not establish semantic accuracy or domain-quality performance.
