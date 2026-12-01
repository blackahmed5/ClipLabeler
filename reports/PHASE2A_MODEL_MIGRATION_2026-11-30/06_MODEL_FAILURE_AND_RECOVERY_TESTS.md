# 06 — Model Failure and Recovery Tests

The resolver was tested against an empty temporary Clip Labeler home.

## Missing YOLO

- YOLO weights were not found at the temporary model root.
- The YOLO wrapper returned no model.
- The pipeline reported that the checkpoint could not be loaded.
- No external or Girl Packer fallback was used.

## Missing Action

- The temporary Action class map was missing.
- The Action classifier returned unavailable.
- The pipeline reported the exact missing class-map path.
- No external fallback or candidate activation occurred.

The application continues unrelated operation, while affected model-dependent inference is unavailable.
