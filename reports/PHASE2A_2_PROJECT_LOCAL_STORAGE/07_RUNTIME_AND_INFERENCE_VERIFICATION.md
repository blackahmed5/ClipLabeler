# 07 — Runtime and Inference Verification

Interpreter used: `F:\My Tools\New folder\ClipLabeler\.venv_clip_labeler\Scripts\python.exe`.

## Project-local model tests

- YOLO resolved to F:, loaded under installed Ultralytics 8.0.186, exposed exactly 32 classes in the expected order, and produced a `Results` object for a synthetic 640×640 uint8 BGR frame.
- Action resolved to F:, loaded strictly as a ResNet-18 state dict, matched all nine classes in order, and produced finite `[1, 9]` synthetic output using registered preprocessing.
- Action remains `experimental_unvalidated`; `crop_input_format_confirmed` remains false.
- These are technical smoke tests only; no semantic performance is claimed.

## Negative fallback test

The focused test places a sentinel checkpoint in a simulated old AppData store while pointing the project resolver at an isolated project root with no checkpoint. The pipeline returns unavailable and reports the missing project-local checkpoint. It does not open the sentinel or fall back to AppData.

## Regression suite

Safe suite command excluded `test_action_training.py` to honor the prohibition against training or candidate activation workflows:

```text
244 passed, 10 skipped, 32 subtests passed
```

The full prior suite had two existing failures in candidate-training test setup; those tests were intentionally not rerun here.

Protected Girl Packer production database verification remained read-only:

- SHA-256: `7e8a4c9d91af9474dc711744f2b4f309c50d31d74b57e9291627689e4363495e`
- `PRAGMA user_version`: 7
