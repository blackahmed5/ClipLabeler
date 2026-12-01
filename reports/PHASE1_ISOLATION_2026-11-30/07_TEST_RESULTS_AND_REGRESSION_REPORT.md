# 07 - Test Results and Regression Report

## Final safe suite

190 passed, 82 skipped, 4 deselected, 16 subtests passed in 120.97 seconds.

## Isolation

Tests used disposable `LOCALAPPDATA`, `CLIP_LABELER_HOME`, and YOLO configuration roots. Application startup cleanup was patched off. Test-owned temp roots were removed.

## Deselect reasons

- All-nine-class training and activation test
- Candidate activation test
- Two broad abandoned-temp cleanup tests

## Skip reasons

The primary skip was a Windows symlink privilege restriction. Additional skips were unavailable sample videos or unavailable YOLO checkpoints.

The dedicated environment was not created, so full dedicated-interpreter launch verification remains manually blocked.
