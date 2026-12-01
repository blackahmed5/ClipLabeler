# 05 - Python Environment and Dependency Plan

The dedicated environment is `.venv_clip_labeler`.

Requirements:

- `requirements/requirements-runtime.txt`
- `requirements/requirements-dev.txt`
- `requirements/requirements-training.txt`
- `requirements-clip-labeler.txt`

Documented baseline: Python 3.11.9, PySide6 6.6.1, OpenCV 4.8.1, NumPy 1.24.3, Pillow 10.0.1, PyTorch 2.0.1+cpu, torchvision 0.15.2+cpu, Ultralytics 8.0.186, PyYAML 6.0.1.

No dependency installation or environment creation was performed. The launchers refuse missing `.venv_clip_labeler` and do not fall back to `.venv_girlpacker`.
