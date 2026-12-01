from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PACKAGE_DIR / "config.json"


@dataclass(frozen=True)
class AppConfig:
    application_name: str
    taxonomy_path: Path
    dataset_root: Path
    dataset_quotas: dict[str, dict[str, int | float]]


def load_config(path: str | Path = CONFIG_PATH) -> AppConfig:
    config_path = Path(path)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    application_name = data.get("application_name")
    taxonomy_resource = data.get("taxonomy_resource")
    if not isinstance(application_name, str) or not application_name.strip():
        raise ValueError("Clip Labeler configuration requires application_name.")
    if not isinstance(taxonomy_resource, str) or not taxonomy_resource:
        raise ValueError("Clip Labeler configuration requires taxonomy_resource.")
    taxonomy_path = (config_path.parent / taxonomy_resource).resolve()
    if config_path.parent.resolve() not in taxonomy_path.parents:
        raise ValueError("taxonomy_resource must remain inside the Clip Labeler package.")
    if not taxonomy_path.is_file():
        raise FileNotFoundError(f"Taxonomy resource does not exist: {taxonomy_path}")
    dataset_root_value = data.get("dataset_root")
    if dataset_root_value is None:
        from .runtime_paths import default_dataset_storage_root
        dataset_root = default_dataset_storage_root()
    else:
        if not isinstance(dataset_root_value, str) or not dataset_root_value.strip():
            raise ValueError("Clip Labeler dataset_root must be a non-empty path.")
        dataset_root = (config_path.parent / dataset_root_value).expanduser().resolve()
        from .runtime_paths import is_project_local_path
        if not is_project_local_path(dataset_root):
            raise ValueError(
                f"Configured dataset_root must remain inside the Clip Labeler project: {dataset_root}"
            )
    quotas = data.get("dataset_quotas", {})
    if not isinstance(quotas, dict):
        raise ValueError("Clip Labeler dataset_quotas must be an object.")
    defaults = {
        "max_storage_bytes": 5 * 1024**3,
        "max_samples": 10000,
        "warning_threshold": 0.8,
        "minimum_free_bytes": 1024**3,
    }
    task_quotas: dict[str, dict[str, int | float]] = {}
    for task_name in ("yolo_action_event", "action_group_classifier"):
        configured = quotas.get(task_name, {})
        if not isinstance(configured, dict):
            raise ValueError(f"Quota settings for {task_name} must be an object.")
        values = {**defaults, **configured}
        for key in ("max_storage_bytes", "max_samples", "minimum_free_bytes"):
            value = values[key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{task_name}.{key} must be a positive integer.")
        warning_threshold = values["warning_threshold"]
        if (
            isinstance(warning_threshold, bool)
            or not isinstance(warning_threshold, (int, float))
            or not 0 < warning_threshold < 1
        ):
            raise ValueError(f"{task_name}.warning_threshold must be between 0 and 1.")
        task_quotas[task_name] = values
    return AppConfig(
        application_name=application_name.strip(),
        taxonomy_path=taxonomy_path,
        dataset_root=dataset_root,
        dataset_quotas=task_quotas,
    )
