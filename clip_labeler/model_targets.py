from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .support.model_registry import ACTION_CLASSES, MODEL_REGISTRY, YOLO_CLASSES


class TargetUnavailableError(ValueError):
    pass


@dataclass(frozen=True)
class ModelTarget:
    target_id: str
    version: str
    model_id: str
    task: str
    labels: tuple[str, ...]
    input_contract: str
    output_contract: str
    ready_for_export: bool
    limitation: str = ""

    def contract(self) -> dict[str, Any]:
        value = asdict(self)
        value["labels"] = list(self.labels)
        return value


YOLO_TARGET = ModelTarget(
    target_id="yolo_detection_v1",
    version="1",
    model_id="yolo",
    task="object_detection",
    labels=tuple(YOLO_CLASSES[index] for index in range(len(YOLO_CLASSES))),
    input_contract=MODEL_REGISTRY["yolo"].input_shape + ", "
                   + MODEL_REGISTRY["yolo"].color_format,
    output_contract="RGB/JPEG frame files with YOLO class_id x_center y_center width height labels",
    ready_for_export=True,
)

ACTION_TARGET = ModelTarget(
    target_id="action_group_frame_v1",
    version="1",
    model_id="action",
    task="single_label_action_group",
    labels=tuple(
        name for name, _ in sorted(ACTION_CLASSES.items(), key=lambda item: item[1])
    ),
    input_contract=MODEL_REGISTRY["action"].input_shape + ", "
                   + MODEL_REGISTRY["action"].color_format
                   + "; crop from a human-verified YOLO action_event box; "
                   + MODEL_REGISTRY["action"].preprocessing,
    output_contract="one action-group class per verified source-frame crop",
    ready_for_export=True,
)

MODEL_TARGETS = {target.target_id: target for target in (YOLO_TARGET, ACTION_TARGET)}

_TRAINING_DATASET_KIND_BY_TASK = {
    "object_detection": "object_detection",
    "single_label_action_group": "single_label",
    "multi_label": "multi_label",
}


def get_model_target(target_id: str, version: str | None = None) -> ModelTarget:
    if not isinstance(target_id, str) or not target_id:
        raise ValueError("Training dataset target_id must be a non-empty string.")
    try:
        target = MODEL_TARGETS[target_id]
    except KeyError as exc:
        raise ValueError(f"Unknown Model Target: {target_id}") from exc
    if version is not None and version != target.version:
        raise ValueError(
            f"Unsupported Model Target version: {target_id}:{version}"
        )
    return target


def training_dataset_kind(target: ModelTarget) -> str:
    try:
        return _TRAINING_DATASET_KIND_BY_TASK[target.task]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported training task contract for {target.target_id}: {target.task}"
        ) from exc


def validate_training_target(target_id: str, definition: dict[str, Any]) -> ModelTarget:
    target = get_model_target(target_id, definition.get("target_version"))
    if definition.get("labels") != list(target.labels):
        raise ValueError(f"{target_id} label map differs from its versioned model contract.")
    expected_kind = training_dataset_kind(target)
    if definition.get("kind", "single_label") != expected_kind:
        raise ValueError(
            f"{target_id} target kind differs from its versioned task contract."
        )
    for field in ("input_contract", "output_contract"):
        if field in definition and definition[field] != getattr(target, field):
            raise ValueError(
                f"{target_id} {field} differs from its versioned model contract."
            )
    if not target.ready_for_export:
        raise TargetUnavailableError(target.limitation)
    return target
