"""Authoritative metadata for models registered with Clip Labeler."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from ..runtime_paths import model_root


YOLO_CLASSES = {
    0: "person", 1: "face", 2: "portrait_frame", 3: "boobs", 4: "ass",
    5: "pussy", 6: "legs", 7: "action_event", 8: "pussy_cover_item",
    9: "ass_cover_item", 10: "boobs_cover_item", 11: "leg_cover_item",
    12: "location_home", 13: "location_class", 14: "location_office",
    15: "location_bathroom", 16: "location_bar", 17: "location_outdoor",
    18: "location_bed", 19: "fullbody_shower", 20: "fullbody_maid",
    21: "fullbody_nurse", 22: "fullbody_uniform", 23: "fullbody_athletic",
    24: "fullbody_swim", 25: "fullbody_lingerie", 26: "fullbody_work",
    27: "fullbody_casual", 28: "accessory_footwear", 29: "fullbody_topless",
    30: "fullbody_bottomless", 31: "fullbody_bare",
}

ASSET_CLASSES = {
    "bodypart_ass": 0, "bodypart_boobs": 1, "bodypart_face": 2,
    "bodypart_legs": 3, "bodypart_portrait_clothed": 4,
    "bodypart_portrait_topless": 5, "bodypart_pussy": 6, "bra": 7,
    "dress": 8, "footwear": 9, "fullbody_clothed_states": 10,
    "fullbody_costume_states": 11, "fullbody_nude_states": 12,
    "outerwear": 13, "pants": 14, "panty": 15, "pantyhose": 16,
    "shirt": 17, "shorts": 18, "skirt": 19, "socks": 20,
    "special_wear": 21, "stockings": 22, "sweater": 23,
    "utility_cover": 24, "vest": 25,
}

ACTION_CLASSES = {
    "action_group_cumshot": 0, "action_group_dildo_toy": 1,
    "action_group_fingering": 2, "action_group_intercourse": 3,
    "action_group_licking": 4, "action_group_manual_play": 5,
    "action_group_manual_stim": 6, "action_group_oral": 7,
    "action_group_undress": 8,
}
ACTION_CLASS_MAP_VERSION = "action_group_frame_v1:1"

_ACTION_ACTIVE_FORMAT = "clip_labeler_action_cnn_active_v1"
_ACTION_CANDIDATE_FORMAT = "clip_labeler_action_cnn_candidate_v1"
_ACTION_CANDIDATE_ID = re.compile(r"^[0-9a-f]{32}$")
_ACTION_CANDIDATE_HASH_CACHE: dict[str, tuple[int, int, str]] = {}


def _action_candidate_artifacts() -> tuple[Path, Path] | None:
    root = model_root()
    state_path = root / "action" / "action_active.json"
    if not state_path.exists():
        return None
    if state_path.is_symlink() or not state_path.is_file():
        raise ValueError(f"Action activation state is not a regular file: {state_path}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    candidate_id = state.get("candidate_id") if isinstance(state, dict) else None
    if (
        not isinstance(state, dict)
        or state.get("format") != _ACTION_ACTIVE_FORMAT
    ):
        raise ValueError(f"Action activation state is malformed: {state_path}")
    if state.get("active_model") == "shipped" and candidate_id is None:
        return None
    if (
        state.get("active_model") != "candidate"
        or not isinstance(candidate_id, str)
        or not _ACTION_CANDIDATE_ID.fullmatch(candidate_id)
    ):
        raise ValueError(f"Action activation state is malformed: {state_path}")

    candidate_root = root / "action" / "candidates" / candidate_id
    if candidate_root.is_symlink() or not candidate_root.is_dir():
        raise ValueError(f"Active Action candidate directory is missing or unsafe: {candidate_root}")
    checkpoint = candidate_root / "checkpoint.pth"
    class_map_path = candidate_root / "class_map.json"
    metadata_path = candidate_root / "candidate.json"
    if any(path.is_symlink() or not path.is_file() for path in (checkpoint, class_map_path, metadata_path)):
        raise ValueError(f"Active Action candidate artifacts are missing or unsafe: {candidate_root}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        not isinstance(metadata, dict)
        or metadata.get("format") != _ACTION_CANDIDATE_FORMAT
        or metadata.get("candidate_id") != candidate_id
        or metadata.get("class_map_version", ACTION_CLASS_MAP_VERSION)
        != ACTION_CLASS_MAP_VERSION
    ):
        raise ValueError(f"Active Action candidate metadata is incompatible: {metadata_path}")
    if (
        metadata.get("checkpoint_sha256") != state.get("checkpoint_sha256")
        or metadata.get("class_map_file_sha256") != state.get("class_map_file_sha256")
        or state.get("class_map_version", ACTION_CLASS_MAP_VERSION)
        != ACTION_CLASS_MAP_VERSION
        or (
            state.get("candidate_metadata_sha256") is not None
            and hashlib.sha256(metadata_path.read_bytes()).hexdigest()
            != state["candidate_metadata_sha256"]
        )
    ):
        raise ValueError("Active Action candidate hashes differ from the activation state.")

    class_map = json.loads(class_map_path.read_text(encoding="utf-8"))
    if validate_class_map(class_map, ACTION_CLASSES)["valid"] is not True:
        raise ValueError("Active Action candidate class map is incompatible.")
    for path, expected_hash in (
        (checkpoint, state["checkpoint_sha256"]),
        (class_map_path, state["class_map_file_sha256"]),
    ):
        stat = path.stat()
        cached = _ACTION_CANDIDATE_HASH_CACHE.get(str(path))
        if cached is None or cached[:2] != (stat.st_mtime_ns, stat.st_size):
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            actual_hash = digest.hexdigest()
            _ACTION_CANDIDATE_HASH_CACHE[str(path)] = (
                stat.st_mtime_ns,
                stat.st_size,
                actual_hash,
            )
        else:
            actual_hash = cached[2]
        if actual_hash != expected_hash:
            raise ValueError(f"Active Action candidate artifact was modified: {path}")
    return checkpoint, class_map_path


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    task: str
    checkpoint: str
    architecture: str
    class_map: Optional[str]
    input_shape: str
    color_format: str
    preprocessing: str
    output: str
    workflows: tuple[str, ...]
    runtime: tuple[str, ...]
    checkpoint_version: Optional[str] = None
    class_count: Optional[int] = None
    class_map_version: Optional[str] = None
    class_order: tuple[str, ...] = ()
    device_policy: str = "CUDA when compatible and available; otherwise CPU"
    checkpoint_validation: str = "Runtime load and inference must be verified by Clip Labeler diagnostics"
    training_input_evidence: str = "Training dataset content was not available for validation"

    def resolved_checkpoint(self):
        if self.model_id == "action":
            candidate = _action_candidate_artifacts()
            if candidate is not None:
                return candidate[0]
        return model_root() / self.checkpoint

    def resolved_class_map(self):
        if self.model_id == "action":
            candidate = _action_candidate_artifacts()
            if candidate is not None:
                return candidate[1]
        return model_root() / self.class_map if self.class_map else None

    def as_dict(self):
        result = asdict(self)
        result["checkpoint"] = str(self.resolved_checkpoint())
        result["class_map"] = str(self.resolved_class_map()) if self.class_map else None
        return result


MODEL_REGISTRY = {
    "yolo": ModelSpec(
        "yolo", "object detection", "yolo/checkpoints/best.pt", "Ultralytics YOLO (checkpoint metadata: 8.3.204)",
        None, "variable HxWx3 uint8", "BGR for NumPy input", "Ultralytics native letterbox; source frame dimensions retained",
        "boxes, class ids, names, confidences", ("photo workshop", "photo maker", "shoot maker"),
        ("ultralytics", "opencv"), "8.3.204", 32, tuple(YOLO_CLASSES.values()),
        training_input_evidence=("The root 32-class YAML matches checkpoint names; an archived nested copy contains "
                                 "notebook magic, and original training-data provenance is incomplete")),
    "asset": ModelSpec(
        "asset", "single-label asset classification", "asset/checkpoints/asset_classifier.pth",
        "torchvision ResNet-18 state_dict", "asset/class_maps/asset_class_map.json", "3x224x224",
        "RGB", "Resize(256), CenterCrop(224), ToTensor, ImageNet mean/std",
        "26-way softmax; one asset category", ("photo workshop",),
        ("torch", "torchvision", "opencv", "Pillow"), class_count=26,
        training_input_evidence="Repository training code consumes complete ImageFolder files; original dataset files are absent"),
    "action": ModelSpec(
        "action", "single-label action-group classification", "action/checkpoints/action_classifier.pth",
        "torchvision ResNet-18 state_dict", "action/class_maps/action_class_map.json", "3x224x224",
        "RGB", "Resize(256), CenterCrop(224), ToTensor, ImageNet mean/std",
        "9-way softmax per sampled frame", ("video maker",),
        ("torch", "torchvision", "opencv", "Pillow"), class_count=9,
        class_map_version=ACTION_CLASS_MAP_VERSION,
        training_input_evidence=(
            "Candidate training explicitly selects either immutable, reviewed action_event "
            "crops from managed manifests or the read-only legacy Action ImageFolder; legacy "
            "Train/Validation splits are preserved and source-video provenance is unavailable"
        )),
}


def validate_class_map(mapping, expected, *, exact_order=True):
    """Return a structured comparison without guessing or rewriting class IDs."""
    if not isinstance(mapping, dict):
        return {"valid": False, "errors": ["class map must be a JSON object"]}
    errors = []
    try:
        normalized = {str(name): int(index) for name, index in mapping.items()}
    except (TypeError, ValueError):
        return {"valid": False, "errors": ["class indices must be integers"]}
    if len(normalized) != len(mapping):
        errors.append("duplicate class names after normalization")
    values = list(normalized.values())
    if sorted(values) != list(range(len(values))):
        errors.append("class indices must be unique and contiguous from zero")
    if set(normalized) != set(expected):
        errors.append(f"class names differ (missing={sorted(set(expected)-set(normalized))}, extra={sorted(set(normalized)-set(expected))})")
    if exact_order and normalized != expected:
        errors.append("class-to-index mapping differs from the expected trained mapping")
    return {"valid": not errors, "errors": errors, "mapping": normalized}
