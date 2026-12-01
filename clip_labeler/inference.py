from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .support.model_registry import MODEL_REGISTRY

from .db import DatasetDatabase
from .media import MediaService, sha256_file
from .runtime_paths import temporary_directory
from .workflow import ModelSuggestionService


class ModelInferenceService:
    """Runs the repository's validated frame inference and records review suggestions."""

    def __init__(self, database: DatasetDatabase, media: MediaService, *,
                 pipeline: Any | None = None, config_path: str | Path | None = None):
        self.database = database
        self.media = media
        self.suggestions = ModelSuggestionService(database)
        self.pipeline = pipeline
        self.config_path = Path(config_path) if config_path else (
            Path(__file__).resolve().parent / "inference.yaml"
        )

    def _pipeline(self):
        if self.pipeline is None:
            import yaml

            if not self.config_path.is_file():
                raise FileNotFoundError(f"Model inference configuration is missing: {self.config_path}")
            configuration = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
            if not isinstance(configuration, dict):
                raise ValueError(f"Model inference configuration is invalid: {self.config_path}")
            from .support.pipeline import Pipeline

            self.pipeline = Pipeline(tag_manager=None, config=configuration)
        return self.pipeline

    def suggest_clip(
        self, clip_id: str, *, timestamp_ms: int | None = None
    ) -> dict[str, Any]:
        clip = self.database.get_clip(clip_id)
        if clip is None:
            raise ValueError(f"Unknown Clip: {clip_id}")
        source = self.media.probe_video(clip["source_path"])
        stored_source = self.database.get_source_video(clip["source_video_id"])
        if stored_source is None:
            raise RuntimeError("Clip source-video record is missing.")
        stored_metadata = json.loads(stored_source["metadata_json"])
        if stored_metadata.get("sha256") and stored_metadata["sha256"] != source["sha256"]:
            raise ValueError("Source video changed after import; inference was not run.")
        if timestamp_ms is None:
            timestamp_ms = clip["start_ms"] + (clip["end_ms"] - clip["start_ms"]) // 2
        if (
            isinstance(timestamp_ms, bool)
            or not isinstance(timestamp_ms, int)
            or timestamp_ms < clip["start_ms"]
            or timestamp_ms >= clip["end_ms"]
        ):
            raise ValueError("Suggestion timestamp must fall inside the selected Clip.")
        if timestamp_ms >= clip["end_ms"]:
            raise ValueError("Selected Clip is too short to sample a frame.")
        pipeline = self._pipeline()
        yolo_spec = MODEL_REGISTRY["yolo"]
        yolo_checkpoint = yolo_spec.resolved_checkpoint()
        if not yolo_checkpoint.is_file() or yolo_checkpoint.stat().st_size == 0:
            raise FileNotFoundError(f"YOLO checkpoint is missing or empty: {yolo_checkpoint}")
        yolo_hash = sha256_file(yolo_checkpoint)
        if pipeline.yolo_model is None:
            message = getattr(pipeline, "_model_errors", {}).get(
                "yolo", "YOLO checkpoint could not be loaded."
            )
            raise RuntimeError(message)

        with temporary_directory("inference") as directory:
            frame_path = directory / "inference-frame.jpg"
            frame_info = self.media.extract_frame(
                clip["source_path"], timestamp_ms, frame_path
            )
            import cv2

            frame = cv2.imread(str(frame_path))
            if frame is None:
                raise RuntimeError(f"OpenCV could not decode the extracted frame: {frame_path}")
            identity = (
                f"{source['sha256']}:clip={clip_id}:frame={frame_info['frame_index']}:"
                f"timestamp={frame_info['timestamp_ms']}"
            )
            detections = pipeline.detect_objects(
                frame, source_identity=identity, raise_errors=True
            )
            model_suggestions = []
            action_results = []
            action_spec = MODEL_REGISTRY["action"]
            action_checkpoint = action_spec.resolved_checkpoint()
            action_checkpoint_hash = (
                sha256_file(action_checkpoint)
                if action_checkpoint.is_file() and action_checkpoint.stat().st_size else None
            )
            action_mode = "disabled"
            for detection in detections:
                bbox = [float(value) for value in detection["bbox"]]
                class_id = int(detection["class_id"])
                label = str(detection["label"])
                frame_metadata = detection.get("source_image_metadata", {})
                detection_id = str(detection.get("detection_id") or "")
                crop_provenance = {
                    "source_frame_identity": identity,
                    "source_frame_sha256": frame_info["frame_sha256"],
                    "source_file_sha256": source["sha256"],
                    "source_timestamp_ms": frame_info["timestamp_ms"],
                    "frame_index": frame_info["frame_index"],
                    "timestamp_method": frame_info["timestamp_method"],
                    "frame_width": frame_info["width"],
                    "frame_height": frame_info["height"],
                    "frame_color_format": "BGR",
                    "frame_pixel_sha256": frame_metadata.get("pixel_sha256"),
                    "detection_id": detection_id,
                    "bbox_xyxy": bbox,
                }
                related_actions = []
                action_prediction = None
                if label == "action_event":
                    from .support.action_review import action_inference_mode
                    from .support.yolo.yolo_utils import extract_detection_crop

                    action_mode = action_inference_mode(
                        pipeline.config if hasattr(pipeline, "config") else {}
                    )
                    crop = extract_detection_crop(frame, detection)
                    if crop is None:
                        action_results.append(
                            {
                                "status": "error",
                                "error": "YOLO action_event box produced an empty crop.",
                                "detection_id": detection_id,
                            }
                        )
                    elif action_mode != "disabled":
                        crop_bytes = crop.tobytes()
                        crop_provenance.update(
                            {
                                "crop_width": int(crop.shape[1]),
                                "crop_height": int(crop.shape[0]),
                                "crop_color_format": "BGR",
                                "crop_pixel_sha256": hashlib.sha256(crop_bytes).hexdigest(),
                            }
                        )
                        action_prediction = pipeline.action_crop_result(
                            crop, source_identity=f"{identity}:detection:{detection_id}"
                        )
                        action_results.append(
                            {
                                "status": action_prediction.get("status"),
                                "label": action_prediction.get("class_name"),
                                "confidence": action_prediction.get("confidence"),
                                "inference_mode": action_mode,
                                "detection_id": detection_id,
                                "error": action_prediction.get("error"),
                            }
                        )
                        if action_prediction.get("status") == "ok":
                            related_actions.append(
                                {
                                    "label": action_prediction["class_name"],
                                    "confidence": action_prediction["confidence"],
                                }
                            )
                yolo_suggestion = self.suggestions.record_suggestion(
                    annotation_dataset_id=clip["annotation_dataset_id"],
                    source_video_id=clip["source_video_id"],
                    clip_id=clip_id,
                    model_id="yolo",
                    task="detection",
                    checkpoint_ref=str(yolo_checkpoint),
                    checkpoint_sha256=yolo_hash,
                    model_version=yolo_spec.checkpoint_version or yolo_hash[:12],
                    class_id=class_id,
                    predicted_label=label,
                    confidence=float(detection["confidence"]),
                    timestamp_ms=frame_info["timestamp_ms"],
                    frame_width=frame_info["width"],
                    frame_height=frame_info["height"],
                    bbox_xyxy=bbox,
                    action_predictions=related_actions,
                    crop_metadata=crop_provenance,
                    inference_mode="verified_contract",
                )
                model_suggestions.append(yolo_suggestion["id"])
                if (
                    action_prediction
                    and action_prediction.get("status") == "ok"
                    and action_checkpoint_hash
                ):
                    action_suggestion = self.suggestions.record_suggestion(
                        annotation_dataset_id=clip["annotation_dataset_id"],
                        source_video_id=clip["source_video_id"],
                        clip_id=clip_id,
                        model_id="action",
                        task="action_group",
                        checkpoint_ref=str(action_checkpoint),
                        checkpoint_sha256=action_checkpoint_hash,
                        model_version=action_checkpoint_hash[:12],
                        class_id=int(action_prediction["class_index"]),
                        predicted_label=str(action_prediction["class_name"]),
                        confidence=float(action_prediction["confidence"]),
                        timestamp_ms=frame_info["timestamp_ms"],
                        frame_width=frame_info["width"],
                        frame_height=frame_info["height"],
                        action_predictions=[],
                        crop_metadata=crop_provenance,
                        inference_mode=action_mode,
                    )
                    model_suggestions.append(action_suggestion["id"])
            return {
                "clip_id": clip_id,
                "timestamp_ms": frame_info["timestamp_ms"],
                "frame_index": frame_info["frame_index"],
                "frame_sha256": frame_info["frame_sha256"],
                "detection_count": len(detections),
                "suggestion_ids": model_suggestions,
                "action_classifier_mode": action_mode,
                "action_results": action_results,
                "main_tags_modified": False,
            }
