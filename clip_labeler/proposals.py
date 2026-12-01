from __future__ import annotations

import json
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .support.model_registry import MODEL_REGISTRY, YOLO_CLASSES

from .db import DatasetDatabase
from .media import MediaService, sha256_file
from .taxonomy import TaxonomyEngine
from .workflow import AnnotationService


class ProposalGenerationService:
    """Create review-only clips from the repository's sampled YOLO pipeline."""

    algorithm_version = "action-event-temporal-grouping-v1"

    def __init__(
        self,
        database: DatasetDatabase,
        *,
        media: MediaService | None = None,
        taxonomy: TaxonomyEngine | None = None,
        pipeline: Any | None = None,
        config_path: str | Path | None = None,
    ):
        self.database = database
        self.media = media or MediaService()
        self.taxonomy = taxonomy or TaxonomyEngine()
        self.pipeline = pipeline
        self.config_path = Path(config_path) if config_path else (
            Path(__file__).resolve().parent / "inference.yaml"
        )

    def _pipeline(self):
        if self.pipeline is None:
            from .inference import ModelInferenceService

            self.pipeline = ModelInferenceService(
                self.database, self.media, config_path=self.config_path
            )._pipeline()
        return self.pipeline

    @staticmethod
    def _progress(
        callback: Callable[[dict[str, Any]], None] | None,
        percent: int,
        message: str,
    ) -> None:
        if callback is not None:
            callback({"percent": max(0, min(100, int(percent))), "message": message})

    @staticmethod
    def _check_cancelled(cancel_check: Callable[[], bool] | None) -> bool:
        return bool(cancel_check and cancel_check())

    def generate_for_source(
        self,
        source_video_id: str,
        *,
        maximum_duration_seconds: int = 14,
        sample_interval_seconds: float = 1.0,
        minimum_confidence: float = 0.25,
        allow_regeneration: bool = False,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        generation_id: str | None = None,
    ) -> dict[str, Any]:
        generation_started = time.monotonic()
        if not 8 <= int(maximum_duration_seconds) <= 14:
            raise ValueError("Maximum proposal duration must be between 8 and 14 seconds.")
        if (
            not math.isfinite(float(sample_interval_seconds))
            or not 0.5 <= float(sample_interval_seconds) <= 2.0
        ):
            raise ValueError("Sampling interval must be between 0.5 and 2 seconds.")
        if (
            not math.isfinite(float(minimum_confidence))
            or not 0.0 <= float(minimum_confidence) <= 1.0
        ):
            raise ValueError("Minimum confidence must be between 0 and 1.")
        if self._check_cancelled(cancel_check):
            return {"status": "cancelled", "candidate_count": 0}

        source = self.database.get_source_video(source_video_id)
        if source is None:
            raise ValueError(f"Unknown Source Video: {source_video_id}")
        source_metadata = json.loads(source["metadata_json"])
        expected_source_hash = source_metadata.get("sha256")
        if not expected_source_hash:
            raise ValueError("Imported source metadata does not contain its SHA-256 digest.")
        self._progress(progress_callback, 0, f"Verifying {Path(source['source_path']).name}")
        actual_source_hash = sha256_file(source["source_path"])
        if actual_source_hash != expected_source_hash:
            raise ValueError("Source video changed after import; proposal generation was stopped.")
        duration_ms = int(source_metadata.get("duration_ms") or 0)
        if duration_ms <= 0:
            raise ValueError("Imported source metadata has no valid video duration.")

        pipeline = self._pipeline()
        yolo_spec = MODEL_REGISTRY["yolo"]
        checkpoint_path = Path(pipeline._path(pipeline.paths["yolo"])).resolve()
        if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
            raise FileNotFoundError(f"YOLO checkpoint is missing or empty: {checkpoint_path}")
        checkpoint_hash = sha256_file(checkpoint_path)
        interval = float(sample_interval_seconds)
        refinement_interval = 0.5
        sampling_config = {
            "algorithm": self.algorithm_version,
            "sample_interval_seconds": interval,
            "refinement_window_seconds": 2.0,
            "refinement_interval_seconds": refinement_interval,
            "minimum_confidence": float(minimum_confidence),
            "minimum_supporting_frames": 2,
            "maximum_detection_gap_seconds": round(interval * 2.1, 3),
            "maximum_proposal_duration_seconds": int(maximum_duration_seconds),
        }
        if generation_id is None:
            generation_id = uuid.uuid4().hex
        generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        mapping_version = f"ai.model_registry.YOLO_CLASSES:{yolo_spec.checkpoint_version}"
        mapping = {
            "reference": mapping_version,
            "classes": {str(class_id): name for class_id, name in YOLO_CLASSES.items()},
            "proposal_class_id": 7,
            "proposal_class_name": "action_event",
        }
        run = self.database.begin_proposal_generation(
            generation_id,
            source_video_id,
            actual_source_hash,
            "yolo",
            str(checkpoint_path),
            checkpoint_hash,
            yolo_spec.checkpoint_version or checkpoint_hash[:12],
            mapping,
            sampling_config,
            allow_regeneration=allow_regeneration,
        )
        if run["duplicate"]:
            return {
                "status": "duplicate",
                "source_video_id": source_video_id,
                "source_path": source["source_path"],
                "existing_generation_id": run["existing_generation_id"],
                "existing_candidate_count": run["existing_candidate_count"],
                "existing_status": run["existing_status"],
            }

        created_count = 0
        created_clip_ids: list[str] = []
        try:
            self._progress(progress_callback, 1, "Loading the validated YOLO checkpoint")
            model = pipeline.yolo_model
            expected_classes = [YOLO_CLASSES[index] for index in range(len(YOLO_CLASSES))]
            if model is None:
                details = getattr(pipeline, "_model_errors", {}).get(
                    "yolo", "YOLO checkpoint could not be loaded."
                )
                raise RuntimeError(details)
            if list(getattr(model, "class_names", ())) != expected_classes:
                raise RuntimeError(
                    "Loaded YOLO checkpoint class order differs from YOLO_CLASSES."
                )
            pipeline.confidence_threshold = float(minimum_confidence)

            duration_seconds = duration_ms / 1000.0
            sample_times = []
            timestamp = interval / 2.0
            while timestamp < duration_seconds:
                sample_times.append(timestamp)
                timestamp += interval
            if not sample_times:
                sample_times = [duration_seconds / 2.0]
            sample_positions = [min(1.0, time / duration_seconds) for time in sample_times]
            self._progress(progress_callback, 2, "Sampling source video and running YOLO")
            analysis_started = time.monotonic()
            result = pipeline.action_video_frame_results(
                source["source_path"],
                sample_positions=sample_positions,
                sample_interval_seconds=interval,
                refinement_window_seconds=2.0,
                refinement_interval_seconds=refinement_interval,
                include_action_classifier=False,
                cancel_check=cancel_check,
                progress_callback=lambda value: self._progress(
                    progress_callback, value, "Sampling source video and running YOLO"
                ),
            )
            inference_seconds = round(time.monotonic() - analysis_started, 3)
            if result.get("status") == "cancelled" or self._check_cancelled(cancel_check):
                self.database.finish_proposal_generation(
                    generation_id, "cancelled", 0
                )
                return {
                    "status": "cancelled",
                    "generation_id": generation_id,
                    "candidate_count": 0,
                    "source_video_id": source_video_id,
                    "source_path": source["source_path"],
                }
            if result.get("status") in {"unavailable", "error", "inference_error"}:
                raise RuntimeError(
                    result.get("error")
                    or f"YOLO temporal inference failed: {result.get('status')}"
                )

            filtered_frames = []
            for frame in result.get("frames", []):
                eligible = [
                    detection
                    for detection in frame.get("detections", [])
                    if detection.get("label") == "action_event"
                    and isinstance(detection.get("confidence"), (int, float))
                    and float(detection["confidence"]) >= minimum_confidence
                ]
                if eligible:
                    filtered_frames.append({**frame, "detections": eligible})
            from .support.temporal_segments import group_action_regions

            candidates = group_action_regions(
                filtered_frames,
                duration_seconds,
                sample_interval=refinement_interval,
                max_gap_seconds=interval * 2.1,
                minimum_support=2,
                maximum_proposal_seconds=float(maximum_duration_seconds),
            )
            boundary_uncertainty_ms = math.ceil(interval * 500)
            annotations = AnnotationService(self.database, self.taxonomy, self.media)
            self._progress(
                progress_callback, 98, f"Saving {len(candidates)} provisional proposals"
            )
            if self._check_cancelled(cancel_check):
                self.database.finish_proposal_generation(
                    generation_id, "cancelled", 0
                )
                return {
                    "status": "cancelled",
                    "generation_id": generation_id,
                    "candidate_count": 0,
                    "source_video_id": source_video_id,
                    "source_path": source["source_path"],
                }
            for candidate in candidates:
                start_ms = max(0, round(float(candidate["start"]) * 1000))
                end_ms = min(duration_ms, round(float(candidate["end"]) * 1000))
                if end_ms <= start_ms or end_ms - start_ms > maximum_duration_seconds * 1000:
                    continue
                observations = candidate.get("supporting_observations", [])
                confidence_values = [
                    float(item["confidence"])
                    for item in observations
                    if isinstance(item.get("confidence"), (int, float))
                ]
                mean_confidence = (
                    sum(confidence_values) / len(confidence_values)
                    if confidence_values
                    else 0.0
                )
                evidence = [
                    {
                        "timestamp_seconds": item["timestamp_seconds"],
                        "timestamp_ms": round(float(item["timestamp_seconds"]) * 1000),
                        "frame_index": item.get("frame_index"),
                        "class_id": item.get("class_id"),
                        "class_name": item.get("class_name"),
                        "confidence": item.get("confidence"),
                        "bbox_xyxy": item.get("bbox"),
                        "detection_id": item.get("detection_id"),
                        "source_identity": item.get("source_identity"),
                        "model_provenance": item.get("model_provenance"),
                    }
                    for item in observations
                ]
                candidate_id = str(candidate["candidate_id"])
                parent_candidate_id = candidate.get("parent_candidate_id")
                provenance = {
                    "source_video_id": source_video_id,
                    "source_sha256": actual_source_hash,
                    "model_id": "yolo",
                    "checkpoint_ref": str(checkpoint_path),
                    "checkpoint_sha256": checkpoint_hash,
                    "model_version": yolo_spec.checkpoint_version or checkpoint_hash[:12],
                    "class_mapping": mapping,
                    "generated_at": generated_at,
                    "sampling_configuration": sampling_config,
                    "detection_evidence": evidence,
                    "estimated_boundaries": {
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "start_uncertainty_ms": boundary_uncertainty_ms,
                        "end_uncertainty_ms": boundary_uncertainty_ms,
                        "method": (
                            "First/last sampled action_event detections padded by half the "
                            "coarse interval; targeted transition samples are included."
                        ),
                        "semantic_boundary_precision": "not established",
                        "review_note": (
                            "YOLO action_event regions are temporal evidence, not verified "
                            "Main Tags or exact semantic action boundaries."
                        ),
                    },
                    "original_candidate_id": parent_candidate_id or candidate_id,
                    "candidate_id": candidate_id,
                    "parent_candidate_id": parent_candidate_id,
                    "generation_status": "running",
                    "candidate_status": candidate.get("status"),
                    "boundary_reason": candidate.get("boundary_reason"),
                    "uncertainty_note": candidate.get("uncertainty"),
                    "mean_confidence": mean_confidence,
                }
                clip = annotations.create_generated_proposal(
                    source["annotation_dataset_id"],
                    source_video_id,
                    start_ms,
                    end_ms,
                    generation_id=generation_id,
                    candidate_id=candidate_id,
                    parent_candidate_id=parent_candidate_id,
                    start_uncertainty_ms=boundary_uncertainty_ms,
                    end_uncertainty_ms=boundary_uncertainty_ms,
                    provenance=provenance,
                    mean_confidence=mean_confidence,
                    detection_count=len(evidence),
                )
                created_count += 1
                created_clip_ids.append(clip["id"])

            self.database.finish_proposal_generation(
                generation_id, "completed", created_count
            )
            self._progress(progress_callback, 100, "Proposal generation complete")
            return {
                "status": "completed",
                "generation_id": generation_id,
                "candidate_count": created_count,
                "created_clip_ids": created_clip_ids,
                "source_video_id": source_video_id,
                "source_path": source["source_path"],
                "sampled_frame_count": result.get("sampled_frame_count", 0),
                "inference_seconds": inference_seconds,
                "elapsed_seconds": round(time.monotonic() - generation_started, 3),
                "checkpoint_ref": str(checkpoint_path),
                "checkpoint_sha256": checkpoint_hash,
                "sampling_configuration": sampling_config,
            }
        except Exception as error:
            self.database.finish_proposal_generation(
                generation_id, "failed", created_count,
                error_message=f"{type(error).__name__}: {error}",
            )
            raise
