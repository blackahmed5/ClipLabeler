from __future__ import annotations

import json
import hashlib
import math
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from .support.model_registry import ACTION_CLASSES, MODEL_REGISTRY, YOLO_CLASSES

from .db import DatasetDatabase
from .media import MediaService, sha256_file
from .taxonomy import (
    FinalTagRecord,
    MainTagInstance,
    SubTagInstance,
    TaxonomyEngine,
)


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ANNOTATION_ORIGINS = {"user_created", "user_corrected", "ai_accepted_by_user"}
_REVIEW_STATUSES = {"unverified", "reviewed", "verified"}


def _new_id() -> str:
    return uuid.uuid4().hex


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _canonicalize_annotation_value(value: Any) -> Any:
    if isinstance(value, dict):
        normalized = {}
        for key, item in value.items():
            if key == "source_annotation":
                continue
            if item is None:
                continue
            if key == "only" and item is False:
                continue
            normalized[key] = _canonicalize_annotation_value(item)
        return normalized
    if isinstance(value, list):
        return [_canonicalize_annotation_value(item) for item in value]
    return value


def _modifier_metadata_for_compare(value: dict[str, Any] | None) -> dict[str, Any]:
    return _canonicalize_annotation_value(value or {})


class AnnotationService:
    def __init__(self, database: DatasetDatabase, taxonomy: TaxonomyEngine,
                 media: MediaService):
        self.database = database
        self.taxonomy = taxonomy
        self.media = media
        self.taxonomy_version_id = f"{taxonomy.taxonomy_id}:v{taxonomy.taxonomy_version}"

    def import_video(self, annotation_dataset_id: str, path: str) -> dict[str, Any]:
        dataset = self.database.get_annotation_dataset(annotation_dataset_id)
        if dataset is None:
            raise ValueError(f"Unknown Annotation Dataset: {annotation_dataset_id}")
        source = self.media.probe_video(path)
        existing = self.database.connection.execute(
            """
            SELECT * FROM source_videos
            WHERE annotation_dataset_id = ? AND source_path = ?
            """,
            (annotation_dataset_id, source["path"]),
        ).fetchone()
        if existing:
            stored = json.loads(existing["metadata_json"])
            if stored.get("sha256") != source["sha256"]:
                raise ValueError(
                    "The source file changed after import. Add it as a new source rather than "
                    "silently replacing its identity."
                )
            result = dict(existing)
            result["metadata"] = stored
            return result
        source_id = _new_id()
        self.database.create_source_video(
            source_id,
            annotation_dataset_id,
            source["path"],
            metadata=source,
        )
        return {
            "id": source_id,
            "annotation_dataset_id": annotation_dataset_id,
            "source_path": source["path"],
            "metadata": source,
        }

    def create_clip(self, annotation_dataset_id: str, source_video_id: str,
                    start_ms: int, end_ms: int) -> dict[str, Any]:
        source = self.database.get_source_video(source_video_id)
        if source is None or source["annotation_dataset_id"] != annotation_dataset_id:
            raise ValueError("Clip source must belong to the selected Annotation Dataset.")
        media_info = json.loads(source["metadata_json"])
        if not media_info.get("duration_ms"):
            media_info = self.media.probe_video(source["source_path"])
        if end_ms > media_info["duration_ms"]:
            raise ValueError("Clip end time exceeds the source video duration.")
        clip = self.database.create_clip(
            _new_id(), annotation_dataset_id, source_video_id, start_ms, end_ms
        )
        self.database.set_clip_workflow_status(clip["id"], "proposed")
        return clip

    def create_generated_proposal(
        self,
        annotation_dataset_id: str,
        source_video_id: str,
        start_ms: int,
        end_ms: int,
        *,
        generation_id: str,
        candidate_id: str,
        parent_candidate_id: str | None,
        start_uncertainty_ms: int,
        end_uncertainty_ms: int,
        provenance: dict[str, Any],
        mean_confidence: float,
        detection_count: int,
    ) -> dict[str, Any]:
        """Persist an unclassified AI interval and its complete review provenance."""
        source = self.database.get_source_video(source_video_id)
        if source is None or source["annotation_dataset_id"] != annotation_dataset_id:
            raise ValueError("Clip source must belong to the selected Annotation Dataset.")
        media_info = json.loads(source["metadata_json"])
        if not media_info.get("duration_ms"):
            media_info = self.media.probe_video(source["source_path"])
        if end_ms > media_info["duration_ms"]:
            raise ValueError("Clip end time exceeds the source video duration.")
        return self.database.create_generated_clip(
            _new_id(),
            annotation_dataset_id,
            source_video_id,
            start_ms,
            end_ms,
            generation_id=generation_id,
            candidate_id=candidate_id,
            parent_candidate_id=parent_candidate_id,
            start_uncertainty_ms=start_uncertainty_ms,
            end_uncertainty_ms=end_uncertainty_ms,
            provenance=provenance,
            workflow_evidence={
                "summary": (
                    "Unclassified YOLO action_event evidence; "
                    f"{detection_count} sampled detections, "
                    f"mean confidence {mean_confidence:.3f}. "
                    "Estimated interval; human boundary and label review required."
                ),
                "mean_confidence": mean_confidence,
                "detection_count": detection_count,
                "generation_id": generation_id,
            },
        )

    def revise_clip(self, clip_id: str, start_ms: int, end_ms: int,
                    *, actor: str = "local_user") -> dict[str, Any]:
        self.database._require_text(actor, "actor")
        clip = self.database.get_clip(clip_id)
        if clip is None:
            raise ValueError(f"Unknown Clip: {clip_id}")
        source = self.database.get_source_video(clip["source_video_id"])
        if source is None:
            raise RuntimeError("Clip source no longer exists.")
        media_info = json.loads(source["metadata_json"])
        if not media_info.get("duration_ms"):
            media_info = self.media.probe_video(clip["source_path"])
        if end_ms > media_info["duration_ms"]:
            raise ValueError("Clip end time exceeds the source video duration.")
        return self.database.revise_clip(
            clip_id, start_ms, end_ms, metadata={"actor": actor, "edited_at": _utc_now()}
        )

    def save_annotation(self, clip_id: str, main_tags: list[dict[str, Any]],
                        sub_tags: list[dict[str, Any]] | None = None, *,
                        actor: str = "local_user",
                        review_status: str = "unverified",
                        source_suggestion_id: str | None = None,
                        origin: str | None = None,
                        modifier_metadata: dict[str, Any] | None = None,
                        allow_unchanged_reuse: bool = True) -> dict[str, Any]:
        self.database._require_text(actor, "actor")
        if review_status not in _REVIEW_STATUSES:
            raise ValueError(f"Unsupported annotation review status: {review_status}")
        clip = self.database.get_clip(clip_id)
        if clip is None:
            raise ValueError(f"Unknown Clip: {clip_id}")
        dataset = self.database.get_annotation_dataset(clip["annotation_dataset_id"])
        if dataset is None:
            raise RuntimeError("Clip is not linked to an Annotation Dataset.")
        if dataset["taxonomy_version_id"] != self.taxonomy_version_id:
            raise ValueError(
                "The Annotation Dataset taxonomy version does not match the loaded taxonomy."
            )
        previous = self.database.latest_annotation(clip_id)
        previous_sub_tags = (
            json.loads(previous["sub_tags_json"]) if previous else []
        )
        if modifier_metadata is None:
            migration = self.taxonomy.migrate_annotation_modifiers(
                main_tags,
                sub_tags or [],
                source_annotation=previous,
            )
            normalized_main_tags = migration["main_tags"]
            normalized_sub_tags = migration["sub_tags"]
            modifier_metadata = self.taxonomy.resolve_annotation_modifier_migration(
                migration,
                normalized_main_tags,
            )
        else:
            normalized_main_tags = [dict(tag) for tag in main_tags]
            normalized_sub_tags = [dict(tag) for tag in (sub_tags or [])]

        if previous is not None and allow_unchanged_reuse:
            previous_main = _canonicalize_annotation_value(
                json.loads(previous["main_tags_json"])
            )
            previous_sub = _canonicalize_annotation_value(
                json.loads(previous["sub_tags_json"])
            )
            previous_modifier = _modifier_metadata_for_compare(
                json.loads(previous.get("modifier_metadata_json") or "{}")
            )
            candidate_main = _canonicalize_annotation_value(
                [dict(tag) for tag in normalized_main_tags]
            )
            candidate_sub = _canonicalize_annotation_value(
                [dict(tag) for tag in normalized_sub_tags]
            )
            candidate_modifier = _modifier_metadata_for_compare(modifier_metadata)
            if (
                previous_main == candidate_main
                and previous_sub == candidate_sub
                and previous_modifier == candidate_modifier
            ):
                return previous
        main_tags_for_validation = []
        for tag in normalized_main_tags:
            attributes = list(tag.get("attributes", []))
            if len(attributes) != len(set(attributes)):
                raise ValueError(
                    f"Main Tag {tag['code']!r} contains a duplicate attribute."
                )
            main_tags_for_validation.append(
                {
                    "code": tag["code"],
                    "attributes": attributes,
                    **({"modifier": tag["modifier"]} if tag.get("modifier") else {}),
                }
            )

        sub_tags_for_validation = []
        preserved_legacy_sub_tags = []
        previous_legacy_sub_tags = {
            (tag["code"], bool(tag.get("only", False)))
            for tag in previous_sub_tags
            if not self.taxonomy.is_sub_tag(tag["code"])
        }
        for tag in normalized_sub_tags:
            code = tag["code"]
            only = bool(tag.get("only", False))
            if not self.taxonomy.is_sub_tag(code):
                if (code, only) not in previous_legacy_sub_tags:
                    raise ValueError(
                        f"Unknown General Sub Tag cannot be newly added: {code!r}"
                    )
                preserved_legacy_sub_tags.append({"code": code, "only": only})
                continue
            sub_tags_for_validation.append({"code": code, "only": only})

        record = FinalTagRecord(
            main_tags=[
                MainTagInstance(
                    code=tag["code"],
                    attributes=list(tag.get("attributes", [])),
                    modifier=tag.get("modifier"),
                )
                for tag in main_tags_for_validation
            ],
            sub_tags=[
                SubTagInstance(code=tag["code"], only=bool(tag.get("only", False)))
                for tag in sub_tags_for_validation
            ],
            provenance="human_annotation",
        )
        errors = self.taxonomy.validate(record)
        if errors:
            raise ValueError("Invalid annotation: " + "; ".join(errors))
        if len({tag.code for tag in record.main_tags}) != len(record.main_tags):
            raise ValueError("An annotation cannot repeat a Main Tag.")
        annotation_id = _new_id()
        origin = origin or ("user_corrected" if previous else "user_created")
        if origin not in _ANNOTATION_ORIGINS:
            raise ValueError(f"Unsupported annotation origin: {origin}")
        if origin == "ai_accepted_by_user" and not source_suggestion_id:
            raise ValueError("AI-accepted annotations must reference their model suggestion.")
        if source_suggestion_id:
            suggestion = self.database.connection.execute(
                """
                SELECT annotation_dataset_id, clip_id
                FROM model_suggestions WHERE id = ?
                """,
                (source_suggestion_id,),
            ).fetchone()
            if suggestion is None or suggestion["annotation_dataset_id"] != clip["annotation_dataset_id"]:
                raise ValueError("Annotation correction references an unrelated suggestion.")
            if suggestion["clip_id"] not in (None, clip_id):
                raise ValueError("Annotation correction references a suggestion for another clip.")
            origin = "user_corrected"
        persisted_main_tags = [
            {
                "code": tag.code,
                "attributes": tag.attributes,
                **({"modifier": tag.modifier} if tag.modifier else {}),
            }
            for tag in record.main_tags
        ]
        persisted_sub_tags = [
            {"code": tag.code, "only": tag.only}
            for tag in record.sub_tags
        ] + preserved_legacy_sub_tags
        return self.database.create_annotation(
            annotation_id,
            clip_id,
            int(previous["revision"]) + 1 if previous else 1,
            dataset["taxonomy_version_id"],
            persisted_main_tags,
            persisted_sub_tags,
            review_state="confirmed" if review_status == "verified" else "needs_review",
            provenance=origin,
            origin=origin,
            review_status=review_status,
            created_by=actor,
            source_suggestion_id=source_suggestion_id,
            supersedes_id=previous["id"] if previous else None,
            modifier_metadata=modifier_metadata,
        )

    def review_annotation(self, annotation_id: str, review_status: str, *,
                          actor: str) -> dict[str, Any]:
        self.database._require_text(actor, "actor")
        if review_status not in _REVIEW_STATUSES:
            raise ValueError(f"Unsupported annotation review status: {review_status}")
        annotation = self.database.get_annotation(annotation_id)
        if annotation is None:
            raise ValueError(f"Unknown Annotation Revision: {annotation_id}")
        latest = self.database.latest_annotation(annotation["clip_id"])
        if latest is None or latest["id"] != annotation["id"]:
            raise ValueError(
                "Only the latest annotation revision can be explicitly reviewed."
            )
        migration = self.taxonomy.migrate_annotation_modifiers(
            json.loads(annotation["main_tags_json"]),
            json.loads(annotation["sub_tags_json"]),
            existing_metadata=json.loads(
                annotation.get("modifier_metadata_json") or "{}"
            ),
            source_annotation=annotation,
        )
        return self.save_annotation(
            annotation["clip_id"],
            migration["main_tags"],
            migration["sub_tags"],
            actor=actor,
            review_status=review_status,
            source_suggestion_id=annotation["source_suggestion_id"],
            origin=annotation["origin"],
            modifier_metadata=self.taxonomy.resolve_annotation_modifier_migration(
                migration,
                migration["main_tags"],
            ),
            allow_unchanged_reuse=False,
        )


class ModelSuggestionService:
    def __init__(self, database: DatasetDatabase):
        self.database = database

    @staticmethod
    def _bbox(value: Any, width: int, height: int) -> list[float]:
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            raise ValueError("Detection bounding box must contain x1, y1, x2, y2.")
        try:
            bbox = [float(item) for item in value]
        except (TypeError, ValueError) as exc:
            raise ValueError("Detection bounding box must contain finite coordinates.") from exc
        if not all(math.isfinite(item) for item in bbox):
            raise ValueError("Detection bounding box must contain finite coordinates.")
        x1, y1, x2, y2 = bbox
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Detection bounding box must be within its source frame.")
        return bbox

    def record_suggestion(self, *, annotation_dataset_id: str,
                          source_video_id: str, model_id: str, task: str,
                          checkpoint_ref: str, model_version: str,
                          class_id: int, predicted_label: str, confidence: float,
                          timestamp_ms: int, frame_width: int, frame_height: int,
                          clip_id: str | None = None,
                          bbox_xyxy: list[float] | None = None,
                          checkpoint_sha256: str | None = None,
                          action_predictions: list[dict[str, Any]] | None = None,
                          crop_metadata: dict[str, Any] | None = None,
                          inference_mode: str = "unknown") -> dict[str, Any]:
        for value, name in (
            (checkpoint_ref, "checkpoint_ref"),
            (model_version, "model_version"),
        ):
            self.database._require_text(value, name)
        if checkpoint_sha256 is not None and not _SHA256.fullmatch(checkpoint_sha256):
            raise ValueError("checkpoint_sha256 must be a lowercase SHA-256 digest.")
        if inference_mode not in {
            "verified_contract", "experimental_unvalidated", "synthetic_fixture", "unknown"
        }:
            raise ValueError(f"Unsupported inference mode: {inference_mode}")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("Suggestion confidence must be a number from 0 to 1.")
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Suggestion confidence must be a number from 0 to 1.")
        if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, int) or timestamp_ms < 0:
            raise ValueError("Suggestion timestamp must be a non-negative integer.")
        if (
            isinstance(frame_width, bool)
            or isinstance(frame_height, bool)
            or not isinstance(frame_width, int)
            or not isinstance(frame_height, int)
            or frame_width <= 0
            or frame_height <= 0
        ):
            raise ValueError("Suggestion frame dimensions must be positive.")
        if isinstance(class_id, bool) or not isinstance(class_id, int):
            raise ValueError("Suggestion class id must be an integer.")
        if model_id == "yolo":
            classes = YOLO_CLASSES
            expected_task = "detection"
            bbox = self._bbox(bbox_xyxy, frame_width, frame_height)
            class_map_ref = "ai.model_registry.YOLO_CLASSES"
            class_map_sha256 = hashlib.sha256(
                json.dumps(
                    {str(index): YOLO_CLASSES[index] for index in sorted(YOLO_CLASSES)},
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
        elif model_id == "action":
            classes = {index: label for label, index in ACTION_CLASSES.items()}
            expected_task = "action_group"
            bbox = None
            if not crop_metadata:
                raise ValueError("Action suggestions must retain crop and source-frame provenance.")
            class_map_path = MODEL_REGISTRY["action"].resolved_class_map()
            class_map_ref = str(class_map_path)
            if class_map_path and class_map_path.is_file():
                class_map_sha256 = sha256_file(class_map_path)
            else:
                class_map_sha256 = hashlib.sha256(
                    json.dumps(ACTION_CLASSES, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
        else:
            raise ValueError(f"Unsupported suggestion model: {model_id}")
        if task != expected_task:
            raise ValueError(f"Model {model_id!r} requires task {expected_task!r}.")
        if isinstance(class_id, bool) or class_id not in classes:
            raise ValueError(f"Invalid {model_id} class id: {class_id!r}")
        if predicted_label != classes[class_id]:
            raise ValueError("Predicted label does not match the model's class id mapping.")
        for item in action_predictions or []:
            if item.get("label") not in set(ACTION_CLASSES):
                raise ValueError(f"Unknown associated action prediction: {item.get('label')!r}")
            item_confidence = item.get("confidence")
            if (
                isinstance(item_confidence, bool)
                or not isinstance(item_confidence, (int, float))
                or not math.isfinite(item_confidence)
                or not 0 <= item_confidence <= 1
            ):
                raise ValueError("Associated action prediction confidence must be from 0 to 1.")
        source = self.database.get_source_video(source_video_id)
        if source is None or source["annotation_dataset_id"] != annotation_dataset_id:
            raise ValueError("Suggestion source must belong to the selected Annotation Dataset.")
        source_metadata = json.loads(source["metadata_json"])
        if source_metadata.get("duration_ms") is not None and timestamp_ms >= source_metadata["duration_ms"]:
            raise ValueError("Suggestion timestamp is beyond the source video's duration.")
        if clip_id:
            clip = self.database.get_clip(clip_id)
            if (
                clip is None
                or clip["annotation_dataset_id"] != annotation_dataset_id
                or clip["source_video_id"] != source_video_id
            ):
                raise ValueError("Suggestion Clip and source-video relationship do not match.")
            if not clip["start_ms"] <= timestamp_ms < clip["end_ms"]:
                raise ValueError("Suggestion timestamp is outside its Clip interval.")
        suggestion_id = _new_id()
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO model_suggestions(
                    id, annotation_dataset_id, source_video_id, clip_id, model_id, task,
                    checkpoint_ref, checkpoint_sha256, model_version, class_id,
                    class_map_ref, class_map_sha256, predicted_label, confidence,
                    timestamp_ms, frame_width, frame_height,
                    bbox_json, action_predictions_json, crop_metadata_json, inference_mode
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    suggestion_id, annotation_dataset_id, source_video_id, clip_id,
                    model_id, task, checkpoint_ref, checkpoint_sha256, model_version,
                    class_id, class_map_ref, class_map_sha256, predicted_label,
                    float(confidence), timestamp_ms,
                    frame_width, frame_height,
                    json.dumps(bbox) if bbox is not None else None,
                    json.dumps(action_predictions or [], sort_keys=True),
                    json.dumps(crop_metadata or {}, sort_keys=True),
                    inference_mode,
                ),
            )
        row = self.database.connection.execute(
            "SELECT * FROM model_suggestions WHERE id = ?", (suggestion_id,)
        ).fetchone()
        return dict(row)

    def decide(self, suggestion_id: str, decision: str, *, actor: str,
               corrected_label: str | None = None,
               corrected_bbox_xyxy: list[float] | None = None,
               note: str = "") -> dict[str, Any]:
        self.database._require_text(actor, "actor")
        if decision not in {"accepted", "rejected", "corrected"}:
            raise ValueError("Suggestion decision must be accepted, rejected, or corrected.")
        with self.database.transaction() as connection:
            suggestion = connection.execute(
                "SELECT * FROM model_suggestions WHERE id = ?", (suggestion_id,)
            ).fetchone()
            if suggestion is None:
                raise ValueError(f"Unknown Model Suggestion: {suggestion_id}")
            previous = connection.execute(
                """
                SELECT * FROM model_suggestion_decisions
                WHERE suggestion_id = ? ORDER BY revision DESC LIMIT 1
                """,
                (suggestion_id,),
            ).fetchone()
            revision = int(previous["revision"]) + 1 if previous else 1
            final_label = suggestion["predicted_label"]
            final_bbox = json.loads(suggestion["bbox_json"]) if suggestion["bbox_json"] else None
            frame_annotation_id = None
            if decision == "corrected":
                if not corrected_label:
                    raise ValueError("A corrected suggestion requires a corrected label.")
                final_label = corrected_label
            if suggestion["task"] == "detection":
                classes = YOLO_CLASSES
                class_id_by_label = {label: index for index, label in classes.items()}
                if final_label not in class_id_by_label:
                    raise ValueError("Corrected detection label is outside the YOLO class map.")
                crop_metadata = json.loads(suggestion["crop_metadata_json"])
                frame_index = crop_metadata.get("frame_index")
                if (
                    isinstance(frame_index, bool)
                    or not isinstance(frame_index, int)
                    or frame_index < 0
                ):
                    frame_index = None
                source_frame_sha256 = crop_metadata.get("source_frame_sha256")
                if (
                    not isinstance(source_frame_sha256, str)
                    or not _SHA256.fullmatch(source_frame_sha256)
                ):
                    source_frame_sha256 = None
                timestamp_method = crop_metadata.get("timestamp_method")
                if not isinstance(timestamp_method, str) or not timestamp_method:
                    timestamp_method = None
                if decision == "corrected":
                    final_bbox = self._bbox(
                        corrected_bbox_xyxy,
                        int(suggestion["frame_width"]),
                        int(suggestion["frame_height"]),
                    )
                if decision != "rejected":
                    frame_annotation_id = _new_id()
                    supersedes = connection.execute(
                        """
                        SELECT id FROM frame_annotations
                        WHERE source_suggestion_id = ?
                        ORDER BY created_at DESC LIMIT 1
                        """,
                        (suggestion_id,),
                    ).fetchone()
                    connection.execute(
                        """
                        INSERT INTO frame_annotations(
                            id, annotation_dataset_id, source_video_id, clip_id,
                            timestamp_ms, frame_width, frame_height, class_id, class_code,
                            bbox_json, origin, review_status, actor,
                            source_suggestion_id, supersedes_id, frame_index,
                            source_frame_sha256, timestamp_method
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unverified', ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            frame_annotation_id,
                            suggestion["annotation_dataset_id"],
                            suggestion["source_video_id"],
                            suggestion["clip_id"],
                            suggestion["timestamp_ms"],
                            suggestion["frame_width"],
                            suggestion["frame_height"],
                            class_id_by_label[final_label],
                            final_label,
                            json.dumps(final_bbox),
                            "ai_accepted_by_user" if decision == "accepted" else "user_corrected",
                            actor,
                            suggestion_id,
                            supersedes["id"] if supersedes else None,
                            frame_index,
                            source_frame_sha256,
                            timestamp_method,
                        ),
                    )
            elif decision == "corrected":
                action_labels = set(ACTION_CLASSES)
                if final_label not in action_labels:
                    raise ValueError("Corrected action label is outside the Action class map.")
            connection.execute(
                """
                INSERT INTO model_suggestion_decisions(
                    id, suggestion_id, revision, decision, actor, note,
                    final_label, final_bbox_json, frame_annotation_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _new_id(), suggestion_id, revision, decision, actor, note,
                    final_label if decision != "rejected" else None,
                    json.dumps(final_bbox) if final_bbox is not None and decision != "rejected" else None,
                    frame_annotation_id,
                ),
            )
            connection.execute(
                "UPDATE model_suggestions SET current_status = ? WHERE id = ?",
                (decision, suggestion_id),
            )
        row = self.database.connection.execute(
            """
            SELECT * FROM model_suggestion_decisions
            WHERE suggestion_id = ? ORDER BY revision DESC LIMIT 1
            """,
            (suggestion_id,),
        ).fetchone()
        return dict(row)

    def review_frame_annotation(self, annotation_id: str, review_status: str, *,
                                actor: str) -> dict[str, Any]:
        self.database._require_text(actor, "actor")
        if review_status not in _REVIEW_STATUSES:
            raise ValueError(f"Unsupported frame review status: {review_status}")
        with self.database.transaction() as connection:
            previous = connection.execute(
                "SELECT * FROM frame_annotations WHERE id = ?", (annotation_id,)
            ).fetchone()
            if previous is None:
                raise ValueError(f"Unknown Frame Annotation: {annotation_id}")
            new_id = _new_id()
            connection.execute(
                """
                INSERT INTO frame_annotations(
                    id, annotation_dataset_id, source_video_id, clip_id, timestamp_ms,
                    frame_width, frame_height, class_id, class_code, bbox_json,
                    origin, review_status, actor, source_suggestion_id, supersedes_id,
                    frame_index, source_frame_sha256, timestamp_method
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id, previous["annotation_dataset_id"], previous["source_video_id"],
                    previous["clip_id"], previous["timestamp_ms"], previous["frame_width"],
                    previous["frame_height"], previous["class_id"], previous["class_code"],
                    previous["bbox_json"], previous["origin"], review_status, actor,
                    previous["source_suggestion_id"], previous["id"],
                    previous["frame_index"], previous["source_frame_sha256"],
                    previous["timestamp_method"],
                ),
            )
        row = self.database.connection.execute(
            "SELECT * FROM frame_annotations WHERE id = ?", (new_id,)
        ).fetchone()
        return dict(row)

    def list_suggestions(self, annotation_dataset_id: str) -> list[dict[str, Any]]:
        rows = self.database.connection.execute(
            """
            SELECT s.*,
                   d.decision AS latest_decision,
                   d.actor AS latest_actor,
                   d.final_label AS latest_final_label
            FROM model_suggestions AS s
            LEFT JOIN model_suggestion_decisions AS d
              ON d.suggestion_id = s.id
             AND d.revision = (
                 SELECT MAX(revision) FROM model_suggestion_decisions
                 WHERE suggestion_id = s.id
             )
            WHERE s.annotation_dataset_id = ?
            ORDER BY s.created_at, s.id
            """,
            (annotation_dataset_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def feedback_report(self, annotation_dataset_id: str) -> dict[str, Any]:
        rows = self.database.connection.execute(
            """
            SELECT s.model_id, s.checkpoint_ref, s.model_version, s.predicted_label,
                   s.confidence, d.decision
            FROM model_suggestions AS s
            LEFT JOIN model_suggestion_decisions AS d
              ON d.suggestion_id = s.id
             AND d.revision = (
                 SELECT MAX(revision) FROM model_suggestion_decisions
                 WHERE suggestion_id = s.id
             )
            WHERE s.annotation_dataset_id = ?
            ORDER BY s.model_id, s.model_version, s.predicted_label
            """,
            (annotation_dataset_id,),
        ).fetchall()
        groups: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for row in rows:
            key = (
                row["model_id"], row["checkpoint_ref"],
                row["model_version"], row["predicted_label"],
            )
            group = groups.setdefault(
                key,
                {
                    "model_id": key[0],
                    "checkpoint_ref": key[1],
                    "model_version": key[2],
                    "predicted_label": key[3],
                    "suggestions": 0,
                    "pending": 0,
                    "accepted": 0,
                    "rejected": 0,
                    "corrected": 0,
                },
            )
            group["suggestions"] += 1
            group[row["decision"] or "pending"] += 1
        report = []
        for group in groups.values():
            resolved = group["accepted"] + group["rejected"] + group["corrected"]
            group["resolved"] = resolved
            group["acceptance_rate"] = group["accepted"] / resolved if resolved else None
            group["correction_rate"] = group["corrected"] / resolved if resolved else None
            report.append(group)
        return {
            "groups": report,
            "correctness_metrics": None,
            "interpretation": (
                "Acceptance and correction rates describe review decisions, not model accuracy. "
                "No independent verified ground truth is currently attached to suggestions."
            ),
        }
