from __future__ import annotations

import hashlib
import itertools
import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from PIL import Image

from .support.model_registry import ACTION_CLASS_MAP_VERSION
from .support.yolo.yolo_utils import extract_detection_crop

from .dataset_builder import ActionGroupClassifierDatasetBuilder
from .dataset_builder import DatasetQuota
from .action_candidates import load_action_group_main_tag_candidates
from .media import MediaService, sha256_file
from .taxonomy import TaxonomyEngine


_MIN_FRAME_COUNT = 3
_MIN_SPAN_MS = 1000
_MAX_CANDIDATE_FRAMES = 60
_NEAR_DUPLICATE_BITS = 4
_ACTION_CROP_CONTRACT = "verified_action_event_bbox_v1"


class ActionSampleCollectionService:
    """Collects immutable frame crops only from verified annotations and detections."""

    def __init__(
        self,
        database: Any,
        media: MediaService,
        dataset_root: str | Path,
        quotas: Mapping[str, Mapping[str, Any]],
    ):
        self.database = database
        self.media = media
        self.builder = ActionGroupClassifierDatasetBuilder(
            dataset_root,
            DatasetQuota.from_mapping(quotas["action_group_classifier"]),
            database=database,
        )
        self._candidates = load_action_group_main_tag_candidates(TaxonomyEngine())

    def collect_clip(
        self,
        clip_id: str,
        *,
        snapshot: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if snapshot is not None and hasattr(snapshot, "clip_id"):
            clip = {
                "id": snapshot.clip_id,
                "clip_revision": snapshot.clip_revision,
                "source_video_id": snapshot.source_video_id,
                "annotation_dataset_id": snapshot.annotation_dataset_id,
                "source_path": snapshot.source_path,
                "start_ms": snapshot.start_ms,
                "end_ms": snapshot.end_ms,
            }
            if snapshot.annotation is None:
                annotation = None
            else:
                annotation = {
                    "id": snapshot.annotation_revision_id,
                    "revision": snapshot.annotation_revision,
                    "main_tags_json": json.dumps(
                        snapshot.annotation["main_tags"], sort_keys=True
                    ),
                    "sub_tags_json": json.dumps(
                        snapshot.annotation["sub_tags"], sort_keys=True
                    ),
                    "modifier_metadata_json": json.dumps(
                        snapshot.annotation.get("modifier_metadata", {}),
                        sort_keys=True,
                    ),
                    "review_status": snapshot.annotation["review_status"],
                    "review_state": (
                        "confirmed"
                        if snapshot.annotation["review_status"] == "verified"
                        else "needs_review"
                    ),
                    "origin": snapshot.annotation["origin"],
                    "taxonomy_version_id": snapshot.taxonomy_version_id,
                    "created_at": snapshot.annotation.get("created_at"),
                    "review_state": snapshot.review_state,
                }
        elif snapshot is not None:
            snapshot_clip = snapshot["clip"] if "clip" in snapshot else snapshot
            clip = dict(snapshot_clip)
            clip["clip_revision"] = int(snapshot_clip.get("clip_revision", 1))
            snapshot_annotation = snapshot.get("annotation")
            if snapshot_annotation is None:
                annotation = None
            else:
                annotation = dict(snapshot_annotation)
                if "review_state" not in annotation:
                    annotation["review_state"] = snapshot.get("review_state", "draft")
        else:
            clip = self.database.get_clip(clip_id)
        if clip is None:
            raise ValueError(f"Unknown Clip: {clip_id}")
        workflow_state = self.database.get_clip_workflow_state(clip_id)
        if workflow_state is not None and workflow_state["status"] != "approved":
            return {
                "status": "waiting",
                "reason": "clip_workflow_not_approved",
                "sample_count": 0,
            }
        if snapshot is None:
            annotation = self.database.latest_annotation(clip_id)
        if (
            annotation is None
            or annotation["review_status"] != "verified"
            or annotation["review_state"] != "confirmed"
            or annotation["origin"]
            not in {"user_created", "user_corrected", "ai_accepted_by_user"}
        ):
            return {
                "status": "waiting",
                "reason": "clip_annotation_not_human_verified",
                "sample_count": 0,
            }
        action_class = self._action_class(json.loads(annotation["main_tags_json"]))
        if action_class is None:
            return {"status": "ineligible", "reason": "main_tags_do_not_map_unambiguously", "sample_count": 0}

        source = self.database.get_source_video(clip["source_video_id"])
        if source is None:
            raise RuntimeError(f"Clip source-video record is missing: {clip['source_video_id']}")
        source_metadata = json.loads(source["metadata_json"])
        source_sha256 = sha256_file(source["source_path"])
        if snapshot is not None and hasattr(snapshot, "source_sha256"):
            if not isinstance(snapshot.source_sha256, str) or len(snapshot.source_sha256) != 64:
                raise ValueError("Export snapshot source SHA-256 is missing or invalid.")
            if source_sha256 != snapshot.source_sha256:
                raise ValueError(
                    "Live source SHA-256 differs from the export snapshot source identity."
                )
        elif snapshot is not None:
            snapshot_source_sha256 = snapshot.get("source_sha256")
            if not isinstance(snapshot_source_sha256, str) or len(snapshot_source_sha256) != 64:
                raise ValueError("Snapshot source SHA-256 is missing or invalid.")
            if source_sha256 != snapshot_source_sha256:
                raise ValueError(
                    "Live source SHA-256 differs from the export snapshot source identity."
                )
        if source_metadata.get("sha256") and source_metadata["sha256"] != source_sha256:
            raise ValueError("Source video changed after import; Action samples were not collected.")

        existing_groups, used_frame_ids = self._existing_samples(
            clip_id, annotation["id"]
        )
        all_frame_rows = self._verified_action_frames(
            clip_id,
            int(clip["start_ms"]),
            int(clip["end_ms"]),
            annotation.get("created_at"),
        )
        current_frame_ids = {row["id"] for row in all_frame_rows}
        for group_id, group in existing_groups.items():
            if (
                len(group["sampled_frame_ids"]) == _MIN_FRAME_COUNT
                and group["sampled_frame_ids"] == group["expected_frame_ids"]
                and group["sampled_frame_ids"].issubset(current_frame_ids)
            ):
                return {
                    "status": "already_collected",
                    "reason": "verified_evidence_group_already_collected",
                    "sample_group_id": group_id,
                    "sample_count": 0,
                    "already_present_count": _MIN_FRAME_COUNT,
                    "persistence_verified": True,
                }

        frame_rows = [
            row for row in all_frame_rows if row["id"] not in used_frame_ids
        ]
        if len(frame_rows) < _MIN_FRAME_COUNT:
            return {
                "status": "waiting",
                "reason": "fewer_than_three_new_verified_action_frames",
                "verified_frame_count": len(frame_rows),
                "sample_count": 0,
            }

        candidates = self._decode_candidates(
            frame_rows,
            source["source_path"],
            source_metadata,
        )
        selected = self._select_frame_group(candidates)
        if selected is None:
            return {
                "status": "waiting",
                "reason": "insufficient_distinct_frames_or_temporal_span",
                "verified_frame_count": len(frame_rows),
                "decoded_frame_count": len(candidates),
                "sample_count": 0,
            }

        evidence = [
            {
                "frame_annotation_id": item["annotation"]["id"],
                "timestamp_ms": item["frame_info"]["timestamp_ms"],
                "frame_index": item["frame_info"]["frame_index"],
                "source_frame_sha256": item["frame_info"]["frame_sha256"],
                "timestamp_method": item["frame_info"]["timestamp_method"],
            }
            for item in selected
        ]
        evidence_ids = [item["frame_annotation_id"] for item in evidence]
        group_id = hashlib.sha256(
            (
                f"{source_sha256}:{clip_id}:{annotation['id']}:"
                f"{action_class}:{':'.join(evidence_ids)}"
            ).encode("utf-8")
        ).hexdigest()

        samples = []
        for item in selected:
            frame_annotation = item["annotation"]
            frame_info = item["frame_info"]
            crop_bytes = item["crop_bytes"]
            crop_digest = hashlib.sha256(crop_bytes).hexdigest()
            sample_id = "action-" + hashlib.sha256(
                (
                    f"{source_sha256}:{clip_id}:{annotation['id']}:"
                    f"{frame_annotation['id']}:{action_class}:{crop_digest}"
                ).encode("utf-8")
            ).hexdigest()[:48]
            bbox = json.loads(frame_annotation["bbox_json"])
            metadata = {
                "sample_contract": "reviewed_action_frame_v1",
                "sample_group_id": group_id,
                "sample_group_frame_ids": evidence_ids,
                "source_video_id": clip["source_video_id"],
                "source_sha256": source_sha256,
                "annotation_dataset_id": clip["annotation_dataset_id"],
                "clip_id": clip_id,
                "clip_revision": int(clip["clip_revision"]),
                "clip_start_ms": int(clip["start_ms"]),
                "clip_end_ms": int(clip["end_ms"]),
                "split": self._split_for_source(source_sha256),
                "review_status": "verified",
                "annotation_id": annotation["id"],
                "annotation_revision": int(annotation["revision"]),
                "annotation_review_status": annotation["review_status"],
                "annotation_origin": annotation["origin"],
                "taxonomy_version_id": annotation["taxonomy_version_id"],
                "main_tags": json.loads(annotation["main_tags_json"]),
                "action_class": action_class,
                "class_map": self.builder.class_map(),
                "class_map_version": ACTION_CLASS_MAP_VERSION,
                "class_map_sha256": self.builder.class_map_sha256(),
                "frame_annotation_id": frame_annotation["id"],
                "frame_annotation_ids": evidence_ids,
                "frame_evidence": evidence,
                "timestamp_ms": int(frame_info["timestamp_ms"]),
                "frame_index": int(frame_info["frame_index"]),
                "timestamp_method": frame_info["timestamp_method"],
                "frame_width": int(frame_info["width"]),
                "frame_height": int(frame_info["height"]),
                "origin": frame_annotation["origin"],
                "crop_provenance": {
                    "input_contract": _ACTION_CROP_CONTRACT,
                    "source_frame_sha256": frame_info["frame_sha256"],
                    "frame_index": int(frame_info["frame_index"]),
                    "timestamp_method": frame_info["timestamp_method"],
                    "bbox_xyxy": bbox,
                    "frame_width": int(frame_info["width"]),
                    "frame_height": int(frame_info["height"]),
                    "crop_sha256": crop_digest,
                    "color_format": "BGR",
                },
            }
            samples.append((sample_id, {"image": crop_bytes}, metadata))
        results = self.builder.add_sample_group_automatically(group_id, samples)
        already_present_count = sum(
            bool(result.get("already_present")) for result in results
        )
        added_count = len(results) - already_present_count
        return {
            "status": "collected" if added_count else "already_collected",
            "action_class": action_class,
            "sample_group_id": group_id,
            "selected_frame_annotation_ids": evidence_ids,
            "sample_count": added_count,
            "already_present_count": already_present_count,
            "persistence_verified": True,
            "versions": sorted({result["version"] for result in results}),
        }

    def _action_class(self, main_tags: list[dict[str, Any]]) -> str | None:
        groups_by_tag = {
            tag: group
            for group, tags in self._candidates.items()
            for tag in tags
        }
        mapped = {
            groups_by_tag[tag["code"]]
            for tag in main_tags
            if isinstance(tag, dict) and tag.get("code") in groups_by_tag
        }
        return next(iter(mapped)) if len(mapped) == 1 else None

    def _existing_samples(
        self, clip_id: str, annotation_id: str
    ) -> tuple[dict[str, dict[str, set[str]]], set[str]]:
        groups: dict[str, dict[str, set[str]]] = {}
        used_frame_ids = set()
        for version in self.builder.list_versions():
            root = self.builder._existing_version_root(version)
            manifest = self.builder._read_manifest(root / "manifest.json")
            for sample in manifest.get("samples", []):
                metadata = sample.get("metadata", {})
                if metadata.get("clip_id") != clip_id:
                    continue
                self.builder._verify_persisted_action_sample(sample, version)
                frame_id = metadata.get("frame_annotation_id")
                if isinstance(frame_id, str):
                    used_frame_ids.add(frame_id)
                if metadata.get("annotation_id") != annotation_id:
                    continue
                group_id = metadata.get("sample_group_id")
                evidence_ids = metadata.get("sample_group_frame_ids")
                if not isinstance(group_id, str) or not isinstance(evidence_ids, list):
                    continue
                group = groups.setdefault(
                    group_id,
                    {"sampled_frame_ids": set(), "expected_frame_ids": set()},
                )
                if isinstance(frame_id, str):
                    group["sampled_frame_ids"].add(frame_id)
                group["expected_frame_ids"].update(
                    item for item in evidence_ids if isinstance(item, str)
                )
        return groups, used_frame_ids

    def _verified_action_frames(
        self,
        clip_id: str,
        clip_start_ms: int,
        clip_end_ms: int,
        annotation_created_at: str | None,
    ) -> list[dict[str, Any]]:
        created_at_clause = "AND fa.created_at >= ?" if annotation_created_at else ""
        parameters = (
            (
                clip_id,
                clip_start_ms,
                clip_end_ms,
                annotation_created_at,
                _MAX_CANDIDATE_FRAMES,
            )
            if annotation_created_at
            else (clip_id, clip_start_ms, clip_end_ms, _MAX_CANDIDATE_FRAMES)
        )
        rows = self.database.connection.execute(
            f"""
            SELECT fa.*
            FROM frame_annotations AS fa
            WHERE fa.clip_id = ?
              AND fa.timestamp_ms >= ?
              AND fa.timestamp_ms < ?
              AND fa.class_code = 'action_event'
              AND fa.review_status = 'verified'
              AND fa.frame_index IS NOT NULL
              AND fa.source_frame_sha256 IS NOT NULL
              AND fa.timestamp_method IS NOT NULL
              AND NOT EXISTS (
                  SELECT 1 FROM frame_annotations AS child
                  WHERE child.supersedes_id = fa.id
              )
              {created_at_clause}
            ORDER BY fa.timestamp_ms, fa.frame_index, fa.id
            LIMIT ?
            """,
            (*parameters[:-1], _MAX_CANDIDATE_FRAMES * 10),
        ).fetchall()
        rows_by_frame: dict[int, list[dict[str, Any]]] = {}
        identity_by_index: dict[int, tuple[Any, ...]] = {}
        for result in rows:
            row = dict(result)
            frame_index = int(row["frame_index"])
            identity = (
                row["source_frame_sha256"],
                row["timestamp_ms"],
                row["timestamp_method"],
            )
            previous = identity_by_index.setdefault(frame_index, identity)
            if previous != identity:
                raise ValueError(
                    f"Verified Action detections disagree about source frame {frame_index}."
                )
            rows_by_frame.setdefault(frame_index, []).append(row)

        unique_frames = []
        for frame_rows in rows_by_frame.values():
            crop_boxes = {
                (
                    row["bbox_json"],
                    row["frame_width"],
                    row["frame_height"],
                )
                for row in frame_rows
            }
            if len(crop_boxes) != 1:
                continue
            unique_frames.append(frame_rows[0])
        return unique_frames[:_MAX_CANDIDATE_FRAMES]

    def _decode_candidates(
        self,
        annotations: list[dict[str, Any]],
        source_path: str,
        source_metadata: dict[str, Any],
    ) -> list[dict[str, Any]]:
        import cv2

        decoded = []
        with tempfile.TemporaryDirectory(prefix="girlpacker-action-frames-") as directory:
            for index, annotation in enumerate(annotations):
                frame_path = Path(directory) / f"frame-{index:03d}.jpg"
                frame_info = self.media.extract_frame(
                    source_path,
                    int(annotation["timestamp_ms"]),
                    frame_path,
                    source_metadata=source_metadata,
                )
                if (
                    frame_info["frame_index"] != annotation["frame_index"]
                    or frame_info["timestamp_ms"] != annotation["timestamp_ms"]
                    or frame_info["frame_sha256"] != annotation["source_frame_sha256"]
                    or frame_info["timestamp_method"] != annotation["timestamp_method"]
                    or frame_info["width"] != annotation["frame_width"]
                    or frame_info["height"] != annotation["frame_height"]
                ):
                    raise ValueError(
                        f"Re-decoded frame identity differs from verified annotation "
                        f"{annotation['id']}."
                    )
                frame = cv2.imread(str(frame_path))
                if frame is None:
                    raise ValueError(f"OpenCV could not decode verified frame {annotation['id']}.")
                bbox = json.loads(annotation["bbox_json"])
                crop = extract_detection_crop(frame, {"bbox": bbox})
                if crop is None:
                    raise ValueError(f"Verified Action Event crop is empty: {annotation['id']}.")
                encoded, buffer = cv2.imencode(".jpg", crop)
                if not encoded:
                    raise ValueError(f"Could not encode Action crop {annotation['id']}.")
                crop_bytes = buffer.tobytes()
                decoded.append(
                    {
                        "annotation": annotation,
                        "frame_info": frame_info,
                        "crop_bytes": crop_bytes,
                        "perceptual_hash": self._average_hash(crop_bytes),
                    }
                )
        return decoded

    @staticmethod
    def _average_hash(image_bytes: bytes) -> int:
        from io import BytesIO

        with Image.open(BytesIO(image_bytes)) as image:
            pixels = list(image.convert("L").resize((8, 8)).getdata())
        mean = sum(pixels) / len(pixels)
        value = 0
        for pixel in pixels:
            value = (value << 1) | int(pixel > mean)
        return value

    @staticmethod
    def _select_frame_group(
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]] | None:
        if len(candidates) < _MIN_FRAME_COUNT:
            return None
        valid_groups = []
        for group in itertools.combinations(candidates, _MIN_FRAME_COUNT):
            timestamps = [item["frame_info"]["timestamp_ms"] for item in group]
            if max(timestamps) - min(timestamps) < _MIN_SPAN_MS:
                continue
            hashes = [item["perceptual_hash"] for item in group]
            distances = [
                (hashes[left] ^ hashes[right]).bit_count()
                for left, right in ((0, 1), (0, 2), (1, 2))
            ]
            if min(distances) <= _NEAR_DUPLICATE_BITS:
                continue
            valid_groups.append(
                (
                    max(timestamps) - min(timestamps),
                    sum(distances),
                    sorted(group, key=lambda item: item["frame_info"]["timestamp_ms"]),
                )
            )
        if not valid_groups:
            return None
        return max(valid_groups, key=lambda item: (item[0], item[1]))[2]

    @staticmethod
    def _split_for_source(source_sha256: str) -> str:
        value = int.from_bytes(
            hashlib.sha256(source_sha256.encode("utf-8")).digest()[:8],
            "big",
        ) / float(2**64)
        return "train" if value < 0.8 else "validation"
