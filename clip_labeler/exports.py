from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from PIL import Image

from .db import DatasetDatabase
from .media import MediaService, sha256_file
from .runtime_paths import (
    cleanup_temporary_directory,
    create_temporary_directory,
    publish_temporary_directory,
    publish_temporary_file,
    temporary_directory,
)
from .model_targets import (
    TargetUnavailableError,
    get_model_target,
    validate_training_target,
)
from .taxonomy import (
    FinalTagRecord,
    MainTagInstance,
    SubTagInstance,
    TaxonomyEngine,
)


_DEFAULT_ELIGIBILITY = {
    "origins": ["user_created", "user_corrected", "ai_accepted_by_user"],
    "review_statuses": ["verified"],
}
_MANAGED_YOLO_EXPORT_APPROVAL = object()
_EXPORT_NAME_RESERVATION_LOCK = threading.Lock()


class FrozenSnapshotDict(dict):
    def __setitem__(self, key, value):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def update(self, *args, **kwargs):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def pop(self, key, *args):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def popitem(self):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def clear(self):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def setdefault(self, key, default=None):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def __delitem__(self, key):
        raise TypeError("Clip export snapshot annotation data is immutable.")


class FrozenSnapshotList(list):
    def append(self, value):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def extend(self, values):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def insert(self, index, value):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def pop(self, index=-1):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def remove(self, value):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def clear(self):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def reverse(self):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def sort(self, *args, **kwargs):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def __setitem__(self, index, value):
        raise TypeError("Clip export snapshot annotation data is immutable.")

    def __delitem__(self, index):
        raise TypeError("Clip export snapshot annotation data is immutable.")


def _freeze_snapshot_value(value):
    if isinstance(value, dict):
        frozen = FrozenSnapshotDict()
        dict.update(
            frozen,
            {key: _freeze_snapshot_value(item) for key, item in value.items()},
        )
        return frozen
    if isinstance(value, list):
        frozen = FrozenSnapshotList()
        list.extend(frozen, [_freeze_snapshot_value(item) for item in value])
        return frozen
    return value


@dataclass(frozen=True)
class ClipExportSnapshot:
    clip_id: str
    clip_revision: int
    source_video_id: str
    source_path: str
    source_sha256: str
    start_ms: int
    end_ms: int
    annotation_revision_id: str | None
    annotation_revision: int | None
    final_tag: str
    annotation: dict[str, Any] | None
    annotation_dataset_id: str
    taxonomy_version_id: str
    review_state: str


def _digest_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class ClipWebMExportService:
    def __init__(
        self,
        database: DatasetDatabase,
        media: MediaService,
        *,
        action_collection_callback: Callable[[ClipExportSnapshot], dict[str, Any]] | None = None,
    ):
        self.database = database
        self.media = media
        self.action_collection_callback = action_collection_callback

    @staticmethod
    def _normalize_export_label(value: str) -> str:
        normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
        return normalized or "unannotated"

    @classmethod
    def _final_tag_from_annotation(cls, annotation: dict[str, Any] | None) -> str:
        if annotation is None:
            return "unannotated"
        main_tags = json.loads(annotation.get("main_tags_json") or "[]")
        sub_tags = json.loads(annotation.get("sub_tags_json") or "[]")
        if not isinstance(main_tags, list) or not main_tags:
            raise ValueError("Persisted annotation has no Main Tags.")
        if not isinstance(sub_tags, list):
            raise ValueError("Persisted annotation sub_tags_json is invalid.")

        engine = TaxonomyEngine()
        main_instances: list[MainTagInstance] = []
        sub_instances: list[SubTagInstance] = []
        for tag in main_tags:
            if not isinstance(tag, dict):
                raise ValueError("Persisted annotation contains an invalid Main Tag.")
            code = str(tag.get("code", "")).strip()
            if not code:
                raise ValueError("Persisted annotation contains an empty Main Tag code.")
            modifier = tag.get("modifier")
            if modifier not in (None, "not", "only", "ignore"):
                raise ValueError(
                    f"Persisted annotation has unsupported Main Tag modifier {modifier!r}."
                )
            main_instances.append(
                MainTagInstance(
                    code=code,
                    attributes=list(tag.get("attributes", [])),
                    modifier=modifier if modifier in (None, "not") else None,
                )
            )
        for tag in sub_tags:
            if not isinstance(tag, dict):
                raise ValueError("Persisted annotation contains an invalid General Sub Tag.")
            code = str(tag.get("code", "")).strip()
            if not code:
                raise ValueError("Persisted annotation contains an empty General Sub Tag code.")
            if bool(tag.get("only", False)):
                raise ValueError(
                    f"Invalid legacy persisted Sub Tag modifier: {code!r} uses only=True."
                )
            sub_instances.append(SubTagInstance(code=code, only=False))

        record = FinalTagRecord(
            main_tags=main_instances,
            sub_tags=sub_instances,
            provenance="human_annotation",
        )
        errors = engine.validate(record)
        if errors:
            raise ValueError("Invalid persisted annotation: " + "; ".join(errors))
        return engine.serialize_final_tag(record, allow_unresolved=False)

    def capture_export_snapshot(self, clip_id: str) -> ClipExportSnapshot:
        captured = self.database.capture_export_snapshot(clip_id)
        clip = captured["clip"]
        annotation = captured["annotation"]
        dataset = captured["dataset"]
        final_tag = self._final_tag_from_annotation(annotation)
        raw_annotation = None
        if annotation is not None:
            raw_annotation = _freeze_snapshot_value({
                "main_tags": json.loads(annotation["main_tags_json"]),
                "sub_tags": json.loads(annotation["sub_tags_json"]),
                "modifier_metadata": json.loads(
                    annotation.get("modifier_metadata_json") or "{}"
                ),
                "origin": annotation["origin"],
                "review_status": annotation["review_status"],
                "created_at": annotation.get("created_at"),
                "final_tag": final_tag,
            })
        return ClipExportSnapshot(
            clip_id=str(clip["id"]),
            clip_revision=int(clip["clip_revision"]),
            source_video_id=str(clip["source_video_id"]),
            source_path=str(clip["source_path"]),
            source_sha256=str(captured["source_sha256"]),
            start_ms=int(clip["start_ms"]),
            end_ms=int(clip["end_ms"]),
            annotation_revision_id=annotation["id"] if annotation else None,
            annotation_revision=annotation["revision"] if annotation else None,
            final_tag=final_tag,
            annotation=raw_annotation,
            annotation_dataset_id=str(clip["annotation_dataset_id"]),
            taxonomy_version_id=str(dataset["taxonomy_version_id"]),
            review_state=str(annotation["review_state"]) if annotation else "draft",
        )

    def export(self, clip_id: str, destination: str | Path) -> dict[str, Any]:
        snapshot = self.capture_export_snapshot(clip_id)
        return self._export_snapshot(snapshot, destination)

    def _export_snapshot(
        self,
        snapshot: ClipExportSnapshot,
        destination: str | Path,
    ) -> dict[str, Any]:
        target = Path(destination).resolve()
        if target.suffix.lower() != ".webm":
            raise ValueError("Normal Clip Export must use a .webm destination.")
        sidecar = target.with_suffix(target.suffix + ".json")
        if target.exists() or sidecar.exists():
            raise FileExistsError("Refusing to overwrite an existing clip export or its manifest.")
        target.parent.mkdir(parents=True, exist_ok=True)
        with temporary_directory("clip-export") as stage:
            staged_video = stage / target.name
            staged_manifest = stage / sidecar.name
            source_info = self.media.probe_video(snapshot.source_path)
            if source_info["sha256"] != snapshot.source_sha256:
                raise ValueError(
                    "Source video changed after the export snapshot was captured."
                )
            video_info = self.media.export_webm_clip(
                snapshot.source_path,
                snapshot.start_ms,
                snapshot.end_ms,
                staged_video,
            )
            live_source_sha256 = sha256_file(snapshot.source_path)
            if live_source_sha256 != snapshot.source_sha256:
                raise ValueError(
                    "Source video changed during export; refusing to publish the clip."
                )
            final_tag = snapshot.final_tag
            manifest = {
                "schema_version": 1,
                "export_type": "normal_clip_webm",
                "exported_at": datetime.now(timezone.utc).isoformat(),
                "clip_id": snapshot.clip_id,
                "clip_revision": snapshot.clip_revision,
                "annotation_dataset_id": snapshot.annotation_dataset_id,
                "source_video_id": snapshot.source_video_id,
                "source_path": snapshot.source_path,
                "source_sha256": snapshot.source_sha256,
                "start_ms": snapshot.start_ms,
                "end_ms": snapshot.end_ms,
                "annotation_revision_id": snapshot.annotation_revision_id,
                "annotation_revision": snapshot.annotation_revision,
                "export_name": target.stem,
                "taxonomy_version_id": snapshot.taxonomy_version_id,
                "final_tag": final_tag,
                "annotation": snapshot.annotation,
                "media": video_info,
            }
            staged_manifest.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            output_hash = sha256_file(staged_video)
            try:
                publish_temporary_file(staged_video, target)
                publish_temporary_file(staged_manifest, sidecar)
                with self.database.transaction() as connection:
                    connection.execute(
                        """
                        INSERT INTO video_exports(
                            id, clip_id, clip_revision, annotation_revision_id,
                            source_sha256, output_path, output_sha256, metadata_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            uuid.uuid4().hex,
                            snapshot.clip_id,
                            snapshot.clip_revision,
                            snapshot.annotation_revision_id,
                            snapshot.source_sha256,
                            str(target),
                            output_hash,
                            json.dumps(manifest, sort_keys=True),
                        ),
                    )
            except Exception:
                target.unlink(missing_ok=True)
                sidecar.unlink(missing_ok=True)
                raise
            collection_status = {"status": "not_attempted", "reason": "no_collection_callback"}
            if self.action_collection_callback is not None:
                try:
                    collection_status = self.action_collection_callback(snapshot)
                    if not isinstance(collection_status, dict):
                        collection_status = {
                            "status": "failed",
                            "reason": "Action collection returned an invalid result.",
                        }
                    elif "status" not in collection_status:
                        collection_status = {
                            "status": "failed",
                            "reason": "Action collection did not return a status.",
                        }
                    elif collection_status["status"] not in {
                        "collected",
                        "already_collected",
                        "waiting",
                        "ineligible",
                        "failed",
                        "quota_limited",
                        "not_attempted",
                    }:
                        collection_status = {
                            "status": "failed",
                            "reason": "Action collection returned an unknown status.",
                        }
                    elif (
                        collection_status["status"]
                        in {"collected", "already_collected"}
                        and collection_status.get("persistence_verified") is not True
                    ):
                        collection_status = {
                            "status": "failed",
                            "reason": (
                                "Action collection did not verify its database record "
                                "and sample files."
                            ),
                        }
                    elif collection_status["status"] in {
                        "collected",
                        "already_collected",
                    } and any(
                        isinstance(collection_status.get(key), bool)
                        or not isinstance(collection_status.get(key), int)
                        or collection_status[key] < 0
                        for key in ("sample_count", "already_present_count")
                    ):
                        collection_status = {
                            "status": "failed",
                            "reason": (
                                "Action collection returned invalid persisted sample counts."
                            ),
                        }
                    elif (
                        collection_status["status"] == "collected"
                        and collection_status.get("sample_count", 0) < 1
                    ) or (
                        collection_status["status"] == "already_collected"
                        and collection_status.get("already_present_count", 0) < 1
                    ):
                        collection_status = {
                            "status": "failed",
                            "reason": (
                                "Action collection returned success without a persisted sample."
                            ),
                        }
                except Exception as exc:
                    quota_limited = (
                        type(exc).__name__ in {
                            "DatasetQuotaExceeded",
                            "DatasetRotationQuotaExceeded",
                            "InsufficientDatasetSpace",
                        }
                        or "quota" in str(exc).lower()
                    )
                    collection_status = {
                        "status": "quota_limited" if quota_limited else "failed",
                        "reason": str(exc),
                        "exception_type": type(exc).__name__,
                    }
            return {
            "path": str(target),
            "manifest_path": str(sidecar),
            "sha256": output_hash,
            "media": video_info,
            "annotation_revision_id": snapshot.annotation_revision_id,
            "annotation_revision": snapshot.annotation_revision,
            "clip_revision": snapshot.clip_revision,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "final_tag": final_tag,
                "collection": collection_status,
        }

    def export_many(
        self,
        clip_ids: list[str] | tuple[str, ...],
        destination: str | Path,
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        selected = list(dict.fromkeys(str(clip_id) for clip_id in (clip_ids or [])))
        if not selected:
            raise ValueError("No Clips selected for export.")
        target_dir = Path(destination).expanduser().resolve()
        feeds_dir = target_dir / "feeds"
        feeds_dir.mkdir(parents=True, exist_ok=True)
        results: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        for index, clip_id in enumerate(selected, start=1):
            try:
                snapshot = self.capture_export_snapshot(clip_id)
            except Exception as exc:
                failures.append({"clip_id": clip_id, "reason": str(exc)})
                self._report_batch_progress(
                    progress_callback,
                    index,
                    len(selected),
                    clip_id,
                    results,
                    failures,
                )
                continue
            reservation = None
            try:
                candidate, reservation = self._reserve_sequential_export_name(
                    feeds_dir, snapshot.final_tag
                )
                result = self._export_snapshot(snapshot, candidate)
                results.append({
                    "clip_id": clip_id,
                    "path": result["path"],
                    "manifest_path": result["manifest_path"],
                    "sha256": result.get("sha256"),
                    "final_tag": result.get("final_tag"),
                    "clip_revision": snapshot.clip_revision,
                    "annotation_revision": snapshot.annotation_revision,
                    "annotation_revision_id": snapshot.annotation_revision_id,
                    "collection": result.get("collection"),
                })
            except Exception as exc:  # pragma: no cover - surfaced to caller
                failures.append({"clip_id": clip_id, "reason": str(exc)})
            finally:
                if reservation is not None:
                    reservation.unlink(missing_ok=True)
            self._report_batch_progress(
                progress_callback,
                index,
                len(selected),
                clip_id,
                results,
                failures,
            )
        manifest = {
            "schema_version": 1,
            "export_type": "multi_clip_webm_batch",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "request_count": len(selected),
            "success_count": len(results),
            "failure_count": len(failures),
            "results": results,
            "failures": failures,
        }
        manifest_name = "manifest.json"
        manifest_path = feeds_dir / manifest_name
        if manifest_path.exists():
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            manifest_name = f"manifest_{timestamp}.json"
            manifest_path = feeds_dir / manifest_name
            counter = 1
            while manifest_path.exists():
                manifest_path = feeds_dir / f"manifest_{timestamp}_{counter}.json"
                counter += 1
        with temporary_directory("batch-export-manifest") as stage:
            staged_manifest = stage / "manifest.json"
            staged_manifest.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            try:
                publish_temporary_file(staged_manifest, manifest_path)
            except FileExistsError:
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                counter = 0
                while True:
                    suffix = f"_{counter}" if counter else ""
                    manifest_path = feeds_dir / f"manifest_{timestamp}{suffix}.json"
                    try:
                        publish_temporary_file(staged_manifest, manifest_path)
                        break
                    except FileExistsError:
                        counter += 1
        return {
            "directory": str(feeds_dir),
            "manifest_path": str(manifest_path),
            "results": results,
            "failures": failures,
            "success_count": len(results),
            "failure_count": len(failures),
        }

    @classmethod
    def _reserve_sequential_export_name(
        cls, feeds_dir: Path, final_tag: str
    ) -> tuple[Path, Path]:
        stem = cls._normalize_export_label(final_tag)
        with _EXPORT_NAME_RESERVATION_LOCK:
            sequence = 1
            while True:
                candidate = feeds_dir / f"{stem}_{sequence}.webm"
                sidecar = candidate.with_suffix(candidate.suffix + ".json")
                reservation = candidate.with_name(candidate.name + ".reserve")
                if (
                    candidate.exists()
                    or sidecar.exists()
                    or reservation.exists()
                ):
                    sequence += 1
                    continue
                try:
                    descriptor = os.open(
                        reservation,
                        os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    )
                except FileExistsError:
                    sequence += 1
                    continue
                os.close(descriptor)
                if candidate.exists() or sidecar.exists():
                    reservation.unlink(missing_ok=True)
                    sequence += 1
                    continue
                return candidate, reservation

    @staticmethod
    def _report_batch_progress(
        callback: Callable[[dict[str, Any]], None] | None,
        completed: int,
        total: int,
        clip_id: str,
        results: list[dict[str, Any]],
        failures: list[dict[str, Any]],
    ) -> None:
        if callback is not None:
            callback(
                {
                    "completed": completed,
                    "total": total,
                    "clip_id": clip_id,
                    "success_count": len(results),
                    "failure_count": len(failures),
                }
            )


class TrainingDatasetService:
    def __init__(self, database: DatasetDatabase, taxonomy: TaxonomyEngine,
                 media: MediaService):
        self.database = database
        self.taxonomy = taxonomy
        self.media = media
        self._managed_export_depth = threading.local()

    @contextmanager
    def _managed_yolo_export_lock(self, task_root: Path):
        from .dataset_builder import _cross_process_file_lock

        key = os.path.normcase(str(task_root.resolve()))
        depths = getattr(self._managed_export_depth, "depths", {})
        if depths.get(key, 0):
            depths[key] += 1
            try:
                yield
            finally:
                depths[key] -= 1
            return
        task_root.mkdir(parents=True, exist_ok=True)
        if task_root.is_symlink():
            raise ValueError(f"Dataset task directory must not be a symbolic link: {task_root}")
        lock_root = task_root / ".locks"
        lock_root.mkdir(parents=True, exist_ok=True)
        if lock_root.is_symlink():
            raise ValueError(f"Dataset lock directory must not be a symbolic link: {lock_root}")
        lock_path = lock_root / "yolo-export.lock"
        if lock_path.is_symlink():
            raise ValueError(f"Dataset export lock must not be a symbolic link: {lock_path}")
        with _cross_process_file_lock(lock_path):
            depths[key] = 1
            self._managed_export_depth.depths = depths
            try:
                yield
            finally:
                depths.pop(key, None)

    def create_dataset(self, dataset_id: str, name: str, target_id: str,
                       annotation_dataset_id: str, *,
                       training_config: dict[str, Any] | None = None) -> dict[str, Any]:
        target = get_model_target(target_id)
        annotation_dataset = self.database.get_annotation_dataset(annotation_dataset_id)
        if annotation_dataset is None:
            raise ValueError(f"Unknown Annotation Dataset: {annotation_dataset_id}")
        contract = target.contract()
        target_contract = json.dumps(contract, ensure_ascii=False, sort_keys=True)
        with self.database.transaction() as connection:
            existing = connection.execute(
                """
                SELECT contract_json FROM model_target_versions
                WHERE target_id = ? AND version = ?
                """,
                (target.target_id, target.version),
            ).fetchone()
            if existing and existing["contract_json"] != target_contract:
                raise ValueError("Stored Model Target version conflicts with the current contract.")
            if not existing:
                connection.execute(
                    """
                    INSERT INTO model_target_versions(target_id, version, contract_json)
                    VALUES (?, ?, ?)
                    """,
                    (target.target_id, target.version, target_contract),
                )
        definition = {
            "target_id": target.target_id,
            "target_version": target.version,
            "labels": list(target.labels),
            "kind": "object_detection" if target.model_id == "yolo" else "single_label",
            "input_contract": target.input_contract,
            "output_contract": target.output_contract,
        }
        config = dict(training_config or {})
        config.setdefault("epochs", 25)
        config.setdefault("split_ratio", 0.8)
        return self.database.create_training_dataset(
            dataset_id,
            name,
            target.model_id,
            annotation_dataset_id,
            annotation_dataset["taxonomy_version_id"],
            definition,
            metadata={"target_id": target.target_id, "target_version": target.version},
            training_config=config,
        )

    def export(self, training_dataset_id: str, destination: str | Path, *,
               eligibility: dict[str, Any] | None = None,
               split_ratio: float | None = None,
               quota: Any | None = None,
               task_version: str | None = None) -> dict[str, Any]:
        if task_version is not None:
            from .dataset_builder import DatasetVersionApprovalRequired

            raise DatasetVersionApprovalRequired(
                "Managed YOLO versions must be published through export_managed."
            )
        return self._export_request(
            training_dataset_id,
            destination,
            eligibility=eligibility,
            split_ratio=split_ratio,
            quota=quota,
        )

    def _export_request(
        self,
        training_dataset_id: str,
        destination: str | Path,
        *,
        eligibility: dict[str, Any] | None = None,
        split_ratio: float | None = None,
        quota: Any | None = None,
        task_version: str | None = None,
        approval_token: object | None = None,
    ) -> dict[str, Any]:
        if task_version is not None and approval_token is not _MANAGED_YOLO_EXPORT_APPROVAL:
            from .dataset_builder import DatasetVersionApprovalRequired

            raise DatasetVersionApprovalRequired(
                "Managed YOLO publication requires an approved export plan."
            )
        dataset = self.database.get_training_dataset(training_dataset_id)
        if dataset is None:
            raise ValueError(f"Unknown Training Dataset: {training_dataset_id}")
        target_definition = json.loads(dataset["target_definition_json"])
        target_id = target_definition.get("target_id")
        target = validate_training_target(target_id, target_definition)
        if target.model_id != dataset["model_type"]:
            raise ValueError("Training Dataset model_type does not match its Model Target.")
        policy = dict(_DEFAULT_ELIGIBILITY)
        if eligibility is not None:
            policy.update(eligibility)
        valid_origins = {"user_created", "user_corrected", "ai_accepted_by_user"}
        valid_reviews = {"unverified", "reviewed", "verified"}
        if (
            not isinstance(policy.get("origins"), list)
            or not policy["origins"]
            or set(policy["origins"]) - valid_origins
        ):
            raise ValueError("Eligibility origins must select valid annotation provenance values.")
        if (
            not isinstance(policy.get("review_statuses"), list)
            or not policy["review_statuses"]
            or set(policy["review_statuses"]) - valid_reviews
        ):
            raise ValueError("Eligibility review_statuses must select valid review states.")
        config = json.loads(dataset["training_config_json"])
        ratio = split_ratio if split_ratio is not None else config.get("split_ratio", 0.8)
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 < ratio < 1:
            raise ValueError("Source-group split_ratio must be strictly between 0 and 1.")
        if target.target_id != "yolo_detection_v1":
            raise TargetUnavailableError(f"No exporter is implemented for {target.target_id}.")
        return self._export_yolo(
            dataset, target, Path(destination).resolve(), policy, float(ratio),
            quota=quota, task_version=task_version,
            approval_token=approval_token,
        )

    def managed_export_plan(
        self, training_dataset_id: str, dataset_root: str | Path
    ) -> dict[str, Any]:
        from .runtime_paths import resolve_dataset_storage_root

        dataset = self.database.get_training_dataset(training_dataset_id)
        if dataset is None:
            raise ValueError(f"Unknown Training Dataset: {training_dataset_id}")
        definition = json.loads(dataset["target_definition_json"])
        target = validate_training_target(definition.get("target_id"), definition)
        if target.model_id != dataset["model_type"]:
            raise ValueError("Training Dataset model_type does not match its Model Target.")
        if target.target_id != "yolo_detection_v1":
            raise TargetUnavailableError(f"No exporter is implemented for {target.target_id}.")
        task_name = "yolo_action_event"
        configured_root = resolve_dataset_storage_root(dataset_root)
        task_root = configured_root / task_name
        if task_root.is_symlink():
            raise ValueError(f"Dataset task directory must not be a symbolic link: {task_root}")
        existing = []
        if task_root.exists():
            for path in task_root.iterdir():
                if not re.fullmatch(r"v[1-9][0-9]*", path.name):
                    continue
                if path.is_symlink():
                    raise ValueError(
                        f"Dataset version directory must not be a symbolic link: {path}"
                    )
                if not path.is_dir():
                    raise ValueError(
                        f"Dataset version path is not a directory: {path}"
                    )
                existing.append(int(path.name[1:]))
            existing.sort()
        version = f"v{max(existing) + 1}" if existing else "v1"
        return {
            "task": task_name,
            "version": version,
            "destination": task_root / version,
            "approval_required": bool(existing),
        }

    def export_managed(
        self,
        training_dataset_id: str,
        dataset_root: str | Path,
        *,
        quota: Any,
        version_approved: bool = False,
        eligibility: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from .dataset_builder import DatasetVersionApprovalRequired
        from .runtime_paths import validate_dataset_storage_root

        task_root = Path(dataset_root).expanduser().resolve() / "yolo_action_event"
        with self._managed_yolo_export_lock(task_root):
            plan = self.managed_export_plan(training_dataset_id, dataset_root)
            if plan["approval_required"] and not version_approved:
                raise DatasetVersionApprovalRequired(
                    f"Explicit approval is required to create "
                    f"{plan['task']}/{plan['version']}."
                )
            validate_dataset_storage_root(dataset_root, create_if_missing=True)
            return self._export_request(
                training_dataset_id,
                plan["destination"],
                eligibility=eligibility,
                quota=quota,
                task_version=plan["version"],
                approval_token=_MANAGED_YOLO_EXPORT_APPROVAL,
            )

    def _export_yolo(self, dataset: dict[str, Any], target: Any,
                     destination: Path, eligibility: dict[str, Any],
                     split_ratio: float, *, quota: Any | None = None,
                     task_version: str | None = None,
                     approval_token: object | None = None) -> dict[str, Any]:
        self._require_managed_export_approval(task_version, approval_token)
        if task_version is not None:
            with self._managed_yolo_export_lock(destination.parent):
                return self._export_yolo_locked(
                    dataset, target, destination, eligibility, split_ratio,
                    quota=quota, task_version=task_version,
                    approval_token=approval_token,
                )
        return self._export_yolo_locked(
            dataset, target, destination, eligibility, split_ratio,
            quota=quota, task_version=task_version,
            approval_token=approval_token,
        )

    def _export_yolo_locked(self, dataset: dict[str, Any], target: Any,
                            destination: Path, eligibility: dict[str, Any],
                            split_ratio: float, *, quota: Any | None = None,
                            task_version: str | None = None,
                            approval_token: object | None = None) -> dict[str, Any]:
        self._require_managed_export_approval(task_version, approval_token)
        if destination.exists():
            raise FileExistsError(f"Refusing to replace an existing Dataset Export: {destination}")
        origins = eligibility["origins"]
        reviews = eligibility["review_statuses"]
        origin_marks = ",".join("?" for _ in origins)
        review_marks = ",".join("?" for _ in reviews)
        rows = self.database.connection.execute(
            f"""
            SELECT fa.*, sv.source_path, sv.metadata_json AS source_metadata_json
            FROM frame_annotations AS fa
            JOIN source_videos AS sv
              ON sv.id = fa.source_video_id
             AND sv.annotation_dataset_id = fa.annotation_dataset_id
            WHERE fa.annotation_dataset_id = ?
              AND fa.origin IN ({origin_marks})
              AND fa.review_status IN ({review_marks})
              AND (
                  fa.source_suggestion_id IS NULL
                  OR EXISTS (
                      SELECT 1 FROM model_suggestions AS suggestion
                      WHERE suggestion.id = fa.source_suggestion_id
                        AND suggestion.current_status IN ('accepted', 'corrected')
                  )
              )
              AND NOT EXISTS (
                  SELECT 1 FROM frame_annotations AS child
                  WHERE child.supersedes_id = fa.id
              )
            ORDER BY fa.source_video_id, fa.timestamp_ms, fa.id
            """,
            (dataset["annotation_dataset_id"], *origins, *reviews),
        ).fetchall()
        annotations = [dict(row) for row in rows]
        if not annotations:
            raise ValueError(
                "No frame annotations satisfy this Model Target's explicit eligibility policy."
            )
        current_clips: dict[str, dict[str, Any]] = {}
        for annotation in annotations:
            clip_id = annotation["clip_id"]
            if not clip_id:
                continue
            clip = current_clips.get(clip_id)
            if clip is None:
                clip = self.database.get_clip(clip_id) or {}
                current_clips[clip_id] = clip
            if (
                not clip
                or clip["source_video_id"] != annotation["source_video_id"]
                or not clip["start_ms"] <= annotation["timestamp_ms"] < clip["end_ms"]
            ):
                raise ValueError(
                    f"Frame annotation {annotation['id']} no longer falls within the "
                    "latest Clip revision; review or recreate its source relationship."
                )
        classes = {index: label for index, label in enumerate(target.labels)}
        grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
        source_metadata: dict[str, dict[str, Any]] = {}
        for annotation in annotations:
            if classes.get(annotation["class_id"]) != annotation["class_code"]:
                raise ValueError("Frame annotation class id/code differs from the YOLO Model Target.")
            source_meta = json.loads(annotation["source_metadata_json"])
            source_sha = sha256_file(annotation["source_path"])
            if source_meta.get("sha256") and source_meta["sha256"] != source_sha:
                raise ValueError(
                    f"Source video changed after annotation: {annotation['source_path']}"
                )
            annotation["source_sha256"] = source_sha
            source_metadata[source_sha] = {
                "source_video_id": annotation["source_video_id"],
                "source_path": annotation["source_path"],
                "sha256": source_sha,
                "duration_ms": source_meta.get("duration_ms"),
            }
            grouped.setdefault((source_sha, annotation["timestamp_ms"]), []).append(annotation)
        source_groups = sorted(source_metadata)
        if len(source_groups) < 2:
            raise ValueError(
                "YOLO source-group splitting needs at least two distinct source videos; "
                "duplicate files count as one source."
            )
        split_by_source = {
            source: self._split_for_group(source, split_ratio)
            for source in source_groups
        }
        if set(split_by_source.values()) != {"train", "validation"}:
            raise ValueError(
                "The stable source-group split did not produce both train and validation sets. "
                "Add source videos whose stable groups land in both sets or change the split ratio."
            )
        parent = destination.parent
        parent.mkdir(parents=True, exist_ok=True)
        if quota is not None:
            free_bytes = shutil.disk_usage(parent).free
            if free_bytes < quota.minimum_free_bytes:
                raise ValueError(
                    f"Dataset storage has {free_bytes} free bytes; "
                    f"{quota.minimum_free_bytes} bytes must remain available."
                )
        stage = create_temporary_directory("training-export")
        examples: list[dict[str, Any]] = []
        source_group_map: dict[str, str] = {}
        try:
            for (source_sha, timestamp_ms), frame_annotations in grouped.items():
                source_path = frame_annotations[0]["source_path"]
                split = split_by_source[source_sha]
                frame_token = _digest_text(f"{source_sha}:{timestamp_ms}")[:12]
                stem = f"{source_sha[:12]}_{timestamp_ms:09d}_{frame_token}"
                image_relative = Path("images") / ("val" if split == "validation" else "train") / f"{stem}.jpg"
                label_relative = Path("labels") / ("val" if split == "validation" else "train") / f"{stem}.txt"
                image_path = stage / image_relative
                image_path.parent.mkdir(parents=True, exist_ok=True)
                frame_info = self.media.extract_frame(source_path, timestamp_ms, image_path)
                if frame_info["width"] <= 0 or frame_info["height"] <= 0:
                    raise ValueError("Extracted YOLO frame has invalid dimensions.")
                frame_tolerance_ms = max(
                    1,
                    round(500 / frame_info["frame_rate"])
                    if frame_info["frame_rate"] > 0 else 1,
                )
                if abs(frame_info["timestamp_ms"] - timestamp_ms) > frame_tolerance_ms:
                    raise ValueError(
                        "Re-decoded frame timestamp differs from the annotated source timestamp."
                    )
                label_lines = []
                labels = []
                for annotation in frame_annotations:
                    if (
                        annotation["frame_width"] != frame_info["width"]
                        or annotation["frame_height"] != frame_info["height"]
                    ):
                        raise ValueError(
                            "Stored detection dimensions differ from the decoded source frame."
                        )
                    x1, y1, x2, y2 = json.loads(annotation["bbox_json"])
                    if not (0 <= x1 < x2 <= frame_info["width"] and 0 <= y1 < y2 <= frame_info["height"]):
                        raise ValueError("Stored YOLO bounding box is outside the decoded frame.")
                    x_center = (x1 + x2) / (2 * frame_info["width"])
                    y_center = (y1 + y2) / (2 * frame_info["height"])
                    box_width = (x2 - x1) / frame_info["width"]
                    box_height = (y2 - y1) / frame_info["height"]
                    values = (x_center, y_center, box_width, box_height)
                    if not all(math.isfinite(value) and 0 < value <= 1 for value in values):
                        raise ValueError("YOLO normalized box values must be finite and in (0, 1].")
                    label_lines.append(
                        f"{annotation['class_id']} "
                        + " ".join(f"{value:.6f}" for value in values)
                    )
                    labels.append(
                        {
                            "class_id": annotation["class_id"],
                            "class_code": annotation["class_code"],
                            "bbox_xyxy": [x1, y1, x2, y2],
                            "frame_annotation_id": annotation["id"],
                            "origin": annotation["origin"],
                            "review_status": annotation["review_status"],
                            "source_suggestion_id": annotation["source_suggestion_id"],
                        }
                    )
                label_path = stage / label_relative
                label_path.parent.mkdir(parents=True, exist_ok=True)
                label_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
                with Image.open(image_path) as image:
                    image.load()
                    if image.size != (frame_info["width"], frame_info["height"]):
                        raise ValueError("Staged YOLO frame dimensions changed during encoding.")
                source_group_map[stem] = source_sha
                examples.append(
                    {
                        "source_video_id": frame_annotations[0]["source_video_id"],
                        "source_sha256": source_sha,
                        "timestamp_ms": timestamp_ms,
                        "split": split,
                        "image_path": image_relative.as_posix(),
                        "label_path": label_relative.as_posix(),
                        "image_sha256": sha256_file(image_path),
                        "labels": labels,
                        "frame_index": frame_info["frame_index"],
                        "decoded_timestamp_ms": frame_info["timestamp_ms"],
                        "timestamp_method": frame_info["timestamp_method"],
                    }
                )
            (stage / "source_groups.json").write_text(
                json.dumps(source_group_map, indent=2, sort_keys=True), encoding="utf-8"
            )
            (stage / "source_splits.json").write_text(
                json.dumps(split_by_source, indent=2, sort_keys=True), encoding="utf-8"
            )
            data_lines = [
                "path: .",
                "train: images/train",
                "val: images/val",
                f"nc: {len(target.labels)}",
                "names:",
            ]
            data_lines.extend(
                f"  {index}: {json.dumps(name)}"
                for index, name in enumerate(target.labels)
            )
            (stage / "data.yaml").write_text("\n".join(data_lines) + "\n", encoding="utf-8")
            manifest = {
                "schema_version": 1,
                "dataset_id": dataset["id"],
                "annotation_dataset_id": dataset["annotation_dataset_id"],
                "target": target.contract(),
                "taxonomy_version_id": dataset["taxonomy_version_id"],
                "eligibility": eligibility,
                "split_ratio": split_ratio,
                "split_policy": "sha256(source-file-sha256) stable source-group split",
                "sources": list(source_metadata.values()),
                "examples": examples,
                "training_config": json.loads(dataset["training_config_json"]),
                "training_performed": False,
            }
            if task_version is not None:
                manifest.update(
                    {
                        "task": "yolo_action_event",
                        "version": task_version,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "dataset_schema_version": 1,
                        "sample_count": len(examples),
                        "state": "validated",
                        "validation_status": "valid",
                        "manifest_location": "manifest.json",
                        "training_ready": False,
                    }
                )
            (stage / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            if task_version is not None:
                for _ in range(3):
                    manifest["storage_size_bytes"] = self._directory_size(stage)
                    (stage / "manifest.json").write_text(
                        json.dumps(
                            manifest, ensure_ascii=False, indent=2, sort_keys=True
                        ),
                        encoding="utf-8",
                    )
            self._validate_staged_export(stage, target.labels, len(examples))
            if quota is not None:
                staged_size = self._directory_size(stage)
                limits = []
                if len(examples) > quota.max_samples:
                    limits.append(f"maximum sample count {quota.max_samples}")
                if staged_size > quota.max_storage_bytes:
                    limits.append(
                        f"maximum storage size {quota.max_storage_bytes} bytes"
                    )
                if limits:
                    from .dataset_builder import DatasetQuotaExceeded

                    raise DatasetQuotaExceeded(
                        "yolo_action_event",
                        task_version or "v1",
                        limits,
                        f"v{int((task_version or 'v1')[1:]) + 1}",
                    )
                free_bytes = shutil.disk_usage(parent).free
                if free_bytes - staged_size < quota.minimum_free_bytes:
                    raise ValueError(
                        f"Publishing this dataset would leave less than "
                        f"{quota.minimum_free_bytes} free bytes at {parent}."
                    )
            version_row = self.database.connection.execute(
                """
                SELECT COALESCE(MAX(version_number), 0) + 1 AS next_version
                FROM training_dataset_versions WHERE training_dataset_id = ?
                """,
                (dataset["id"],),
            ).fetchone()
            version_number = int(version_row["next_version"])
            version_id = uuid.uuid4().hex
            manifest_hash = sha256_file(stage / "manifest.json")
            publish_temporary_directory(stage, destination)
            try:
                with self.database.transaction() as connection:
                    connection.execute(
                        """
                        INSERT INTO training_dataset_versions(
                            id, training_dataset_id, version_number, target_id,
                            eligibility_json, manifest_json
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            version_id, dataset["id"], version_number, target.target_id,
                            json.dumps(eligibility, sort_keys=True),
                            (destination / "manifest.json").read_text(encoding="utf-8"),
                        ),
                    )
                    for example in examples:
                        for label in example["labels"]:
                            connection.execute(
                                """
                                INSERT INTO training_examples(
                                    id, version_id, source_video_id, frame_annotation_id,
                                    split, label_json, input_path, source_sha256, provenance_json
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    uuid.uuid4().hex,
                                    version_id,
                                    example["source_video_id"],
                                    label["frame_annotation_id"],
                                    example["split"],
                                    json.dumps(label, sort_keys=True),
                                    example["image_path"],
                                    example["source_sha256"],
                                    json.dumps(
                                        {
                                            "origin": label["origin"],
                                            "review_status": label["review_status"],
                                            "source_suggestion_id": label["source_suggestion_id"],
                                        },
                                        sort_keys=True,
                                    ),
                                ),
                            )
                    connection.execute(
                        """
                        INSERT INTO dataset_exports(id, version_id, output_path, manifest_sha256)
                        VALUES (?, ?, ?, ?)
                        """,
                        (uuid.uuid4().hex, version_id, str(destination), manifest_hash),
                    )
                    connection.execute(
                        """
                        UPDATE training_datasets
                        SET status = 'ready', updated_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                        """,
                        (dataset["id"],),
                    )
            except Exception:
                shutil.rmtree(destination)
                raise
            return {
                "path": str(destination),
                "version_id": version_id,
                "version_number": version_number,
                "task": "yolo_action_event" if task_version else None,
                "version": task_version,
                "target_id": target.target_id,
                "manifest_sha256": manifest_hash,
                "example_count": len(examples),
                "source_count": len(source_metadata),
                "split_counts": {
                    split: sum(example["split"] == split for example in examples)
                    for split in ("train", "validation")
                },
                "training_performed": False,
                "warning": (
                    quota is not None
                    and (
                        self._directory_size(destination) / quota.max_storage_bytes
                        >= quota.warning_threshold
                        or len(examples) / quota.max_samples
                        >= quota.warning_threshold
                    )
                ),
            }
        except Exception:
            if stage.exists():
                cleanup_temporary_directory(stage)
            raise

    @staticmethod
    def _require_managed_export_approval(
        task_version: str | None, approval_token: object | None
    ) -> None:
        if task_version is not None and approval_token is not _MANAGED_YOLO_EXPORT_APPROVAL:
            from .dataset_builder import DatasetVersionApprovalRequired

            raise DatasetVersionApprovalRequired(
                "Managed YOLO publication requires an approved export plan."
            )

    @staticmethod
    def _split_for_group(group: str, split_ratio: float) -> str:
        digest = hashlib.sha256(group.encode("utf-8")).digest()
        value = int.from_bytes(digest[:8], "big") / float(2**64)
        return "train" if value < split_ratio else "validation"

    @staticmethod
    def _validate_staged_export(root: Path, labels: tuple[str, ...],
                                expected_examples: int) -> None:
        manifest_path = root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        images = list((root / "images").rglob("*.jpg"))
        label_files = list((root / "labels").rglob("*.txt"))
        if len(images) != expected_examples or len(label_files) != expected_examples:
            raise ValueError("Staged YOLO image/label pair count does not match its manifest.")
        if set(json.loads((root / "source_groups.json").read_text(encoding="utf-8"))) != {
            image.stem for image in images
        }:
            raise ValueError("Staged YOLO source-group map does not match its images.")
        for image in images:
            with Image.open(image) as decoded:
                decoded.verify()
        for label_file in label_files:
            lines = label_file.read_text(encoding="utf-8").splitlines()
            if not lines:
                raise ValueError(f"Empty YOLO label file: {label_file}")
            for line in lines:
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(f"Malformed YOLO label row: {label_file}")
                class_id = int(fields[0])
                values = [float(value) for value in fields[1:]]
                if not 0 <= class_id < len(labels) or not all(
                    math.isfinite(value) and 0 < value <= 1 for value in values
                ):
                    raise ValueError(f"Invalid YOLO target label: {label_file}")
        if manifest.get("training_performed") is not False:
            raise ValueError("Dataset export must not trigger training.")

    @staticmethod
    def _directory_size(root: Path) -> int:
        return sum(
            path.stat().st_size
            for path in root.rglob("*")
            if path.is_file() and path.name != ".clip-labeler-temp-owner.json"
        )
