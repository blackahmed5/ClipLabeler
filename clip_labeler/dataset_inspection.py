from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping

from PIL import Image, UnidentifiedImageError

from .support.model_registry import ACTION_CLASSES, YOLO_CLASSES

from .action_eligibility import ActionSampleRecord, assess_current_action_samples
from .model_targets import ACTION_TARGET, YOLO_TARGET
from .runtime_paths import resolve_dataset_storage_root


GIB = 1024**3
YOLO_POOL_CAP_BYTES = 5 * GIB
ACTION_POOL_CAP_BYTES = 5 * GIB
MAX_IMAGE_CHECKS = 20_000
MAX_HASHES = 20_000
MAX_IMAGE_PIXELS = 100_000_000
_VERSION_NAME = re.compile(r"^v[1-9][0-9]*$")
_YOLO_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
_ACTION_LABEL_TO_ID = {label: class_id for label, class_id in ACTION_CLASSES.items()}


class InspectionStatus(str, Enum):
    VALID = "valid"
    INVALID = "invalid"
    PARTIAL = "partial"
    STALE = "stale"
    INCOMPLETE = "incomplete"
    UNSUPPORTED_SCHEMA = "unsupported_schema"
    LEGACY_UNKNOWN = "legacy_unknown"
    MISSING_ROOT = "missing_root"
    MISSING_POOL = "missing_pool"
    READ_FAILURE = "read_failure"


class DatasetSchema(str, Enum):
    YOLO_EXPORTER = "yolo_exporter_examples_v1"
    GENERIC_YOLO = "generic_yolo_samples_v1"
    ACTION_CROPS = "action_group_crops_v1"
    UNSUPPORTED = "unsupported"


class DatasetLifecycle(str, Enum):
    VALIDATED = "validated"
    COLLECTING = "collecting"
    FINALIZED = "finalized"
    LEGACY_UNKNOWN = "legacy_unknown"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class InspectionError:
    code: str
    message: str
    path: str | None = None


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    severity: str = "error"
    path: str | None = None
    sample_id: str | None = None


@dataclass(frozen=True)
class ProvenanceDetails:
    availability: str = "unavailable"
    annotation_dataset_id: str | None = None
    source_video_id: str | None = None
    source_path: str | None = None
    source_sha256: str | None = None
    clip_id: str | None = None
    clip_revision: int | None = None
    timestamp_ms: int | None = None
    frame_index: int | None = None
    frame_annotation_ids: tuple[str, ...] = ()
    source_suggestion_ids: tuple[str, ...] = ()
    annotation_origin: str | None = None
    annotation_review_status: str | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)
    unavailable_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class SampleSummary:
    sample_id: str
    status: InspectionStatus
    image_path: str | None = None
    label_paths: tuple[str, ...] = ()
    image_sha256: str | None = None
    split: str | None = None
    class_ids: tuple[int, ...] = ()
    bbox_count: int = 0
    label_kind: str = "unknown"
    eligibility: str = "unknown"
    provenance: ProvenanceDetails = field(default_factory=ProvenanceDetails)
    issues: tuple[ValidationIssue, ...] = ()


@dataclass(frozen=True)
class VersionSummary:
    version: str
    schema: DatasetSchema
    lifecycle: DatasetLifecycle
    status: InspectionStatus
    physical_bytes: int | None
    sample_count: int
    image_count: int
    label_count: int
    class_distribution: Mapping[str, int] = field(default_factory=dict)
    split_distribution: Mapping[str, int] = field(default_factory=dict)
    split_class_distribution: Mapping[str, Mapping[str, int]] = field(
        default_factory=dict
    )
    samples: tuple[SampleSummary, ...] = ()
    issues: tuple[ValidationIssue, ...] = ()
    errors: tuple[InspectionError, ...] = ()
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class PoolSummary:
    modality: str
    configured_root: str
    pool_root: str
    cap_bytes: int
    status: InspectionStatus
    total_bytes: int | None
    usage_fraction: float | None
    version_count: int | None
    sample_count: int | None
    image_count: int | None
    versions: tuple[VersionSummary, ...] = ()
    issues: tuple[ValidationIssue, ...] = ()
    errors: tuple[InspectionError, ...] = ()


@dataclass(frozen=True)
class _FileIndex:
    files: tuple[Path, ...]
    sizes: Mapping[Path, int]
    physical_bytes: int
    issues: tuple[ValidationIssue, ...]
    errors: tuple[InspectionError, ...]


@dataclass(frozen=True)
class _ImageCheck:
    valid: bool
    sha256: str | None
    error: str | None


@dataclass
class _InspectionBudget:
    image_checks: int = 0
    hashes: int = 0

    def take_image_check(self) -> bool:
        if self.image_checks >= MAX_IMAGE_CHECKS:
            return False
        self.image_checks += 1
        return True

    def take_hash(self) -> bool:
        if self.hashes >= MAX_HASHES:
            return False
        self.hashes += 1
        return True


def _read_only_connection(database_path: str | Path | None) -> tuple[
    sqlite3.Connection | None, InspectionError | None
]:
    if database_path is None:
        return None, None
    path = Path(database_path).expanduser()
    if not path.is_file():
        return None, InspectionError(
            "database_unavailable", f"Database does not exist: {path}", str(path)
        )
    try:
        connection = sqlite3.connect(
            path.resolve().as_uri() + "?mode=ro",
            uri=True,
            timeout=2.0,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        connection.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
        return connection, None
    except (OSError, sqlite3.Error, ValueError) as exc:
        return None, InspectionError(
            "database_read_failure", f"Could not open database read-only: {exc}", str(path)
        )


def _file_index(root: Path) -> _FileIndex:
    files: list[Path] = []
    sizes: dict[Path, int] = {}
    issues: list[ValidationIssue] = []
    errors: list[InspectionError] = []
    pending = [root]
    total = 0
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    try:
                        if entry.is_symlink():
                            issues.append(
                                ValidationIssue(
                                    "symbolic_link",
                                    "Symbolic links are not followed during inspection.",
                                    path=str(path),
                                )
                            )
                        elif entry.is_dir(follow_symlinks=False):
                            pending.append(path)
                        elif entry.is_file(follow_symlinks=False):
                            size = entry.stat(follow_symlinks=False).st_size
                            files.append(path)
                            sizes[path] = size
                            total += size
                    except OSError as exc:
                        errors.append(
                            InspectionError(
                                "file_stat_failure", str(exc), str(path)
                            )
                        )
        except OSError as exc:
            errors.append(
                InspectionError("directory_read_failure", str(exc), str(directory))
            )
    return _FileIndex(
        tuple(files), sizes, total, tuple(issues), tuple(errors)
    )


def _safe_relative_path(root: Path, value: Any) -> Path | None:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or any(ord(character) < 32 for character in value)
    ):
        return None
    windows_path = PureWindowsPath(value)
    if windows_path.drive or windows_path.is_absolute():
        return None
    relative = PurePosixPath(value)
    if relative.is_absolute() or any(
        part in {"", ".", ".."} for part in value.split("/")
    ):
        return None
    candidate = root.joinpath(*relative.parts)
    try:
        if root.is_symlink():
            return None
        resolved_root = root.resolve()
        resolved = candidate.resolve(strict=False)
    except (OSError, ValueError):
        return None
    if resolved != resolved_root and resolved_root not in resolved.parents:
        return None
    current = root
    if current.is_symlink():
        return None
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            return None
    return candidate


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_image(path: Path, *, calculate_hash: bool) -> _ImageCheck:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                width, height = image.size
                if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                    return _ImageCheck(False, None, "Image dimensions exceed inspection limits.")
                image.verify()
        return _ImageCheck(
            True,
            _sha256_file(path) if calculate_hash else None,
            None,
        )
    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
    ) as exc:
        return _ImageCheck(False, None, str(exc))


def _issue_status(issues: list[ValidationIssue], errors: list[InspectionError],
                  lifecycle: DatasetLifecycle) -> InspectionStatus:
    if errors:
        return InspectionStatus.READ_FAILURE
    codes = {issue.code for issue in issues}
    if "unsupported_schema" in codes:
        return InspectionStatus.UNSUPPORTED_SCHEMA
    error_codes = {
        issue.code for issue in issues if issue.severity == "error"
    }
    if error_codes - {"stale_sample", "incomplete_group"}:
        return InspectionStatus.INVALID
    if "incomplete_group" in error_codes:
        return InspectionStatus.INCOMPLETE
    if "stale_sample" in error_codes:
        return InspectionStatus.STALE
    if any(
        issue.code in {"hash_limit", "image_check_limit"}
        for issue in issues
    ):
        return InspectionStatus.PARTIAL
    if lifecycle == DatasetLifecycle.UNSUPPORTED:
        return InspectionStatus.INVALID
    if lifecycle == DatasetLifecycle.LEGACY_UNKNOWN:
        return InspectionStatus.LEGACY_UNKNOWN
    return InspectionStatus.VALID


def _normalized_split(value: Any) -> str | None:
    if value == "val":
        return "validation"
    return value if isinstance(value, str) and value else None


def _is_over_pool_cap(total_bytes: int, cap_bytes: int) -> bool:
    return total_bytes > cap_bytes


def _status_with_issue(issue: ValidationIssue) -> InspectionStatus:
    if issue.code == "stale_sample":
        return InspectionStatus.STALE
    if issue.code == "incomplete_group":
        return InspectionStatus.INCOMPLETE
    return InspectionStatus.INVALID


def _sample_status(issues: list[ValidationIssue]) -> InspectionStatus:
    errors = [issue for issue in issues if issue.severity == "error"]
    if errors:
        return _status_with_issue(errors[0])
    if any(issue.code in {"hash_limit", "image_check_limit"} for issue in issues):
        return InspectionStatus.PARTIAL
    return InspectionStatus.VALID


def _safe_sample_id(sample_id: Any) -> bool:
    return (
        isinstance(sample_id, str)
        and bool(sample_id)
        and sample_id not in {".", ".."}
        and "/" not in sample_id
        and "\\" not in sample_id
        and ":" not in sample_id
        and not PureWindowsPath(sample_id).drive
        and not any(ord(character) < 32 for character in sample_id)
    )


class _ReadOnlyDatasetDatabase:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection

    def get_source_video(self, source_video_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT * FROM source_videos WHERE id = ?", (source_video_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_clip(self, clip_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT clips.id, clips.annotation_dataset_id, clips.source_video_id,
                   source_videos.source_path AS source_path,
                   latest.revision AS clip_revision, latest.start_ms, latest.end_ms,
                   latest.clip_path, latest.metadata_json AS clip_metadata_json
            FROM clips
            JOIN source_videos
              ON source_videos.id = clips.source_video_id
             AND source_videos.annotation_dataset_id = clips.annotation_dataset_id
            JOIN clip_versions AS latest ON latest.clip_id = clips.id
              AND latest.revision = (
                  SELECT MAX(revision) FROM clip_versions WHERE clip_id = clips.id
              )
            WHERE clips.id = ?
            """,
            (clip_id,),
        ).fetchone()
        return dict(row) if row else None

    def get_clip_workflow_state(self, clip_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT * FROM clip_workflow_states WHERE clip_id = ?", (clip_id,)
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["evidence"] = json.loads(result.pop("evidence_json"))
        return result


class _PoolInspector:
    def __init__(
        self,
        dataset_root: str | Path | None,
        database_path: str | Path | None,
        *,
        task_name: str,
        modality: str,
        cap_bytes: int,
    ):
        self.root = resolve_dataset_storage_root(dataset_root)
        self.task_name = task_name
        self.modality = modality
        self.cap_bytes = cap_bytes
        self.database_path = database_path

    def inspect(self) -> PoolSummary:
        pool_root = self.root / self.task_name
        try:
            root_metadata = self.root.lstat()
        except FileNotFoundError:
            return PoolSummary(
                self.modality, str(self.root), str(pool_root), self.cap_bytes,
                InspectionStatus.MISSING_ROOT, None, None, None, None, None,
                errors=(
                    InspectionError(
                        "missing_root",
                        f"Configured dataset storage root does not exist: {self.root}",
                        str(self.root),
                    ),
                ),
            )
        except OSError as exc:
            return PoolSummary(
                self.modality, str(self.root), str(pool_root), self.cap_bytes,
                InspectionStatus.READ_FAILURE, None, None, None, None, None,
                errors=(
                    InspectionError(
                        "configured_root_stat_failure",
                        f"Could not inspect configured dataset storage root: {exc}",
                        str(self.root),
                    ),
                ),
            )
        if stat.S_ISLNK(root_metadata.st_mode) or not stat.S_ISDIR(root_metadata.st_mode):
            return PoolSummary(
                self.modality, str(self.root), str(pool_root), self.cap_bytes,
                InspectionStatus.READ_FAILURE, None, None, None, None, None,
                errors=(
                    InspectionError(
                        "unsafe_configured_root",
                        f"Configured dataset storage root is not a safe directory: {self.root}",
                        str(self.root),
                    ),
                ),
            )
        try:
            with os.scandir(self.root):
                pass
        except OSError as exc:
            return PoolSummary(
                self.modality, str(self.root), str(pool_root), self.cap_bytes,
                InspectionStatus.READ_FAILURE, None, None, None, None, None,
                errors=(
                    InspectionError(
                        "configured_root_read_failure",
                        f"Could not read configured dataset storage root: {exc}",
                        str(self.root),
                    ),
                ),
            )
        try:
            pool_metadata = pool_root.lstat()
        except FileNotFoundError:
            return PoolSummary(
                self.modality, str(self.root), str(pool_root), self.cap_bytes,
                InspectionStatus.MISSING_POOL, None, None, None, None, None,
                errors=(
                    InspectionError(
                        "missing_pool",
                        f"Managed dataset pool directory is absent: {pool_root}",
                        str(pool_root),
                    ),
                ),
            )
        except OSError as exc:
            return PoolSummary(
                self.modality, str(self.root), str(pool_root), self.cap_bytes,
                InspectionStatus.READ_FAILURE, None, None, None, None, None,
                errors=(
                    InspectionError(
                        "pool_stat_failure",
                        f"Could not inspect managed dataset pool directory: {exc}",
                        str(pool_root),
                    ),
                ),
            )
        if stat.S_ISLNK(pool_metadata.st_mode) or not stat.S_ISDIR(pool_metadata.st_mode):
            return PoolSummary(
                self.modality, str(self.root), str(pool_root), self.cap_bytes,
                InspectionStatus.READ_FAILURE, None, None, None, None, None,
                errors=(
                    InspectionError(
                        "unsafe_pool",
                        f"Managed dataset pool is not a safe directory: {pool_root}",
                        str(pool_root),
                    ),
                ),
            )
        files = _file_index(pool_root)
        connection, database_error = _read_only_connection(self.database_path)
        errors = list(files.errors)
        if database_error is not None:
            errors.append(database_error)
        if connection is not None:
            required_tables = (
                {"frame_annotations", "clips"}
                if self.task_name == "yolo_action_event"
                else {
                    "frame_annotations",
                    "clip_annotations",
                    "clip_workflow_states",
                    "clips",
                    "clip_versions",
                    "source_videos",
                }
            )
            try:
                available_tables = {
                    row["name"]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
            except sqlite3.Error as exc:
                available_tables = set()
                errors.append(
                    InspectionError(
                        "database_schema_read_failure",
                        f"Could not inspect database schema: {exc}",
                        str(self.database_path),
                    )
                )
            missing_tables = sorted(required_tables - available_tables)
            if missing_tables:
                errors.append(
                    InspectionError(
                        "database_schema_unavailable",
                        "Database lacks required inspection tables: "
                        + ", ".join(missing_tables),
                        str(self.database_path),
                    )
                )
                connection.close()
                connection = None
        versions: list[VersionSummary] = []
        version_count = 0
        pool_issues = list(files.issues)
        budget = _InspectionBudget()
        pool_listing_failed = False
        try:
            children = sorted(pool_root.iterdir(), key=lambda item: item.name)
        except OSError as exc:
            pool_listing_failed = True
            errors.append(
                InspectionError("pool_read_failure", str(exc), str(pool_root))
            )
            children = []
        for child in children:
            if not _VERSION_NAME.fullmatch(child.name):
                continue
            version_count += 1
            if child.is_symlink():
                errors.append(
                    InspectionError(
                        "unsafe_version", "Version directory is a symbolic link.", str(child)
                    )
                )
                continue
            if not child.is_dir():
                errors.append(
                    InspectionError(
                        "invalid_version_entry",
                        "Version name does not refer to a directory.",
                        str(child),
                    )
                )
                continue
            version_files = tuple(
                path for path in files.files if child in path.parents
            )
            if self.task_name == "yolo_action_event":
                summary = _inspect_yolo_version(
                    child, version_files, files.sizes, connection, budget
                )
            else:
                summary = _inspect_action_version(
                    child, version_files, files.sizes, connection, budget
                )
            related_file_issues = [
                issue for issue in files.issues
                if issue.path and child in Path(issue.path).parents
            ]
            if related_file_issues:
                summary = replace(
                    summary,
                    status=InspectionStatus.INVALID,
                    issues=summary.issues + tuple(related_file_issues),
                )
            versions.append(summary)
            pool_issues.extend(summary.issues)
            errors.extend(summary.errors)
        versions, cross_issues = _find_pool_duplicates_and_leaks(versions)
        pool_issues.extend(cross_issues)
        filesystem_incomplete = bool(files.errors) or pool_listing_failed
        total_bytes = None if filesystem_incomplete else files.physical_bytes
        if total_bytes is not None and _is_over_pool_cap(total_bytes, self.cap_bytes):
            pool_issues.append(
                ValidationIssue(
                    "pool_cap_exceeded",
                    f"Physical usage {total_bytes} bytes exceeds the {self.cap_bytes}-byte shared-pool cap.",
                )
            )
        if connection is not None:
            connection.close()
        status = _pool_status(versions, pool_issues, errors)
        return PoolSummary(
            modality=self.modality,
            configured_root=str(self.root),
            pool_root=str(pool_root),
            cap_bytes=self.cap_bytes,
            status=status,
            total_bytes=total_bytes,
            usage_fraction=(
                total_bytes / self.cap_bytes
                if total_bytes is not None else None
            ),
            version_count=None if pool_listing_failed else version_count,
            sample_count=(
                None
                if filesystem_incomplete
                else sum(version.sample_count for version in versions)
            ),
            image_count=(
                None
                if filesystem_incomplete
                else sum(version.image_count for version in versions)
            ),
            versions=tuple(versions),
            issues=tuple(pool_issues),
            errors=tuple(errors),
        )


class YoloActionEventInspectionService(_PoolInspector):
    """Inspect YOLO data read-only.

    Pass the active ``ClipLabelerWindow.dataset_storage_root`` value as
    ``dataset_root`` when integrating this service. Omitting it uses the
    repository default; this service does not read config.json or QSettings.
    """

    def __init__(
        self,
        dataset_root: str | Path | None = None,
        database_path: str | Path | None = None,
    ):
        super().__init__(
            dataset_root,
            database_path,
            task_name="yolo_action_event",
            modality="yolo_action_event",
            cap_bytes=YOLO_POOL_CAP_BYTES,
        )


class ActionGroupInspectionService(_PoolInspector):
    """Inspect Action Group crops read-only.

    Pass the active ``ClipLabelerWindow.dataset_storage_root`` value as
    ``dataset_root`` when integrating this service. Omitting it uses the
    repository default; this service does not read config.json or QSettings.
    """

    def __init__(
        self,
        dataset_root: str | Path | None = None,
        database_path: str | Path | None = None,
    ):
        super().__init__(
            dataset_root,
            database_path,
            task_name="action_group_classifier",
            modality="action_group_classifier",
            cap_bytes=ACTION_POOL_CAP_BYTES,
        )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Manifest must contain a JSON object.")
    return value


def _files_under(root: Path, files: tuple[Path, ...]) -> tuple[Path, ...]:
    return tuple(path for path in files if root in path.parents)


def _lookup_example(example: Mapping[str, Any], manifest: Mapping[str, Any],
                    connection: sqlite3.Connection | None) -> ProvenanceDetails:
    source_id = example.get("source_video_id")
    source_rows = manifest.get("sources", [])
    source = next(
        (
            row for row in source_rows
            if isinstance(row, Mapping) and row.get("source_video_id") == source_id
        ),
        {},
    ) if isinstance(source_rows, list) else {}
    annotation_ids = tuple(
        str(label["frame_annotation_id"])
        for label in example.get("labels", [])
        if isinstance(label, Mapping)
        and isinstance(label.get("frame_annotation_id"), str)
    )
    annotation_rows: list[dict[str, Any]] = []
    unavailable = []
    if connection is not None:
        for annotation_id in annotation_ids:
            try:
                row = connection.execute(
                    """
                    SELECT fa.id, fa.class_id, fa.class_code, fa.bbox_json,
                           fa.frame_width, fa.frame_height, fa.timestamp_ms,
                           fa.frame_index, fa.origin, fa.review_status,
                           fa.source_suggestion_id, fa.clip_id, fa.source_video_id,
                           c.annotation_dataset_id
                    FROM frame_annotations AS fa
                    LEFT JOIN clips AS c ON c.id = fa.clip_id
                    WHERE fa.id = ?
                    """,
                    (annotation_id,),
                ).fetchone()
            except sqlite3.Error:
                row = None
            if row is None:
                unavailable.append(f"frame_annotation:{annotation_id}")
                continue
            annotation_rows.append(dict(row))
    else:
        unavailable.append("database_annotation_records")
    if not annotation_ids:
        unavailable.append("frame_annotation_ids")
    suggestion_ids_set: set[str] = set()
    for row in annotation_rows:
        suggestion_id = row.get("source_suggestion_id")
        if isinstance(suggestion_id, str):
            suggestion_ids_set.add(suggestion_id)
    suggestion_ids = tuple(sorted(suggestion_ids_set))
    annotation_dataset_id = manifest.get("annotation_dataset_id")
    if annotation_rows and annotation_dataset_id is None:
        annotation_dataset_id = annotation_rows[0].get("annotation_dataset_id")
    availability = (
        "available"
        if annotation_ids and len(annotation_rows) == len(annotation_ids)
        else "partial" if source_id or annotation_ids else "unavailable"
    )
    return ProvenanceDetails(
        availability=availability,
        annotation_dataset_id=(
            annotation_dataset_id if isinstance(annotation_dataset_id, str) else None
        ),
        source_video_id=source_id if isinstance(source_id, str) else None,
        source_path=(
            source.get("source_path")
            if isinstance(source.get("source_path"), str) else None
        ),
        source_sha256=(
            example.get("source_sha256")
            if isinstance(example.get("source_sha256"), str) else None
        ),
        clip_id=(
            annotation_rows[0].get("clip_id")
            if annotation_rows else None
        ),
        timestamp_ms=(
            example.get("timestamp_ms")
            if isinstance(example.get("timestamp_ms"), int) else None
        ),
        frame_index=(
            example.get("frame_index")
            if isinstance(example.get("frame_index"), int) else None
        ),
        frame_annotation_ids=annotation_ids,
        source_suggestion_ids=suggestion_ids,
        annotation_origin=(
            annotation_rows[0].get("origin") if annotation_rows else None
        ),
        annotation_review_status=(
            annotation_rows[0].get("review_status") if annotation_rows else None
        ),
        attributes={
            "decoded_timestamp_ms": example.get("decoded_timestamp_ms"),
            "timestamp_method": example.get("timestamp_method"),
            "database_annotations": tuple(annotation_rows),
        },
        unavailable_fields=tuple(unavailable + ["clip_revision_at_export"]),
    )


def _validate_exporter_provenance(
    example: Mapping[str, Any],
    provenance: ProvenanceDetails,
    sample_id: str,
) -> list[ValidationIssue]:
    records = provenance.attributes.get("database_annotations", ())
    if not records:
        return []
    labels = example.get("labels", [])
    if not isinstance(labels, list):
        return [
            ValidationIssue(
                "manifest_provenance_mismatch",
                "Manifest annotation records are malformed.",
                sample_id=sample_id,
            )
        ]
    records_by_id = {
        row.get("id"): row for row in records if isinstance(row, Mapping)
    }
    issues = []
    for label in labels:
        if not isinstance(label, Mapping):
            continue
        annotation_id = label.get("frame_annotation_id")
        row = records_by_id.get(annotation_id)
        if row is None:
            continue
        try:
            stored_box = json.loads(row["bbox_json"])
        except (KeyError, TypeError, json.JSONDecodeError):
            stored_box = None
        if (
            row.get("source_video_id") != example.get("source_video_id")
            or row.get("timestamp_ms") != example.get("timestamp_ms")
            or row.get("class_id") != label.get("class_id")
            or row.get("class_code") != label.get("class_code")
            or stored_box != label.get("bbox_xyxy")
            or row.get("origin") != label.get("origin")
            or row.get("review_status") != label.get("review_status")
        ):
            issues.append(
                ValidationIssue(
                    "database_provenance_mismatch",
                    "Stored frame annotation differs from the exported class, box, source, timestamp, or review record.",
                    sample_id=sample_id,
                )
            )
    return issues


def _inspect_yolo_version(
    version_root: Path,
    files: tuple[Path, ...],
    sizes: Mapping[Path, int],
    connection: sqlite3.Connection | None,
    budget: _InspectionBudget,
) -> VersionSummary:
    manifest_path = version_root / "manifest.json"
    issues: list[ValidationIssue] = []
    errors: list[InspectionError] = []
    samples: list[SampleSummary] = []
    class_counts: Counter[str] = Counter({label: 0 for label in YOLO_CLASSES.values()})
    split_counts: Counter[str] = Counter({"train": 0, "validation": 0})
    split_class_counts: dict[str, Counter[str]] = {
        split: Counter({label: 0 for label in YOLO_CLASSES.values()})
        for split in ("train", "validation")
    }
    declared_sample_count = 0
    try:
        manifest = _read_json(manifest_path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        return VersionSummary(
            version_root.name, DatasetSchema.UNSUPPORTED, DatasetLifecycle.LEGACY_UNKNOWN,
            InspectionStatus.READ_FAILURE,
            sum(sizes.get(path, 0) for path in _files_under(version_root, files)),
            0, 0, 0, errors=(
                InspectionError("manifest_read_failure", str(exc), str(manifest_path)),
            ),
        )
    examples = manifest.get("examples")
    generic_samples = manifest.get("samples")
    if isinstance(examples, list) and generic_samples is None:
        declared_sample_count = len(examples)
        schema = DatasetSchema.YOLO_EXPORTER
        lifecycle = _manifest_lifecycle(
            manifest.get("state"), task_name="yolo_action_event"
        )
        if lifecycle == DatasetLifecycle.UNSUPPORTED:
            issues.append(
                ValidationIssue(
                    "unsupported_lifecycle",
                    f"YOLO exporter lifecycle state {manifest.get('state')!r} is unsupported.",
                )
            )
        if (
            manifest.get("task") != "yolo_action_event"
            or not isinstance(manifest.get("target"), Mapping)
            or manifest["target"].get("target_id") != YOLO_TARGET.target_id
            or manifest["target"].get("labels")
            != list(YOLO_TARGET.labels)
            or manifest.get("dataset_schema_version", 1) != 1
        ):
            issues.append(
                ValidationIssue(
                    "target_contract_mismatch",
                    "YOLO exporter target/class contract differs from the shipped 32-class mapping.",
                )
            )
        if not examples:
            issues.append(
                ValidationIssue("empty_dataset", "YOLO exporter manifest contains no examples.")
            )
        _check_exporter_data_yaml(version_root, files, issues)
        samples, local_issues, local_errors, class_counts, split_counts, split_class_counts = (
            _inspect_exporter_examples(
                version_root, files, examples, manifest, connection,
                budget,
            )
        )
        issues.extend(local_issues)
        errors.extend(local_errors)
        for sample in samples:
            split = sample.split
            if split:
                split_counts[split] += 1
            for class_id in sample.class_ids:
                label = YOLO_CLASSES.get(class_id, f"invalid:{class_id}")
                class_counts[label] += 1
                if split:
                    split_class_counts[split][label] += 1
    elif isinstance(generic_samples, list) and examples is None:
        declared_sample_count = len(generic_samples)
        schema = DatasetSchema.GENERIC_YOLO
        lifecycle = _manifest_lifecycle(
            manifest.get("state"), task_name="yolo_action_event"
        )
        if lifecycle == DatasetLifecycle.UNSUPPORTED:
            issues.append(
                ValidationIssue(
                    "unsupported_lifecycle",
                    f"Generic YOLO lifecycle state {manifest.get('state')!r} is unsupported.",
                )
            )
        if (
            manifest.get("task") != "yolo_action_event"
            or not isinstance(manifest.get("target_contract"), Mapping)
            or manifest["target_contract"].get("target_id")
            != YOLO_TARGET.target_id
            or manifest.get("class_map")
            != {str(index): label for index, label in YOLO_CLASSES.items()}
        ):
            issues.append(
                ValidationIssue(
                    "target_contract_mismatch",
                    "Generic YOLO manifest class mapping differs from the shipped 32-class mapping.",
                )
            )
        samples, local_issues, local_errors = _inspect_generic_yolo_samples(
            version_root, files, generic_samples, connection, budget
        )
        issues.extend(local_issues)
        errors.extend(local_errors)
        for sample in samples:
            if sample.split:
                split_counts[sample.split] += 1
            for class_id in sample.class_ids:
                label = YOLO_CLASSES.get(class_id, f"invalid:{class_id}")
                class_counts[label] += 1
                if sample.split:
                    split_class_counts[sample.split][label] += 1
    else:
        schema = DatasetSchema.UNSUPPORTED
        lifecycle = DatasetLifecycle.UNSUPPORTED
        issues.append(
            ValidationIssue(
                "unsupported_schema",
                "Manifest must use exactly one recognized YOLO layout: examples or samples.",
            )
        )
        samples = []
    if lifecycle == DatasetLifecycle.LEGACY_UNKNOWN:
        issues.append(
            ValidationIssue(
                "legacy_lifecycle_unknown",
                "Manifest does not declare a recognized lifecycle state.",
                severity="warning",
            )
        )
    file_issues, file_errors = _file_index_issues(files)
    issues.extend(file_issues)
    errors.extend(file_errors)
    status = _issue_status(issues, errors, lifecycle)
    image_count = sum(
        1 for path in files
        if path.suffix.lower() in _YOLO_IMAGE_SUFFIXES
        and any(part == "images" for part in path.relative_to(version_root).parts)
    ) if schema == DatasetSchema.YOLO_EXPORTER else sum(
        1 for path in files
        if path.suffix.lower() in _YOLO_IMAGE_SUFFIXES
        and "samples" in path.relative_to(version_root).parts
    )
    label_count = sum(
        1 for path in files
        if path.suffix.lower() == ".txt"
        and "labels" in path.relative_to(version_root).parts
    ) if schema == DatasetSchema.YOLO_EXPORTER else sum(
        1 for path in files
        if path.name == "labels.txt"
        and "samples" in path.relative_to(version_root).parts
    )
    return VersionSummary(
        version=version_root.name,
        schema=schema,
        lifecycle=lifecycle,
        status=status,
        physical_bytes=sum(sizes.get(path, 0) for path in _files_under(version_root, files)),
        sample_count=declared_sample_count,
        image_count=image_count,
        label_count=label_count,
        class_distribution=dict(class_counts),
        split_distribution=dict(split_counts),
        split_class_distribution={
            split: dict(values) for split, values in split_class_counts.items()
        },
        samples=tuple(samples),
        issues=tuple(issues),
        errors=tuple(errors),
        limitations=(
            ("The active exporter manifest does not preserve the Clip revision at export time.",)
            if schema == DatasetSchema.YOLO_EXPORTER
            else ("The generic builder schema has no version lifecycle state.",)
            if schema == DatasetSchema.GENERIC_YOLO
            else ()
        ),
    )


def _manifest_lifecycle(
    value: Any, *, task_name: str
) -> DatasetLifecycle:
    allowed = {
        "yolo_action_event": {"validated": DatasetLifecycle.VALIDATED},
        "action_group_classifier": {
            "collecting": DatasetLifecycle.COLLECTING,
            "finalized": DatasetLifecycle.FINALIZED,
        },
    }
    if value is None:
        return DatasetLifecycle.LEGACY_UNKNOWN
    return allowed.get(task_name, {}).get(value, DatasetLifecycle.UNSUPPORTED)


def _check_exporter_data_yaml(
    version_root: Path, files: tuple[Path, ...], issues: list[ValidationIssue]
) -> None:
    path = version_root / "data.yaml"
    if path not in files:
        issues.append(
            ValidationIssue("missing_data_yaml", "YOLO trainer data.yaml is missing.", path=str(path))
        )
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        issues.append(
            ValidationIssue("data_yaml_read_failure", str(exc), path=str(path))
        )
        return
    actual: dict[int, str] = {}
    in_names = False
    malformed = False
    for line in lines:
        stripped = line.strip()
        if stripped == "names:":
            in_names = True
            continue
        if in_names:
            match = re.fullmatch(r"(\d+):\s*(.+)", stripped)
            if not match:
                if stripped:
                    malformed = True
                continue
            try:
                actual[int(match.group(1))] = json.loads(match.group(2))
            except (ValueError, json.JSONDecodeError):
                malformed = True
    expected = dict(enumerate(YOLO_TARGET.labels))
    if malformed or actual != expected:
        issues.append(
            ValidationIssue(
                "data_yaml_class_map_mismatch",
                "Trainer data.yaml names do not exactly match the shipped YOLO class IDs.",
                path=str(path),
            )
        )


def _inspect_exporter_examples(
    version_root: Path,
    files: tuple[Path, ...],
    examples: list[Any],
    manifest: Mapping[str, Any],
    connection: sqlite3.Connection | None,
    budget: _InspectionBudget,
) -> tuple[
    list[SampleSummary],
    list[ValidationIssue],
    list[InspectionError],
    Counter[str],
    Counter[str],
    dict[str, Counter[str]],
]:
    issues: list[ValidationIssue] = []
    errors: list[InspectionError] = []
    samples: list[SampleSummary] = []
    classes: Counter[str] = Counter({label: 0 for label in YOLO_CLASSES.values()})
    splits: Counter[str] = Counter({"train": 0, "validation": 0})
    split_classes: dict[str, Counter[str]] = {
        split: Counter({label: 0 for label in YOLO_CLASSES.values()})
        for split in ("train", "validation")
    }
    image_paths = {
        path.relative_to(version_root).as_posix(): path
        for path in files if path.suffix.lower() in _YOLO_IMAGE_SUFFIXES
        and "images" in path.relative_to(version_root).parts
    }
    label_paths = {
        path.relative_to(version_root).as_posix(): path
        for path in files if path.suffix.lower() == ".txt"
        and "labels" in path.relative_to(version_root).parts
    }
    seen_image_refs: set[str] = set()
    seen_label_refs: set[str] = set()
    seen_splits: dict[str, str] = {}
    for index, example in enumerate(examples):
        if not isinstance(example, Mapping):
            issues.append(
                ValidationIssue("malformed_example", "Example must be an object.", sample_id=str(index))
            )
            continue
        sample_id = str(example.get("image_path") or f"example-{index}")
        local: list[ValidationIssue] = []
        image_ref = example.get("image_path")
        label_ref = example.get("label_path")
        image_path = _safe_relative_path(version_root, image_ref)
        label_path = _safe_relative_path(version_root, label_ref)
        if image_path is None:
            local.append(ValidationIssue("unsafe_image_path", "Example image path is unsafe or malformed.", path=str(image_ref), sample_id=sample_id))
        elif image_path not in files:
            local.append(ValidationIssue("missing_image", "Example image file is missing.", path=str(image_path), sample_id=sample_id))
        else:
            seen_image_refs.add(image_path.relative_to(version_root).as_posix())
        if label_path is None:
            local.append(ValidationIssue("unsafe_label_path", "Example label path is unsafe or malformed.", path=str(label_ref), sample_id=sample_id))
        elif label_path not in files:
            local.append(ValidationIssue("missing_label", "Example label file is missing.", path=str(label_path), sample_id=sample_id))
        else:
            seen_label_refs.add(label_path.relative_to(version_root).as_posix())
        split = _normalized_split(example.get("split"))
        if split not in {"train", "validation"}:
            local.append(ValidationIssue("invalid_split", "Example split must be train or val.", sample_id=sample_id))
            split = None
        source_sha = example.get("source_sha256")
        if isinstance(source_sha, str) and split:
            previous = seen_splits.setdefault(source_sha, split)
            if previous != split:
                local.append(ValidationIssue("source_split_leakage", "One source video appears in multiple splits.", sample_id=sample_id))
        class_ids: list[int] = []
        box_count = 0
        if label_path is not None and label_path in files:
            parsed_ids, label_issues, row_count = _parse_yolo_labels(label_path, sample_id)
            class_ids.extend(parsed_ids)
            box_count = row_count
            local.extend(label_issues)
            if image_path is not None and image_path in files:
                image_size = _image_size(image_path)
                declared_labels = example.get("labels")
                if image_size is not None and isinstance(declared_labels, list):
                    if len(declared_labels) != len(parsed_ids):
                        local.append(ValidationIssue("manifest_label_count_mismatch", "Manifest labels and YOLO label rows differ.", sample_id=sample_id))
                    else:
                        for label_index, entry in enumerate(declared_labels):
                            if not isinstance(entry, Mapping) or entry.get("class_id") != parsed_ids[label_index]:
                                local.append(ValidationIssue("manifest_label_mismatch", "YOLO label class differs from its manifest record.", sample_id=sample_id))
                                continue
                            bbox = entry.get("bbox_xyxy")
                            if (
                                not isinstance(bbox, list)
                                or len(bbox) != 4
                                or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in bbox)
                            ):
                                local.append(ValidationIssue("malformed_manifest_box", "Manifest bounding box is malformed.", sample_id=sample_id))
                                continue
                            x1, y1, x2, y2 = bbox
                            width, height = image_size
                            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                                local.append(ValidationIssue("invalid_manifest_box", "Manifest box is outside image bounds.", sample_id=sample_id))
                            else:
                                expected = (
                                    (x1 + x2) / (2 * width),
                                    (y1 + y2) / (2 * height),
                                    (x2 - x1) / width,
                                    (y2 - y1) / height,
                                )
                                actual = _label_coordinates(label_path, label_index)
                                if actual is not None and any(
                                    abs(expected[offset] - actual[offset]) > 1e-5
                                    for offset in range(4)
                                ):
                                    local.append(ValidationIssue("manifest_box_mismatch", "YOLO label row differs from the stored annotation box.", sample_id=sample_id))
        image_digest = None
        if image_path is not None and image_path in files:
            if not budget.take_image_check():
                local.append(ValidationIssue("image_check_limit", "Image validation limit reached; remaining images were not decoded.", severity="warning", sample_id=sample_id))
            else:
                calculate_hash = budget.take_hash()
                if not calculate_hash:
                    local.append(ValidationIssue("hash_limit", "Hash inspection limit reached; remaining images were not hashed.", severity="warning", sample_id=sample_id))
                checked = _check_image(image_path, calculate_hash=calculate_hash)
                if not checked.valid:
                    local.append(ValidationIssue("corrupt_image", checked.error or "Image cannot be decoded.", path=str(image_path), sample_id=sample_id))
                image_digest = checked.sha256
                expected_image_hash = example.get("image_sha256")
                if (
                    checked.valid
                    and calculate_hash
                    and expected_image_hash != image_digest
                ):
                    local.append(ValidationIssue("image_hash_mismatch", "Image hash differs from the exporter manifest.", path=str(image_path), sample_id=sample_id))
        provenance = _lookup_example(example, manifest, connection)
        local.extend(_validate_exporter_provenance(example, provenance, sample_id))
        if provenance.availability != "available":
            local.append(ValidationIssue("provenance_unavailable", "One or more optional database provenance records are unavailable.", severity="warning", sample_id=sample_id))
        status = _sample_status(local)
        sample = SampleSummary(
            sample_id=sample_id,
            status=status,
            image_path=str(image_path) if image_path is not None and image_path in files else None,
            label_paths=(str(label_path),) if label_path is not None and label_path in files else (),
            image_sha256=image_digest,
            split=split,
            class_ids=tuple(class_ids),
            bbox_count=box_count,
            label_kind="stored_frame_annotation",
            eligibility="manifest_validated" if manifest.get("state") == "validated" else "unknown",
            provenance=provenance,
            issues=tuple(local),
        )
        samples.append(sample)
        issues.extend(local)
    for relative, path in image_paths.items():
        if relative not in seen_image_refs:
            issues.append(ValidationIssue("orphan_image", "Image has no manifest example.", path=str(path)))
    for relative, path in label_paths.items():
        if relative not in seen_label_refs:
            issues.append(ValidationIssue("orphan_label", "Label file has no manifest example.", path=str(path)))
    return samples, issues, errors, classes, splits, split_classes


def _image_size(path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(path) as image:
            width, height = image.size
            return (width, height) if width > 0 and height > 0 else None
    except (OSError, ValueError, UnidentifiedImageError):
        return None


def _label_coordinates(path: Path, row_index: int) -> tuple[float, float, float, float] | None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        fields = lines[row_index].split()
        values = tuple(float(value) for value in fields[1:])
        if len(values) == 4:
            return values
    except (OSError, UnicodeError, ValueError, IndexError):
        return None
    return None


def _parse_yolo_labels(
    path: Path, sample_id: str
) -> tuple[list[int], list[ValidationIssue], int]:
    ids: list[int] = []
    issues: list[ValidationIssue] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        return [], [ValidationIssue("label_read_failure", str(exc), path=str(path), sample_id=sample_id)], 0
    if not lines:
        return [], [ValidationIssue("empty_label_file", "YOLO label file has no boxes.", path=str(path), sample_id=sample_id)], 0
    for line_number, line in enumerate(lines, 1):
        fields = line.split()
        if len(fields) != 5:
            issues.append(ValidationIssue("malformed_label", f"YOLO row {line_number} must contain five fields.", path=str(path), sample_id=sample_id))
            continue
        try:
            class_id = int(fields[0])
            coordinates = [float(value) for value in fields[1:]]
        except ValueError:
            issues.append(ValidationIssue("malformed_label", f"YOLO row {line_number} contains non-numeric fields.", path=str(path), sample_id=sample_id))
            continue
        if class_id not in YOLO_CLASSES:
            issues.append(ValidationIssue("invalid_class_id", f"YOLO class ID {class_id} is outside the shipped mapping.", path=str(path), sample_id=sample_id))
            continue
        if not all(math.isfinite(value) for value in coordinates):
            issues.append(ValidationIssue("invalid_box", f"YOLO row {line_number} contains a non-finite box.", path=str(path), sample_id=sample_id))
            continue
        center_x, center_y, width, height = coordinates
        if (
            not (0 < width <= 1 and 0 < height <= 1)
            or not (0 <= center_x <= 1 and 0 <= center_y <= 1)
            or center_x - width / 2 < 0
            or center_y - height / 2 < 0
            or center_x + width / 2 > 1
            or center_y + height / 2 > 1
        ):
            issues.append(ValidationIssue("invalid_box", f"YOLO row {line_number} has invalid normalized bounds.", path=str(path), sample_id=sample_id))
            continue
        ids.append(class_id)
    return ids, issues, len(lines)


def _inspect_generic_yolo_samples(
    version_root: Path,
    files: tuple[Path, ...],
    records: list[Any],
    connection: sqlite3.Connection | None,
    budget: _InspectionBudget,
) -> tuple[list[SampleSummary], list[ValidationIssue], list[InspectionError]]:
    issues: list[ValidationIssue] = []
    errors: list[InspectionError] = []
    samples: list[SampleSummary] = []
    seen_ids: set[str] = set()
    actual_sidecars = {
        path.parent.name: path for path in files if path.name == "sample.json"
    }
    declared_image_paths: set[Path] = set()
    declared_label_paths: set[Path] = set()
    for record in records:
        if not isinstance(record, Mapping):
            issues.append(ValidationIssue("malformed_sample", "Generic YOLO sample must be an object."))
            continue
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or not _safe_sample_id(sample_id):
            issues.append(ValidationIssue("malformed_sample", "Generic YOLO sample has no ID."))
            continue
        if sample_id in seen_ids:
            issues.append(ValidationIssue("duplicate_sample_id", "Sample ID occurs more than once.", sample_id=sample_id))
        seen_ids.add(sample_id)
        local: list[ValidationIssue] = []
        sample_root = _safe_relative_path(
            version_root, f"samples/{sample_id}"
        )
        if sample_root is None:
            issues.append(
                ValidationIssue(
                    "unsafe_sample_id",
                    "Generic YOLO sample ID is not a safe path component.",
                    sample_id=sample_id,
                )
            )
            continue
        sidecar = actual_sidecars.get(sample_id)
        if sidecar is None:
            local.append(ValidationIssue("missing_sidecar", "Sample sidecar is missing.", path=str(sample_root / "sample.json"), sample_id=sample_id))
        else:
            try:
                if _read_json(sidecar) != dict(record):
                    local.append(ValidationIssue("sidecar_manifest_mismatch", "Sample sidecar disagrees with the manifest.", path=str(sidecar), sample_id=sample_id))
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
                local.append(ValidationIssue("sidecar_read_failure", str(exc), path=str(sidecar), sample_id=sample_id))
        files_value = record.get("files", {})
        if not isinstance(files_value, Mapping):
            files_value = {}
            local.append(ValidationIssue("malformed_sample_files", "Sample file declarations are malformed.", sample_id=sample_id))
        image_record = files_value.get("image")
        labels_record = files_value.get("labels")
        image_path = (
            _safe_relative_path(sample_root, image_record.get("path"))
            if isinstance(image_record, Mapping)
            else None
        )
        labels_path = (
            _safe_relative_path(sample_root, labels_record.get("path"))
            if isinstance(labels_record, Mapping)
            else None
        )
        if image_path is None or image_path not in files:
            local.append(
                ValidationIssue(
                    "unsafe_image_path" if image_path is None else "missing_image",
                    "Generic YOLO image path is unsafe or malformed."
                    if image_path is None
                    else "Generic YOLO sample image is missing.",
                    path=str(sample_root),
                    sample_id=sample_id,
                )
            )
            image_path = None
        else:
            declared_image_paths.add(image_path)
            expected_hash = files_value["image"].get("sha256")
            digest = None
            if budget.take_hash():
                digest = _hash_if_available(image_path)
                if digest is None:
                    local.append(ValidationIssue("image_hash_read_failure", "Image could not be hashed.", path=str(image_path), sample_id=sample_id))
                elif expected_hash != digest:
                    local.append(ValidationIssue("image_hash_mismatch", "Image hash differs from the manifest.", path=str(image_path), sample_id=sample_id))
                elif files_value["image"].get("size_bytes") != image_path.stat().st_size:
                    local.append(ValidationIssue("image_size_mismatch", "Image size differs from the manifest.", path=str(image_path), sample_id=sample_id))
            else:
                local.append(ValidationIssue("hash_limit", "Hash inspection limit reached; remaining images were not hashed.", severity="warning", sample_id=sample_id))
            if budget.take_image_check():
                checked = _check_image(image_path, calculate_hash=False)
                if not checked.valid:
                    local.append(ValidationIssue("corrupt_image", checked.error or "Image cannot be decoded.", path=str(image_path), sample_id=sample_id))
            else:
                local.append(ValidationIssue("image_check_limit", "Image validation limit reached; remaining images were not decoded.", severity="warning", sample_id=sample_id))
        ids: list[int] = []
        box_count = 0
        if labels_path is None or labels_path not in files:
            local.append(
                ValidationIssue(
                    "unsafe_label_path" if labels_path is None else "missing_label",
                    "Generic YOLO label path is unsafe or malformed."
                    if labels_path is None
                    else "Generic YOLO sample label file is missing.",
                    path=str(sample_root),
                    sample_id=sample_id,
                )
            )
            labels_path = None
        else:
            declared_label_paths.add(labels_path)
            labels_record = files_value["labels"]
            if budget.take_hash():
                labels_hash = _hash_if_available(labels_path)
                if labels_hash != labels_record.get("sha256"):
                    local.append(ValidationIssue("label_hash_mismatch", "Label hash differs from the manifest.", path=str(labels_path), sample_id=sample_id))
                if labels_record.get("size_bytes") != labels_path.stat().st_size:
                    local.append(ValidationIssue("label_size_mismatch", "Label size differs from the manifest.", path=str(labels_path), sample_id=sample_id))
            else:
                local.append(ValidationIssue("hash_limit", "Hash inspection limit reached; remaining files were not hashed.", severity="warning", sample_id=sample_id))
            ids, label_issues, box_count = _parse_yolo_labels(labels_path, sample_id)
            local.extend(label_issues)
        metadata = record.get("metadata", {})
        if not isinstance(metadata, Mapping):
            metadata = {}
        labels = metadata.get("labels", [])
        if isinstance(labels, list):
            if len(labels) != len(ids):
                local.append(ValidationIssue("manifest_label_count_mismatch", "Sample metadata labels and label rows differ.", sample_id=sample_id))
            for label_index, label in enumerate(labels):
                if not isinstance(label, Mapping):
                    local.append(ValidationIssue("malformed_manifest_label", "Sample label metadata must be an object.", sample_id=sample_id))
                    continue
                class_id = label.get("class_id")
                if isinstance(class_id, int) and class_id not in YOLO_CLASSES:
                    local.append(ValidationIssue("invalid_class_id", f"YOLO class ID {class_id} is outside the shipped mapping.", sample_id=sample_id))
                elif label_index < len(ids) and class_id != ids[label_index]:
                    local.append(ValidationIssue("manifest_label_mismatch", "YOLO label file class differs from sample metadata.", sample_id=sample_id))
                bbox = label.get("bbox_xyxy")
                width, height = metadata.get("frame_width"), metadata.get("frame_height")
                if (
                    not isinstance(bbox, list)
                    or len(bbox) != 4
                    or not isinstance(width, int)
                    or not isinstance(height, int)
                    or width <= 0
                    or height <= 0
                    or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in bbox)
                    or not (0 <= bbox[0] < bbox[2] <= width and 0 <= bbox[1] < bbox[3] <= height)
                ):
                    local.append(ValidationIssue("invalid_manifest_box", "Stored YOLO box is malformed or outside the frame.", sample_id=sample_id))
                elif labels_path is not None and label_index < len(ids):
                    actual = _label_coordinates(labels_path, label_index)
                    if actual is not None:
                        expected = (
                            (bbox[0] + bbox[2]) / (2 * width),
                            (bbox[1] + bbox[3]) / (2 * height),
                            (bbox[2] - bbox[0]) / width,
                            (bbox[3] - bbox[1]) / height,
                        )
                        if any(abs(expected[offset] - actual[offset]) > 1e-5 for offset in range(4)):
                            local.append(ValidationIssue("manifest_box_mismatch", "YOLO label row differs from the stored annotation box.", sample_id=sample_id))
        split = _normalized_split(metadata.get("split"))
        class_id_values = tuple(ids)
        provenance = _generic_yolo_provenance(metadata, connection)
        status = _sample_status(local)
        sample = SampleSummary(
            sample_id, status, str(image_path) if image_path else None,
            (str(labels_path),) if labels_path else (),
            digest if image_path else None,
            split, class_id_values, box_count, "stored_frame_annotation",
            "unknown", provenance, tuple(local),
        )
        samples.append(sample)
        issues.extend(local)
    for sample_id, sidecar in actual_sidecars.items():
        if sample_id not in seen_ids:
            issues.append(ValidationIssue("orphan_sidecar", "Sample sidecar is not listed in the manifest.", path=str(sidecar), sample_id=sample_id))
    for path in files:
        relative = path.relative_to(version_root)
        if "samples" in relative.parts and path.suffix.lower() in _YOLO_IMAGE_SUFFIXES and path not in declared_image_paths:
            issues.append(ValidationIssue("orphan_image", "Image is not declared by any sample.", path=str(path)))
        if "samples" in relative.parts and path.name == "labels.txt" and path not in declared_label_paths:
            issues.append(ValidationIssue("orphan_label", "Label file is not declared by any sample.", path=str(path)))
    return samples, issues, errors


def _hash_if_available(path: Path) -> str | None:
    try:
        return _sha256_file(path)
    except OSError:
        return None


def _generic_yolo_provenance(
    metadata: Mapping[str, Any], connection: sqlite3.Connection | None
) -> ProvenanceDetails:
    frame_ids = metadata.get("frame_annotation_ids", [])
    annotation_ids = tuple(value for value in frame_ids if isinstance(value, str)) if isinstance(frame_ids, list) else ()
    unavailable = []
    if connection is None:
        unavailable.append("database_annotation_records")
    rows = []
    if connection is not None:
        for annotation_id in annotation_ids:
            try:
                row = connection.execute(
                    "SELECT id, class_id, class_code, bbox_json, origin, review_status, source_suggestion_id, clip_id, source_video_id FROM frame_annotations WHERE id = ?",
                    (annotation_id,),
                ).fetchone()
                if row:
                    rows.append(dict(row))
                else:
                    unavailable.append(f"frame_annotation:{annotation_id}")
            except sqlite3.Error:
                unavailable.append(f"frame_annotation:{annotation_id}")
    return ProvenanceDetails(
        availability="available" if annotation_ids and len(rows) == len(annotation_ids) else "partial" if annotation_ids else "unavailable",
        annotation_dataset_id=metadata.get("annotation_dataset_id"),
        source_video_id=metadata.get("source_video_id"),
        source_sha256=metadata.get("source_sha256"),
        clip_id=metadata.get("clip_id"),
        timestamp_ms=metadata.get("timestamp_ms"),
        frame_annotation_ids=annotation_ids,
        source_suggestion_ids=tuple(sorted({row["source_suggestion_id"] for row in rows if isinstance(row.get("source_suggestion_id"), str)})),
        annotation_origin=metadata.get("origin"),
        attributes={"database_annotations": tuple(rows)},
        unavailable_fields=tuple(unavailable),
    )


def _file_index_issues(
    files: tuple[Path, ...]
) -> tuple[list[ValidationIssue], list[InspectionError]]:
    issues = []
    errors = []
    for path in files:
        if path.is_symlink():
            issues.append(ValidationIssue("symbolic_link", "Symbolic links are not inspected.", path=str(path)))
    return issues, errors


def _inspect_action_version(
    version_root: Path,
    files: tuple[Path, ...],
    sizes: Mapping[Path, int],
    connection: sqlite3.Connection | None,
    budget: _InspectionBudget,
) -> VersionSummary:
    manifest_path = version_root / "manifest.json"
    issues: list[ValidationIssue] = []
    errors: list[InspectionError] = []
    try:
        manifest = _read_json(manifest_path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        return VersionSummary(
            version_root.name, DatasetSchema.UNSUPPORTED, DatasetLifecycle.LEGACY_UNKNOWN,
            InspectionStatus.READ_FAILURE,
            sum(sizes.get(path, 0) for path in _files_under(version_root, files)),
            0, 0, 0, errors=(
                InspectionError("manifest_read_failure", str(exc), str(manifest_path)),
            ),
        )
    samples_data = manifest.get("samples")
    if (
        manifest.get("task") != "action_group_classifier"
        or not isinstance(samples_data, list)
        or not isinstance(manifest.get("target_contract"), Mapping)
        or manifest["target_contract"].get("target_id") != ACTION_TARGET.target_id
    ):
        return VersionSummary(
            version_root.name, DatasetSchema.UNSUPPORTED, DatasetLifecycle.UNSUPPORTED,
            InspectionStatus.UNSUPPORTED_SCHEMA,
            sum(sizes.get(path, 0) for path in _files_under(version_root, files)),
            0, 0, 0,
            issues=(ValidationIssue("unsupported_schema", "Action manifest schema or target is unsupported."),),
        )
    lifecycle = _manifest_lifecycle(
        manifest.get("state"), task_name="action_group_classifier"
    )
    if lifecycle == DatasetLifecycle.LEGACY_UNKNOWN:
        issues.append(ValidationIssue("legacy_lifecycle_unknown", "Action manifest lifecycle is not recognized.", severity="warning"))
    elif lifecycle == DatasetLifecycle.UNSUPPORTED:
        issues.append(
            ValidationIssue(
                "unsupported_lifecycle",
                f"Action lifecycle state {manifest.get('state')!r} is unsupported.",
            )
        )
    expected_class_map = {
        str(class_id): label for label, class_id in ACTION_CLASSES.items()
    }
    if manifest.get("class_map") != expected_class_map:
        issues.append(ValidationIssue("class_map_mismatch", "Action manifest is not the shipped nine-way single-label mapping."))
    manifest_schema = manifest.get(
        "manifest_schema_version",
        manifest.get("dataset_schema_version", 1),
    )
    if manifest_schema != 1:
        issues.append(ValidationIssue("unsupported_schema", f"Action manifest schema version {manifest_schema!r} is unsupported."))
    if manifest.get("version") != version_root.name:
        issues.append(ValidationIssue("version_mismatch", "Manifest version does not match its directory."))
    sample_sidecars = {
        path.parent.name: path for path in files if path.name == "sample.json"
    }
    declared_files: set[Path] = set()
    sample_summaries: list[SampleSummary] = []
    eligibility_records: list[ActionSampleRecord] = []
    class_counts: Counter[str] = Counter({label: 0 for label in ACTION_CLASSES})
    split_counts: Counter[str] = Counter(
        {"train": 0, "validation": 0, "test": 0}
    )
    split_class_counts: dict[str, Counter[str]] = {
        split: Counter({label: 0 for label in ACTION_CLASSES})
        for split in ("train", "validation", "test")
    }
    seen_sample_ids: set[str] = set()
    image_count = 0
    for record in samples_data:
        if not isinstance(record, Mapping):
            issues.append(ValidationIssue("malformed_sample", "Action sample entry must be an object."))
            continue
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or not _safe_sample_id(sample_id):
            issues.append(
                ValidationIssue(
                    "unsafe_sample_id",
                    "Action sample ID is not a safe path component.",
                )
            )
            continue
        local: list[ValidationIssue] = []
        if sample_id in seen_sample_ids:
            local.append(ValidationIssue("duplicate_sample_id", "Action sample ID occurs more than once.", sample_id=sample_id))
        seen_sample_ids.add(sample_id)
        sidecar = sample_sidecars.get(sample_id)
        if sidecar is None:
            local.append(ValidationIssue("missing_sidecar", "Action sample sidecar is missing.", path=str(version_root / "samples" / sample_id / "sample.json"), sample_id=sample_id))
        else:
            try:
                if _read_json(sidecar) != dict(record):
                    local.append(ValidationIssue("sidecar_manifest_mismatch", "Action sidecar disagrees with its manifest entry.", path=str(sidecar), sample_id=sample_id))
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
                local.append(ValidationIssue("sidecar_read_failure", str(exc), path=str(sidecar), sample_id=sample_id))
        files_record = record.get("files")
        metadata = record.get("metadata")
        if not isinstance(files_record, Mapping) or not isinstance(metadata, Mapping):
            local.append(ValidationIssue("malformed_sample", "Action sample files or metadata are malformed.", sample_id=sample_id))
            files_record = {}
            metadata = {}
        image_record = files_record.get("image")
        if not isinstance(image_record, Mapping):
            image_record = {}
        sample_root = _safe_relative_path(
            version_root, f"samples/{sample_id}"
        )
        image_name = image_record.get("path")
        image_path = (
            _safe_relative_path(sample_root, image_name)
            if sample_root is not None
            and isinstance(image_name, str)
            and image_name
            else None
        )
        image_digest = None
        if image_path is None or image_path not in files:
            local.append(
                ValidationIssue(
                    "unsafe_crop_path" if image_path is None else "missing_crop",
                    "Action crop path is unsafe or malformed."
                    if image_path is None
                    else "Action crop is missing.",
                    path=str(sample_root) if sample_root is not None else str(version_root),
                    sample_id=sample_id,
                )
            )
            image_path = None
        else:
            image_count += 1
            declared_files.add(image_path)
            expected_hash = image_record.get("sha256")
            actual_hash = None
            if budget.take_hash():
                actual_hash = _hash_if_available(image_path)
                if actual_hash is None:
                    local.append(ValidationIssue("image_hash_read_failure", "Action crop could not be hashed.", path=str(image_path), sample_id=sample_id))
                elif expected_hash != actual_hash:
                    local.append(ValidationIssue("image_hash_mismatch", "Action crop hash differs from its manifest.", path=str(image_path), sample_id=sample_id))
            else:
                local.append(ValidationIssue("hash_limit", "Hash inspection limit reached; remaining crops were not hashed.", severity="warning", sample_id=sample_id))
            image_digest = actual_hash
            if budget.take_image_check():
                checked = _check_image(image_path, calculate_hash=False)
                if not checked.valid:
                    local.append(ValidationIssue("corrupt_image", checked.error or "Crop cannot be decoded.", path=str(image_path), sample_id=sample_id))
            else:
                local.append(ValidationIssue("image_check_limit", "Image validation limit reached; remaining crops were not decoded.", severity="warning", sample_id=sample_id))
        action_class = metadata.get("action_class")
        if not isinstance(action_class, str) or action_class not in ACTION_CLASSES:
            local.append(ValidationIssue("invalid_action_class", "Action label is outside the shipped nine-way class map.", sample_id=sample_id))
        else:
            class_counts[action_class] += 1
        split = metadata.get("split")
        if not isinstance(split, str) or split not in {"train", "validation", "test"}:
            local.append(ValidationIssue("invalid_split", "Action split is not recognized.", sample_id=sample_id))
            split = None
        if split:
            split_counts[split] += 1
            if isinstance(action_class, str) and action_class in ACTION_CLASSES:
                split_class_counts[split][action_class] += 1
        _validate_action_metadata(metadata, local, sample_id)
        provenance = _action_provenance(metadata, connection)
        if provenance.availability != "available":
            local.append(
                ValidationIssue(
                    "provenance_unavailable",
                    "One or more Action sample provenance records are unavailable.",
                    severity="warning",
                    sample_id=sample_id,
                )
            )
        if connection is not None and isinstance(record.get("metadata"), Mapping):
            eligibility_records.append(
                ActionSampleRecord(version_root.name, version_root, record)
            )
        sample_status = _sample_status(local)
        sample_summaries.append(
            SampleSummary(
                sample_id=sample_id,
                status=sample_status,
                image_path=str(image_path) if image_path else None,
                image_sha256=image_digest,
                split=split,
                class_ids=(
                    (_ACTION_LABEL_TO_ID[action_class],)
                    if isinstance(action_class, str)
                    and action_class in _ACTION_LABEL_TO_ID
                    else ()
                ),
                label_kind=_action_label_kind(metadata),
                eligibility="unavailable" if connection is None else "pending",
                provenance=provenance,
                issues=tuple(local),
            )
        )
        issues.extend(local)
    for sample_id, sidecar in sample_sidecars.items():
        if sample_id not in seen_sample_ids:
            issues.append(ValidationIssue("orphan_sidecar", "Action sidecar is not listed in the manifest.", path=str(sidecar), sample_id=sample_id))
    for path in files:
        relative = path.relative_to(version_root)
        if "samples" in relative.parts and path.suffix.lower() in _YOLO_IMAGE_SUFFIXES and path not in declared_files:
            issues.append(ValidationIssue("orphan_crop", "Crop file is not declared by the manifest.", path=str(path)))
    _check_action_groups(samples_data, issues)
    if connection is not None:
        readonly_db = _ReadOnlyDatasetDatabase(connection)
        try:
            eligibility = assess_current_action_samples(readonly_db, eligibility_records)
        except sqlite3.Error as exc:
            errors.append(
                InspectionError(
                    "eligibility_read_failure",
                    f"Could not assess current Action eligibility: {exc}",
                    str(manifest_path),
                )
            )
        else:
            status_map = eligibility.sample_statuses
            usable_ids = {
                (sample["dataset_version"], sample["sample_id"])
                for sample in eligibility.usable_samples
            }
            refreshed = []
            for sample in sample_summaries:
                key = (version_root.name, sample.sample_id)
                value = status_map.get(key, "unavailable")
                eligibility_state = (
                    "invalid_sample" if sample.status == InspectionStatus.INVALID
                    else "current_eligible" if key in usable_ids
                    else "stale" if value == "stale"
                    else "incomplete" if value == "incomplete"
                    else value
                )
                if value in {"stale", "incomplete"}:
                    issue = ValidationIssue(
                        "stale_sample" if value == "stale" else "incomplete_group",
                        "Sample no longer satisfies current training eligibility."
                        if value == "stale"
                        else "Sample belongs to an incomplete Action crop group.",
                        sample_id=sample.sample_id,
                    )
                    issues.append(issue)
                    sample = replace(
                        sample,
                        status=_status_with_issue(issue),
                        eligibility=eligibility_state,
                        label_kind=sample.label_kind,
                        issues=sample.issues + (issue,),
                    )
                else:
                    sample = replace(
                        sample,
                        eligibility=eligibility_state,
                        label_kind=(
                            "approved_training_label"
                            if key in usable_ids
                            and sample.label_kind == "human_feedback_or_correction"
                            else sample.label_kind
                        ),
                    )
                refreshed.append(sample)
            sample_summaries = refreshed
            for group_id in eligibility.incomplete_groups:
                if not any(
                    issue.code == "incomplete_group"
                    and f": {group_id}." in issue.message
                    for issue in issues
                ):
                    issues.append(
                        ValidationIssue(
                            "incomplete_group", f"Incomplete Action group: {group_id}."
                        )
                    )
    if manifest.get("sample_count") not in (None, len(samples_data)):
        issues.append(ValidationIssue("sample_count_mismatch", "Manifest sample_count differs from the sample list."))
    physical_bytes = sum(sizes.get(path, 0) for path in _files_under(version_root, files))
    if manifest.get("storage_size_bytes") not in (None, physical_bytes):
        issues.append(ValidationIssue("storage_size_mismatch", "Manifest storage_size_bytes differs from physical version size."))
    file_issues, file_errors = _file_index_issues(files)
    issues.extend(file_issues)
    errors.extend(file_errors)
    status = _issue_status(issues, errors, lifecycle)
    return VersionSummary(
        version=version_root.name,
        schema=DatasetSchema.ACTION_CROPS,
        lifecycle=lifecycle,
        status=status,
        physical_bytes=physical_bytes,
        sample_count=len(samples_data),
        image_count=image_count,
        label_count=0,
        class_distribution=dict(class_counts),
        split_distribution=dict(split_counts),
        split_class_distribution={split: dict(counts) for split, counts in split_class_counts.items()},
        samples=tuple(sample_summaries),
        issues=tuple(issues),
        errors=tuple(errors),
        limitations=(
            "Current eligibility is assessed against the database's latest verified annotation, frame, and Clip revision.",
            "Raw model suggestions are referenced separately; only verified reviewed labels are training labels.",
        ),
    )


def _validate_action_metadata(
    metadata: Mapping[str, Any],
    issues: list[ValidationIssue],
    sample_id: str,
) -> None:
    if metadata.get("sample_contract") != "reviewed_action_frame_v1":
        issues.append(ValidationIssue("invalid_sample_contract", "Action sample contract is unsupported.", sample_id=sample_id))
    if metadata.get("class_map") != {
        str(class_id): label for label, class_id in ACTION_CLASSES.items()
    }:
        issues.append(ValidationIssue("class_map_mismatch", "Action sample class map is not the shipped nine-way map.", sample_id=sample_id))
    if metadata.get("review_status") != "verified" or metadata.get("annotation_review_status") != "verified":
        issues.append(ValidationIssue("unreviewed_label", "Action crop is not backed by verified detection and annotation records.", sample_id=sample_id))
    annotation_origin = metadata.get("annotation_origin")
    if not isinstance(annotation_origin, str) or annotation_origin not in {
        "user_created", "user_corrected", "ai_accepted_by_user"
    }:
        issues.append(ValidationIssue("invalid_annotation_origin", "Action label origin is not an accepted reviewed origin.", sample_id=sample_id))
    crop = metadata.get("crop_provenance")
    if not isinstance(crop, Mapping):
        issues.append(ValidationIssue("missing_crop_provenance", "Action crop provenance is missing.", sample_id=sample_id))
        return
    if crop.get("input_contract") != "verified_action_event_bbox_v1":
        issues.append(ValidationIssue("invalid_crop_contract", "Crop was not declared as a verified action-event box crop.", sample_id=sample_id))
    bbox = crop.get("bbox_xyxy")
    width, height = crop.get("frame_width"), crop.get("frame_height")
    if (
        not isinstance(bbox, list)
        or len(bbox) != 4
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
        or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in bbox)
        or not (0 <= bbox[0] < bbox[2] <= width and 0 <= bbox[1] < bbox[3] <= height)
    ):
        issues.append(ValidationIssue("invalid_crop_box", "Stored source-frame crop box is invalid.", sample_id=sample_id))


def _action_label_kind(metadata: Mapping[str, Any]) -> str:
    origin = metadata.get("annotation_origin")
    if not isinstance(origin, str):
        return "unknown"
    if origin in {"user_corrected", "ai_accepted_by_user", "user_created"}:
        return "human_feedback_or_correction"
    if origin in {"model_prediction", "ai_suggested", "raw_model_prediction"}:
        return "raw_model_prediction"
    return "unknown"


def _action_provenance(
    metadata: Mapping[str, Any], connection: sqlite3.Connection | None
) -> ProvenanceDetails:
    unavailable = []
    if connection is None:
        unavailable.append("current_database_reference_validation")
    ids = metadata.get("frame_annotation_ids", [])
    frame_ids = tuple(value for value in ids if isinstance(value, str)) if isinstance(ids, list) else ()
    source_id = metadata.get("source_video_id")
    frame_records = []
    annotation = None
    source_path = None
    if connection is not None:
        for frame_id in frame_ids:
            try:
                row = connection.execute(
                    """
                    SELECT id, source_video_id, clip_id, class_code, review_status,
                           origin, timestamp_ms, frame_index, source_frame_sha256,
                           timestamp_method
                    FROM frame_annotations WHERE id = ?
                    """,
                    (frame_id,),
                ).fetchone()
            except sqlite3.Error:
                unavailable.append(f"frame_annotation:{frame_id}")
                continue
            if row is None:
                unavailable.append(f"frame_annotation:{frame_id}")
            else:
                frame_records.append(dict(row))
        try:
            source = connection.execute(
                "SELECT source_path FROM source_videos WHERE id = ?",
                (source_id,),
            ).fetchone() if isinstance(source_id, str) else None
            source_path = source["source_path"] if source else None
            annotation = connection.execute(
                """
                SELECT source_suggestion_id, origin, review_status
                FROM clip_annotations WHERE id = ?
                """,
                (metadata.get("annotation_id"),),
            ).fetchone()
        except sqlite3.Error:
            unavailable.append("source_or_clip_annotation_record")
        if source_path is None:
            unavailable.append("source_video_record")
        if annotation is None:
            unavailable.append("clip_annotation_record")
    return ProvenanceDetails(
        availability=(
            "available"
            if connection is not None
            and frame_ids
            and len(frame_records) == len(frame_ids)
            and annotation is not None
            else "partial" if metadata else "unavailable"
        ),
        annotation_dataset_id=metadata.get("annotation_dataset_id"),
        source_video_id=source_id if isinstance(source_id, str) else None,
        source_path=source_path if isinstance(source_path, str) else None,
        source_sha256=metadata.get("source_sha256"),
        clip_id=metadata.get("clip_id"),
        clip_revision=metadata.get("clip_revision") if isinstance(metadata.get("clip_revision"), int) else None,
        timestamp_ms=metadata.get("timestamp_ms") if isinstance(metadata.get("timestamp_ms"), int) else None,
        frame_index=metadata.get("frame_index") if isinstance(metadata.get("frame_index"), int) else None,
        frame_annotation_ids=frame_ids,
        source_suggestion_ids=(
            (annotation["source_suggestion_id"],)
            if annotation is not None
            and isinstance(annotation["source_suggestion_id"], str)
            else ()
        ),
        annotation_origin=(
            annotation["origin"] if annotation is not None
            else metadata.get("annotation_origin")
        ),
        annotation_review_status=(
            annotation["review_status"] if annotation is not None
            else metadata.get("annotation_review_status")
        ),
        attributes={
            "action_class": metadata.get("action_class"),
            "main_tags": metadata.get("main_tags"),
            "crop_provenance": metadata.get("crop_provenance"),
            "publication_group_id": metadata.get("publication_group_id"),
            "database_frame_annotations": tuple(frame_records),
        },
        unavailable_fields=tuple(unavailable),
    )


def _check_action_groups(
    records: list[Any],
    issues: list[ValidationIssue],
) -> None:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        if not isinstance(record, Mapping):
            continue
        metadata = record.get("metadata")
        if isinstance(metadata, Mapping) and isinstance(metadata.get("sample_group_id"), str):
            grouped[metadata["sample_group_id"]].append(record)
    for group_id, items in grouped.items():
        metadata = items[0].get("metadata", {})
        expected_values = metadata.get("sample_group_frame_ids")
        expected = (
            set(expected_values)
            if isinstance(expected_values, list)
            and all(isinstance(value, str) for value in expected_values)
            else set()
        )
        actual_values = [
            item.get("metadata", {}).get("frame_annotation_id")
            for item in items
        ]
        actual = (
            set(actual_values)
            if all(isinstance(value, str) for value in actual_values)
            else set()
        )
        consistent = all(
            isinstance(
                item.get("metadata", {}).get("sample_group_frame_ids"), list
            )
            and all(
                isinstance(value, str)
                for value in item.get("metadata", {}).get("sample_group_frame_ids", [])
            )
            and set(
                item.get("metadata", {}).get("sample_group_frame_ids", [])
            ) == expected
            and item.get("metadata", {}).get("clip_id") == metadata.get("clip_id")
            and item.get("metadata", {}).get("annotation_id") == metadata.get("annotation_id")
            and item.get("metadata", {}).get("action_class") == metadata.get("action_class")
            for item in items
        )
        if len(items) != 3 or len(expected) != 3 or actual != expected or not consistent:
            issues.append(ValidationIssue("incomplete_group", f"Incomplete Action crop group: {group_id}."))


def _find_pool_duplicates_and_leaks(
    versions: list[VersionSummary],
) -> tuple[list[VersionSummary], list[ValidationIssue]]:
    digest_owners: dict[str, list[tuple[int, int]]] = defaultdict(list)
    source_splits: dict[str, set[str]] = defaultdict(set)
    pool_issues: list[ValidationIssue] = []
    for version_index, version in enumerate(versions):
        for sample_index, sample in enumerate(version.samples):
            if sample.image_sha256:
                digest_owners[sample.image_sha256].append((version_index, sample_index))
            source_sha = sample.provenance.source_sha256
            if source_sha and sample.split:
                source_splits[source_sha].add(sample.split)
    updated = list(versions)
    version_issues: dict[int, list[ValidationIssue]] = defaultdict(list)
    sample_issues: dict[tuple[int, int], list[ValidationIssue]] = defaultdict(list)
    for owners in digest_owners.values():
        if len(owners) < 2:
            continue
        issue = ValidationIssue(
            "duplicate_image_hash",
            f"Exact duplicate image content is present {len(owners)} times in the shared pool.",
        )
        pool_issues.append(issue)
        for owner in owners:
            version_index, sample_index = owner
            version_issues[version_index].append(issue)
            sample_issues[owner].append(
                replace(issue, sample_id=versions[version_index].samples[sample_index].sample_id)
            )
    for source_sha, splits in source_splits.items():
        if len(splits) < 2:
            continue
        issue = ValidationIssue(
            "source_split_leakage",
            f"Source {source_sha} occurs in multiple splits in the shared pool.",
        )
        pool_issues.append(issue)
        for version_index, version in enumerate(versions):
            for sample_index, sample in enumerate(version.samples):
                if sample.provenance.source_sha256 == source_sha:
                    version_issues[version_index].append(issue)
                    sample_issues[(version_index, sample_index)].append(
                        replace(issue, sample_id=sample.sample_id)
                    )
    for version_index, version in enumerate(versions):
        samples = tuple(
            replace(sample, issues=sample.issues + tuple(sample_issues[(version_index, sample_index)]))
            for sample_index, sample in enumerate(version.samples)
        )
        issues = version.issues + tuple(version_issues[version_index])
        status = _issue_status(list(issues), list(version.errors), version.lifecycle)
        updated[version_index] = replace(version, samples=samples, issues=issues, status=status)
    return updated, pool_issues


def _pool_status(
    versions: list[VersionSummary],
    issues: list[ValidationIssue],
    errors: list[InspectionError],
) -> InspectionStatus:
    if errors:
        return InspectionStatus.READ_FAILURE
    if any(issue.code == "pool_cap_exceeded" for issue in issues):
        return InspectionStatus.INVALID
    statuses = {version.status for version in versions}
    for status in (
        InspectionStatus.READ_FAILURE,
        InspectionStatus.UNSUPPORTED_SCHEMA,
        InspectionStatus.INVALID,
        InspectionStatus.INCOMPLETE,
        InspectionStatus.STALE,
        InspectionStatus.PARTIAL,
        InspectionStatus.LEGACY_UNKNOWN,
    ):
        if status in statuses:
            return status
    if any(issue.severity == "error" for issue in issues):
        return InspectionStatus.INVALID
    return InspectionStatus.VALID
