from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ActionSampleRecord:
    version: str
    version_root: Path
    sample: Mapping[str, Any]


@dataclass(frozen=True)
class ActionEligibilityReport:
    usable_samples: tuple[dict[str, Any], ...]
    stale_sample_count: int
    incomplete_groups: tuple[str, ...]
    sample_statuses: Mapping[tuple[str, str], str]


def _safe_sample_image_path(
    version_root: Path,
    sample_id: Any,
    sample: Mapping[str, Any],
) -> Path | None:
    if (
        not isinstance(sample_id, str)
        or not sample_id
        or sample_id in {".", ".."}
        or "/" in sample_id
        or "\\" in sample_id
        or ":" in sample_id
        or any(ord(character) < 32 for character in sample_id)
    ):
        return None
    windows_id = PureWindowsPath(sample_id)
    if windows_id.drive or windows_id.is_absolute():
        return None
    files = sample.get("files")
    image = files.get("image") if isinstance(files, Mapping) else None
    image_name = image.get("path") if isinstance(image, Mapping) else None
    if (
        not isinstance(image_name, str)
        or not image_name
        or "\\" in image_name
        or PurePosixPath(image_name).is_absolute()
        or PureWindowsPath(image_name).drive
        or any(
            part in {"", ".", ".."}
            for part in image_name.split("/")
        )
    ):
        return None
    relative_parts = ("samples", sample_id, *image_name.split("/"))
    candidate = version_root.joinpath(*relative_parts)
    try:
        resolved_root = version_root.resolve()
        resolved_candidate = candidate.resolve(strict=False)
    except (OSError, ValueError):
        return None
    if (
        resolved_candidate != resolved_root
        and resolved_root not in resolved_candidate.parents
    ):
        return None
    current = version_root
    if current.is_symlink():
        return None
    for part in relative_parts:
        current = current / part
        if current.is_symlink():
            return None
    return candidate


def assess_current_action_samples(
    database: Any,
    records: Sequence[ActionSampleRecord],
) -> ActionEligibilityReport:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    latest_annotation_ids: dict[str, str | None] = {}
    latest_clip_revisions: dict[str, int | None] = {}
    current_frame_ids: dict[str, set[str]] = {}
    sample_statuses: dict[tuple[str, str], str] = {}
    stale_count = 0

    for record in records:
        sample = record.sample
        if not isinstance(sample, Mapping):
            sample_statuses[(record.version, "")] = "invalid"
            continue
        metadata = sample.get("metadata", {})
        sample_id = sample.get("sample_id")
        status_key = (record.version, sample_id if isinstance(sample_id, str) else "")
        if not isinstance(metadata, Mapping):
            sample_statuses[status_key] = "invalid"
            continue
        image_path = _safe_sample_image_path(record.version_root, sample_id, sample)
        if image_path is None:
            sample_statuses[status_key] = "invalid"
            continue
        clip_id = metadata.get("clip_id")
        if not isinstance(clip_id, str):
            stale_count += 1
            sample_statuses[status_key] = "stale"
            continue
        if clip_id not in latest_annotation_ids:
            latest_row = database.connection.execute(
                """
                SELECT id, review_status, review_state, origin
                FROM clip_annotations
                WHERE clip_id = ? ORDER BY revision DESC LIMIT 1
                """,
                (clip_id,),
            ).fetchone()
            workflow_state = database.get_clip_workflow_state(clip_id)
            latest_annotation_ids[clip_id] = (
                latest_row["id"]
                if (
                    latest_row
                    and latest_row["review_status"] == "verified"
                    and latest_row["review_state"] == "confirmed"
                    and latest_row["origin"]
                    in {"user_created", "user_corrected", "ai_accepted_by_user"}
                    and (
                        workflow_state is None
                        or workflow_state["status"] == "approved"
                    )
                )
                else None
            )
            clip = database.get_clip(clip_id)
            latest_clip_revisions[clip_id] = (
                int(clip["clip_revision"]) if clip else None
            )
            current_frame_rows = database.connection.execute(
                """
                SELECT fa.id
                FROM frame_annotations AS fa
                WHERE fa.clip_id = ?
                  AND fa.class_code = 'action_event'
                  AND fa.review_status = 'verified'
                  AND fa.origin IN (
                      'user_created', 'user_corrected', 'ai_accepted_by_user'
                  )
                  AND fa.timestamp_ms >= ?
                  AND fa.timestamp_ms < ?
                  AND NOT EXISTS (
                      SELECT 1 FROM frame_annotations AS child
                      WHERE child.supersedes_id = fa.id
                  )
                """,
                (
                    clip_id,
                    int(clip["start_ms"]) if clip else -1,
                    int(clip["end_ms"]) if clip else -1,
                ),
            ).fetchall()
            current_frame_ids[clip_id] = {
                row["id"] for row in current_frame_rows
            }
        if (
            metadata.get("annotation_id") != latest_annotation_ids[clip_id]
            or metadata.get("clip_revision") != latest_clip_revisions[clip_id]
            or not isinstance(metadata.get("frame_annotation_id"), str)
            or metadata.get("frame_annotation_id") not in current_frame_ids[clip_id]
        ):
            stale_count += 1
            sample_statuses[status_key] = "stale"
            continue
        group_id = metadata.get("sample_group_id")
        if not isinstance(group_id, str) or not group_id:
            stale_count += 1
            sample_statuses[status_key] = "stale"
            continue
        if not all(
            isinstance(metadata.get(field), str)
            for field in ("action_class", "split", "source_sha256")
        ):
            sample_statuses[status_key] = "invalid"
            continue
        sample_statuses[status_key] = "current"
        grouped[group_id].append(
            {
                "sample": sample,
                "version": record.version,
                "root": record.version_root,
            }
        )

    usable: list[dict[str, Any]] = []
    incomplete_groups = []
    for group_id, items in grouped.items():
        first_metadata = items[0]["sample"]["metadata"]
        expected_ids = _string_set(first_metadata.get("sample_group_frame_ids"))
        expected_group = (
            first_metadata.get("clip_id"),
            first_metadata.get("annotation_id"),
            first_metadata.get("action_class"),
            first_metadata.get("source_sha256"),
            first_metadata.get("split"),
        )
        actual_ids = _string_set(
            [
                item["sample"]["metadata"].get("frame_annotation_id")
                for item in items
            ]
        )
        publication_ids = _optional_string_set(
            [
                item["sample"]["metadata"].get("publication_group_id")
                for item in items
            ]
        )
        publication_sample_ids = first_metadata.get(
            "publication_group_sample_ids"
        )
        sample_ids = _string_set(
            [item["sample"].get("sample_id") for item in items]
        )
        valid_expected_ids = (
            isinstance(first_metadata.get("sample_group_frame_ids"), list)
            and len(expected_ids) == len(first_metadata["sample_group_frame_ids"])
        )
        has_publication_metadata = any(
            value is not None for value in publication_ids
        )
        publication_group_complete = (
            not has_publication_metadata
            or (
                publication_ids == {group_id}
                and isinstance(group_id, str)
                and isinstance(publication_sample_ids, list)
                and len(publication_sample_ids) == 3
                and all(isinstance(value, str) for value in publication_sample_ids)
                and len(set(publication_sample_ids)) == 3
                and sample_ids == set(publication_sample_ids)
                and all(
                    item["sample"]["metadata"].get(
                        "publication_group_sample_ids"
                    )
                    == publication_sample_ids
                    for item in items
                )
            )
        )
        consistent_group = valid_expected_ids and all(
            _string_set(
                item["sample"]["metadata"].get("sample_group_frame_ids")
            )
            == expected_ids
            and isinstance(
                item["sample"]["metadata"].get("sample_group_frame_ids"), list
            )
            and len(
                _string_set(item["sample"]["metadata"].get("sample_group_frame_ids"))
            )
            == len(item["sample"]["metadata"].get("sample_group_frame_ids", []))
            and (
                item["sample"]["metadata"].get("clip_id"),
                item["sample"]["metadata"].get("annotation_id"),
                item["sample"]["metadata"].get("action_class"),
                item["sample"]["metadata"].get("source_sha256"),
                item["sample"]["metadata"].get("split"),
            )
            == expected_group
            for item in items
        )
        if (
            len(items) != 3
            or len(expected_ids) != 3
            or actual_ids != expected_ids
            or not consistent_group
            or len({item["version"] for item in items}) != 1
            or not publication_group_complete
        ):
            incomplete_groups.append(group_id)
            for item in items:
                key = (item["version"], item["sample"].get("sample_id", ""))
                sample_statuses[key] = "incomplete"
            continue
        for item in items:
            sample = item["sample"]
            metadata = sample["metadata"]
            image = sample["files"]["image"]
            image_path = _safe_sample_image_path(
                item["root"], sample["sample_id"], sample
            )
            if image_path is None:
                continue
            usable.append(
                {
                    "sample_id": sample["sample_id"],
                    "action_class": metadata["action_class"],
                    "split": metadata["split"],
                    "source_sha256": metadata["source_sha256"],
                    "image_path": image_path,
                    "image_sha256": image.get("sha256"),
                    "dataset_version": item["version"],
                    "metadata": metadata,
                }
            )

    return ActionEligibilityReport(
        usable_samples=tuple(usable),
        stale_sample_count=stale_count,
        incomplete_groups=tuple(incomplete_groups),
        sample_statuses=sample_statuses,
    )


def _string_set(value: Any) -> set[str]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in value
    ):
        return set()
    return set(value)


def _optional_string_set(value: list[Any]) -> set[str | None]:
    if not all(item is None or isinstance(item, str) for item in value):
        return set()
    return set(value)
