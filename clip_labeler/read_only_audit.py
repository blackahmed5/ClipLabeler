from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

from .support.dataset_audit import audit_cnn_dataset, audit_yolo_dataset

from .dataset_builder import (
    ActionGroupClassifierDatasetBuilder,
    DatasetQuota,
    YoloActionEventDatasetBuilder,
)
from .model_targets import get_model_target, training_dataset_kind
from .taxonomy import (
    MAIN_TAG_MODIFIERS,
    FinalTagRecord,
    MainTagInstance,
    SubTagInstance,
    TAXONOMY_PATH,
    TaxonomyEngine,
)


_REQUIRED_TABLES = {
    "annotation_datasets",
    "clip_annotations",
    "clips",
    "source_videos",
    "taxonomy_versions",
    "training_datasets",
    "training_dataset_labels",
    "model_target_versions",
}


def _connect_read_only(database_path: str | Path) -> sqlite3.Connection:
    path = Path(database_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Annotation database does not exist: {path}")
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def audit_taxonomy(taxonomy_path: str | Path = TAXONOMY_PATH) -> dict[str, Any]:
    path = Path(taxonomy_path).expanduser()
    try:
        taxonomy = TaxonomyEngine(path)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        return {
            "valid": False,
            "path": str(path),
            "errors": [str(error)],
        }
    return {
        "valid": True,
        "path": str(path),
        "taxonomy_id": taxonomy.taxonomy_id,
        "taxonomy_version": taxonomy.taxonomy_version,
        "main_tag_count": len(taxonomy.main_definitions),
        "general_sub_tag_count": len(taxonomy.sub_definitions),
        "attribute_count": len(taxonomy.attribute_definitions),
        "errors": [],
    }


def _check_annotation(
    annotation: sqlite3.Row,
    taxonomies: dict[str, TaxonomyEngine],
    errors: list[str],
    warnings: list[str],
) -> None:
    prefix = f"Annotation {annotation['id']}"
    taxonomy = taxonomies.get(annotation["taxonomy_version_id"])
    if taxonomy is None:
        errors.append(f"{prefix}: referenced taxonomy snapshot is missing or invalid.")
        return
    try:
        main_tags = json.loads(annotation["main_tags_json"])
        sub_tags = json.loads(annotation["sub_tags_json"])
        modifier_metadata = json.loads(annotation["modifier_metadata_json"] or "{}")
    except (TypeError, json.JSONDecodeError) as error:
        errors.append(f"{prefix}: invalid annotation JSON: {error}")
        return
    if not isinstance(main_tags, list):
        errors.append(f"{prefix}: main_tags_json must contain a list.")
        return
    if not isinstance(sub_tags, list):
        errors.append(f"{prefix}: sub_tags_json must contain a list.")
        return
    if not isinstance(modifier_metadata, dict):
        errors.append(f"{prefix}: modifier_metadata_json must contain an object.")
    elif "evidence" in modifier_metadata and not isinstance(
        modifier_metadata["evidence"], list
    ):
        errors.append(f"{prefix}: modifier evidence must contain a list.")

    if not main_tags:
        errors.append(f"{prefix}: at least one Main Tag is required.")
    if len(main_tags) > 2:
        errors.append(f"{prefix}: no more than two Main Tags are allowed.")

    seen_main_codes: set[str] = set()
    validated_mains = []
    for index, tag in enumerate(main_tags):
        if not isinstance(tag, dict):
            errors.append(f"{prefix}: Main Tag {index + 1} must be an object.")
            continue
        code = tag.get("code")
        if not isinstance(code, str) or not code:
            errors.append(f"{prefix}: Main Tag {index + 1} has no string code.")
            continue
        if code in seen_main_codes:
            errors.append(f"{prefix}: Main Tag {code!r} is duplicated.")
        seen_main_codes.add(code)
        attributes = tag.get("attributes", [])
        if not isinstance(attributes, list) or not all(
            isinstance(value, str) for value in attributes
        ):
            errors.append(f"{prefix}: attributes for {code!r} must be a string list.")
            attributes = []
        if len(attributes) != len(set(attributes)):
            errors.append(f"{prefix}: attributes for {code!r} contain duplicates.")
        legacy_modifiers = [value for value in attributes if value == "not_"]
        if legacy_modifiers:
            warnings.append(
                f"{prefix}: legacy modifier attribute preserved for Main Tag {code!r}."
            )
        canonical_attributes = [
            value for value in attributes if value not in {"not_"}
        ]
        unknown_attributes = set(canonical_attributes) - set(
            taxonomy.attribute_definitions
        )
        if unknown_attributes:
            errors.append(
                f"{prefix}: unknown attributes for {code!r}: "
                f"{sorted(unknown_attributes)}."
            )
        modifier = tag.get("modifier")
        if modifier is not None and modifier not in MAIN_TAG_MODIFIERS:
            errors.append(f"{prefix}: unknown modifier for {code!r}: {modifier!r}.")
        resolved = taxonomy.is_main_tag(code)
        if not resolved:
            warnings.append(f"{prefix}: unresolved legacy Main Tag {code!r}.")
        validated_mains.append(
            MainTagInstance(
                code=code,
                attributes=canonical_attributes,
                resolved=resolved,
                raw_token=code if not resolved else None,
                modifier=modifier,
            )
        )

    validated_subs = []
    for index, tag in enumerate(sub_tags):
        if not isinstance(tag, dict):
            errors.append(f"{prefix}: General Sub Tag {index + 1} must be an object.")
            continue
        code = tag.get("code")
        if not isinstance(code, str) or not code:
            errors.append(f"{prefix}: General Sub Tag {index + 1} has no string code.")
            continue
        only = tag.get("only", False)
        if not isinstance(only, bool):
            errors.append(f"{prefix}: only for General Sub Tag {code!r} must be boolean.")
            only = False
        resolved = taxonomy.is_sub_tag(code)
        if not resolved:
            warnings.append(f"{prefix}: unresolved legacy General Sub Tag {code!r}.")
        validated_subs.append(
            SubTagInstance(
                code=code,
                only=only,
                resolved=resolved,
                raw_token=code if not resolved else None,
            )
        )

    record = FinalTagRecord(
        main_tags=validated_mains,
        sub_tags=validated_subs,
        provenance="read_only_audit",
    )
    errors.extend(
        f"{prefix}: {error}"
        for error in taxonomy.validate(record, allow_unresolved=True)
    )


def _has_modifier_label(value: str) -> bool:
    return value in MAIN_TAG_MODIFIERS or value.startswith(
        ("not_", "only_", "ignore_")
    )


def _check_training_labels(
    connection: sqlite3.Connection,
    errors: list[str],
) -> int:
    targets: dict[str, tuple[str, list[str]]] = {}
    for row in connection.execute(
        """
        SELECT id, model_type, target_definition_json, metadata_json
        FROM training_datasets
        """
    ):
        prefix = f"Training Dataset {row['id']}"
        try:
            target = json.loads(row["target_definition_json"])
        except (TypeError, json.JSONDecodeError) as error:
            errors.append(f"{prefix}: invalid target JSON: {error}")
            continue
        if not isinstance(target, dict):
            errors.append(f"{prefix}: target definition must be an object.")
            continue
        target_id = target.get("target_id")
        target_version = target.get("target_version")
        try:
            registered_target = get_model_target(target_id, target_version)
            expected_kind = training_dataset_kind(registered_target)
        except ValueError as error:
            errors.append(f"{prefix}: {error}")
            continue

        registered_version = connection.execute(
            """
            SELECT contract_json FROM model_target_versions
            WHERE target_id = ? AND version = ?
            """,
            (registered_target.target_id, registered_target.version),
        ).fetchone()
        if registered_version is None:
            errors.append(
                f"{prefix}: target version "
                f"{registered_target.target_id}:{registered_target.version} "
                "is not registered in this database."
            )
            continue
        try:
            stored_contract = json.loads(registered_version["contract_json"])
        except (TypeError, json.JSONDecodeError) as error:
            errors.append(
                f"{prefix}: registered target contract is invalid JSON: {error}"
            )
            continue
        if stored_contract != registered_target.contract():
            errors.append(
                f"{prefix}: registered target contract differs from "
                "the versioned model-target registry."
            )
            continue

        labels = target.get("labels")
        if (
            not isinstance(labels, list)
            or not labels
            or not all(isinstance(label, str) and label for label in labels)
            or len(labels) != len(set(labels))
        ):
            errors.append(f"{prefix}: target labels must be a non-empty unique string list.")
            labels = []
        if target.get("target_id") != registered_target.target_id:
            errors.append(f"{prefix}: target ID does not match the registered target.")
        if target.get("target_version") != registered_target.version:
            errors.append(f"{prefix}: target version does not match the registered target.")
        if target.get("kind") != expected_kind:
            errors.append(
                f"{prefix}: target kind {target.get('kind')!r} does not match "
                f"registered task kind {expected_kind!r}."
            )
        if row["model_type"] != registered_target.model_id:
            errors.append(
                f"{prefix}: model type {row['model_type']!r} does not match "
                f"registered target model {registered_target.model_id!r}."
            )
        if labels != list(registered_target.labels):
            errors.append(
                f"{prefix}: target label order does not match the registered target."
            )
        for field in ("input_contract", "output_contract"):
            if target.get(field) != getattr(registered_target, field):
                errors.append(
                    f"{prefix}: {field} does not match the registered target."
                )
        try:
            metadata = json.loads(row["metadata_json"])
        except (TypeError, json.JSONDecodeError) as error:
            errors.append(f"{prefix}: invalid target metadata JSON: {error}")
            continue
        if not isinstance(metadata, dict):
            errors.append(f"{prefix}: target metadata must be an object.")
            continue
        if metadata.get("target_id") != registered_target.target_id:
            errors.append(f"{prefix}: target metadata ID does not match the target.")
        if metadata.get("target_version") != registered_target.version:
            errors.append(
                f"{prefix}: target metadata version does not match the target."
            )
        if any(_has_modifier_label(label) for label in labels):
            errors.append(
                f"{prefix}: Main Tag modifiers cannot be model classes."
            )
        targets[row["id"]] = (expected_kind, list(registered_target.labels))

    rows = connection.execute(
        "SELECT id, training_dataset_id, label_json FROM training_dataset_labels"
    )
    label_count = 0
    for row in rows:
        label_count += 1
        target = targets.get(row["training_dataset_id"])
        if target is None:
            errors.append(
                f"Training label {row['id']}: target dataset is missing or invalid."
            )
            continue
        try:
            value = json.loads(row["label_json"])
        except (TypeError, json.JSONDecodeError) as error:
            errors.append(f"Training label {row['id']}: invalid JSON: {error}")
            continue
        kind, allowed = target
        if kind == "object_detection":
            errors.append(
                f"Training label {row['id']}: object-detection labels must be "
                "represented by verified frame annotations, not clip-level labels."
            )
            labels = (
                [item for item in value if isinstance(item, str)]
                if isinstance(value, list)
                else [value] if isinstance(value, str) else []
            )
            valid = False
        elif kind == "multi_label":
            valid = (
                isinstance(value, list)
                and bool(value)
                and all(isinstance(item, str) and item in allowed for item in value)
                and len(value) == len(set(value))
            )
            labels = (
                [item for item in value if isinstance(item, str)]
                if isinstance(value, list)
                else []
            )
        else:
            valid = isinstance(value, str) and value in allowed
            labels = [value] if isinstance(value, str) else []
        if not valid:
            errors.append(
                f"Training label {row['id']}: value is outside its model target."
            )
        if any(
            _has_modifier_label(label)
            for label in labels
            if isinstance(label, str)
        ):
            errors.append(
                f"Training label {row['id']}: Main Tag modifiers cannot be training labels."
            )
    return label_count


def audit_database_connection(
    connection: sqlite3.Connection,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    integrity = [row[0] for row in connection.execute("PRAGMA integrity_check")]
    if integrity != ["ok"]:
        errors.append("SQLite integrity check failed.")
    foreign_key_violations = [
        tuple(row) for row in connection.execute("PRAGMA foreign_key_check")
    ]
    if foreign_key_violations:
        errors.append("SQLite foreign-key check found violations.")

    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    missing_tables = sorted(_REQUIRED_TABLES - tables)
    if missing_tables:
        errors.append(f"Required database tables are missing: {missing_tables}.")
        return {
            "valid": False,
            "read_only": True,
            "integrity_check": integrity,
            "foreign_key_violations": foreign_key_violations,
            "table_counts": {},
            "annotation_count": 0,
            "training_label_count": 0,
            "errors": errors,
            "warnings": warnings,
        }

    table_counts = {
        table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in sorted(_REQUIRED_TABLES)
    }
    taxonomies: dict[str, TaxonomyEngine] = {}
    for row in connection.execute(
        "SELECT version_id, taxonomy_json FROM taxonomy_versions"
    ):
        try:
            snapshot = json.loads(row["taxonomy_json"])
            taxonomies[row["version_id"]] = TaxonomyEngine(definitions=snapshot)
        except (TypeError, ValueError, KeyError, json.JSONDecodeError) as error:
            errors.append(
                f"Taxonomy version {row['version_id']}: invalid snapshot: {error}"
            )

    annotation_rows = connection.execute(
        """
        SELECT id, taxonomy_version_id, main_tags_json, sub_tags_json,
               modifier_metadata_json
        FROM clip_annotations ORDER BY id
        """
    )
    annotation_count = 0
    for annotation in annotation_rows:
        annotation_count += 1
        _check_annotation(annotation, taxonomies, errors, warnings)

    training_label_count = _check_training_labels(connection, errors)
    return {
        "valid": not errors,
        "read_only": True,
        "integrity_check": integrity,
        "foreign_key_violations": foreign_key_violations,
        "table_counts": table_counts,
        "annotation_count": annotation_count,
        "training_label_count": training_label_count,
        "errors": errors,
        "warnings": warnings,
    }


def audit_annotation_database(database_path: str | Path) -> dict[str, Any]:
    try:
        connection = _connect_read_only(database_path)
    except (OSError, sqlite3.Error, ValueError) as error:
        return {
            "valid": False,
            "read_only": True,
            "path": str(database_path),
            "errors": [str(error)],
        }
    try:
        report = audit_database_connection(connection)
        report["path"] = str(Path(database_path).expanduser().resolve())
        return report
    finally:
        connection.close()


class _ReadOnlyReferenceDatabase:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection

    def get_source_video(self, source_video_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT * FROM source_videos WHERE id = ?", (source_video_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def get_clip(self, clip_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT id, annotation_dataset_id, source_video_id, start_ms, end_ms
            FROM clips WHERE id = ?
            """,
            (clip_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def get_clip_workflow_state(self, clip_id: str) -> dict[str, Any] | None:
        table = self.connection.execute(
            """
            SELECT 1 FROM sqlite_master
            WHERE type = 'table' AND name = 'clip_workflow_states'
            """
        ).fetchone()
        if table is None:
            return None
        row = self.connection.execute(
            "SELECT status FROM clip_workflow_states WHERE clip_id = ?",
            (clip_id,),
        ).fetchone()
        return dict(row) if row is not None else None


def audit_managed_datasets(
    dataset_root: str | Path,
    connection: sqlite3.Connection,
) -> dict[str, Any]:
    root = Path(dataset_root).expanduser()
    if root.is_symlink():
        return {
            "valid": False,
            "root": str(root),
            "errors": ["Dataset root must not be a symbolic link."],
            "tasks": {},
        }
    if not root.is_dir():
        return {
            "valid": False,
            "root": str(root),
            "errors": [f"Dataset root does not exist or is not a directory: {root}"],
            "tasks": {},
        }

    quota = DatasetQuota(minimum_free_bytes=0)
    reference_database = _ReadOnlyReferenceDatabase(connection)
    tasks = {}
    for builder_type in (
        YoloActionEventDatasetBuilder,
        ActionGroupClassifierDatasetBuilder,
    ):
        builder = builder_type(root, quota, database=reference_database)
        task_root = root / builder.task_name
        if task_root.is_symlink():
            tasks[builder.task_name] = {
                "valid": False,
                "errors": ["Dataset task root must not be a symbolic link."],
                "versions": {},
            }
            continue
        try:
            versions = builder.list_versions()
        except (OSError, ValueError) as error:
            tasks[builder.task_name] = {
                "valid": False,
                "errors": [str(error)],
                "versions": {},
            }
            continue
        reports = {}
        for version in versions:
            try:
                reports[version] = builder.validate_version(version)
            except (
                OSError,
                sqlite3.Error,
                ValueError,
                KeyError,
                TypeError,
                json.JSONDecodeError,
            ) as error:
                reports[version] = {
                    "valid": False,
                    "errors": [str(error)],
                }
        cross_version = None
        if isinstance(builder, ActionGroupClassifierDatasetBuilder):
            try:
                cross_version = builder.validate_all_versions()
            except (
                OSError,
                sqlite3.Error,
                ValueError,
                KeyError,
                TypeError,
                json.JSONDecodeError,
            ) as error:
                cross_version = {"valid": False, "errors": [str(error)]}
        tasks[builder.task_name] = {
            "valid": (
                all(report.get("valid", False) for report in reports.values())
                and (cross_version is None or cross_version.get("valid", False))
            ),
            "status": "audited" if reports else "no_versions",
            "versions": reports,
        }
        if cross_version is not None:
            tasks[builder.task_name]["cross_version"] = cross_version
    return {
        "valid": all(task["valid"] for task in tasks.values()),
        "root": str(root.resolve()),
        "tasks": tasks,
        "errors": [],
    }


def _audit_external_yolo(path: str | Path) -> dict[str, Any]:
    report: dict[str, Any] = dict(audit_yolo_dataset(path))
    issue_keys = (
        "config_errors",
        "missing_annotations",
        "orphan_annotations",
        "malformed_annotations",
        "corrupt_images",
        "train_validation_duplicates",
    )
    report["valid"] = bool(
        report.get("status") == "audited"
        and not any(report.get(key) for key in issue_keys)
    )
    return report


def _audit_external_cnn(path: str | Path, model: str) -> dict[str, Any]:
    report: dict[str, Any] = dict(audit_cnn_dataset(path, model))
    empty_class_splits = report.get("empty_class_splits", {})
    issue_keys = (
        "missing_expected_classes",
        "unexpected_classes",
        "corrupt_images",
        "train_validation_duplicates",
        "issues",
    )
    report["valid"] = bool(
        report.get("status") == "audited"
        and not any(report.get(key) for key in issue_keys)
        and not any(empty_class_splits.values())
    )
    return report


def run_read_only_audit(
    database_path: str | Path,
    *,
    taxonomy_path: str | Path = TAXONOMY_PATH,
    dataset_root: str | Path | None = None,
    yolo_config: str | Path | None = None,
    asset_cnn_root: str | Path | None = None,
    action_cnn_root: str | Path | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "read_only": True,
        "taxonomy": audit_taxonomy(taxonomy_path),
    }
    try:
        connection = _connect_read_only(database_path)
    except (OSError, sqlite3.Error, ValueError) as error:
        report["database"] = {
            "valid": False,
            "read_only": True,
            "path": str(database_path),
            "errors": [str(error)],
        }
        connection = None
    if connection is not None:
        try:
            report["database"] = audit_database_connection(connection)
            if dataset_root is not None:
                report["managed_datasets"] = audit_managed_datasets(
                    dataset_root, connection
                )
        finally:
            connection.close()
    if yolo_config is not None:
        report["yolo_dataset"] = _audit_external_yolo(yolo_config)
    if asset_cnn_root is not None:
        report["asset_cnn_dataset"] = _audit_external_cnn(asset_cnn_root, "asset")
    if action_cnn_root is not None:
        report["action_cnn_dataset"] = _audit_external_cnn(action_cnn_root, "action")

    checked_reports = [
        value
        for key, value in report.items()
        if key != "read_only" and isinstance(value, dict) and "valid" in value
    ]
    report["valid"] = all(value["valid"] for value in checked_reports)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate explicitly selected Clip Labeler data without writing to it."
    )
    parser.add_argument("--database", required=True, help="SQLite database to inspect read-only.")
    parser.add_argument(
        "--taxonomy",
        default=str(TAXONOMY_PATH),
        help="Taxonomy JSON file; defaults to the package's canonical taxonomy.",
    )
    parser.add_argument(
        "--dataset-root",
        help="Managed dataset root to inspect; omitted roots are not scanned.",
    )
    parser.add_argument("--yolo-config", help="Explicit YOLO data.yaml to audit.")
    parser.add_argument("--asset-cnn-root", help="Explicit Asset CNN ImageFolder root.")
    parser.add_argument("--action-cnn-root", help="Explicit Action CNN ImageFolder root.")
    args = parser.parse_args(argv)
    report = run_read_only_audit(
        args.database,
        taxonomy_path=args.taxonomy,
        dataset_root=args.dataset_root,
        yolo_config=args.yolo_config,
        asset_cnn_root=args.asset_cnn_root,
        action_cnn_root=args.action_cnn_root,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
