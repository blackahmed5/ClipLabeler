from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any, Dict, Iterator, Optional


_MIGRATIONS = (
    (
        1,
        "annotation_and_training_datasets",
        (
            """
            CREATE TABLE taxonomy_versions (
                version_id TEXT PRIMARY KEY,
                taxonomy_id TEXT NOT NULL,
                version_name TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                taxonomy_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            CREATE TABLE annotation_datasets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'draft'
                    CHECK (status IN ('draft', 'active', 'archived')),
                taxonomy_version_id TEXT NOT NULL
                    REFERENCES taxonomy_versions(version_id) ON DELETE RESTRICT,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            CREATE TABLE source_videos (
                id TEXT PRIMARY KEY,
                annotation_dataset_id TEXT NOT NULL
                    REFERENCES annotation_datasets(id) ON DELETE RESTRICT,
                source_path TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (id, annotation_dataset_id),
                UNIQUE (annotation_dataset_id, source_path)
            )
            """,
            """
            CREATE TABLE clips (
                id TEXT PRIMARY KEY,
                annotation_dataset_id TEXT NOT NULL
                    REFERENCES annotation_datasets(id) ON DELETE RESTRICT,
                source_video_id TEXT NOT NULL,
                clip_path TEXT,
                start_ms INTEGER NOT NULL CHECK (start_ms >= 0),
                end_ms INTEGER NOT NULL CHECK (end_ms > start_ms),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (id, annotation_dataset_id),
                FOREIGN KEY (source_video_id, annotation_dataset_id)
                    REFERENCES source_videos(id, annotation_dataset_id) ON DELETE RESTRICT
            )
            """,
            """
            CREATE TABLE clip_annotations (
                id TEXT PRIMARY KEY,
                clip_id TEXT NOT NULL REFERENCES clips(id) ON DELETE RESTRICT,
                revision INTEGER NOT NULL CHECK (revision > 0),
                taxonomy_version_id TEXT NOT NULL
                    REFERENCES taxonomy_versions(version_id) ON DELETE RESTRICT,
                main_tags_json TEXT NOT NULL,
                sub_tags_json TEXT NOT NULL DEFAULT '[]',
                review_state TEXT NOT NULL DEFAULT 'draft'
                    CHECK (review_state IN ('draft', 'needs_review', 'confirmed')),
                raw_legacy_value TEXT,
                provenance TEXT NOT NULL DEFAULT 'manual',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (clip_id, revision)
            )
            """,
            """
            CREATE TABLE training_datasets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                model_type TEXT NOT NULL,
                annotation_dataset_id TEXT NOT NULL
                    REFERENCES annotation_datasets(id) ON DELETE RESTRICT,
                taxonomy_version_id TEXT NOT NULL
                    REFERENCES taxonomy_versions(version_id) ON DELETE RESTRICT,
                target_definition_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'draft'
                    CHECK (status IN ('draft', 'ready', 'archived')),
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
        ),
    ),
    (
        2,
        "training_labels_and_indexes",
        (
            """
            CREATE TABLE training_dataset_labels (
                id TEXT PRIMARY KEY,
                training_dataset_id TEXT NOT NULL
                    REFERENCES training_datasets(id) ON DELETE RESTRICT,
                clip_id TEXT NOT NULL REFERENCES clips(id) ON DELETE RESTRICT,
                split TEXT NOT NULL CHECK (split IN ('train', 'validation', 'test')),
                label_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (training_dataset_id, clip_id),
                UNIQUE (id, training_dataset_id)
            )
            """,
            """
            CREATE INDEX idx_annotation_datasets_status
                ON annotation_datasets(status)
            """,
            """
            CREATE INDEX idx_training_datasets_source
                ON training_datasets(annotation_dataset_id)
            """,
            """
            CREATE INDEX idx_clips_source
                ON clips(source_video_id, annotation_dataset_id)
            """,
            """
            CREATE INDEX idx_training_labels_split
                ON training_dataset_labels(training_dataset_id, split)
            """,
        ),
    ),
    (
        3,
        "provenance_feedback_and_export_versions",
        (
            """
            CREATE TABLE clip_versions (
                clip_id TEXT NOT NULL,
                revision INTEGER NOT NULL CHECK (revision > 0),
                source_video_id TEXT NOT NULL,
                annotation_dataset_id TEXT NOT NULL,
                start_ms INTEGER NOT NULL CHECK (start_ms >= 0),
                end_ms INTEGER NOT NULL CHECK (end_ms > start_ms),
                clip_path TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (clip_id, revision),
                FOREIGN KEY (clip_id, annotation_dataset_id)
                    REFERENCES clips(id, annotation_dataset_id) ON DELETE RESTRICT,
                FOREIGN KEY (source_video_id, annotation_dataset_id)
                    REFERENCES source_videos(id, annotation_dataset_id) ON DELETE RESTRICT
            )
            """,
            """
            INSERT INTO clip_versions(
                clip_id, revision, source_video_id, annotation_dataset_id,
                start_ms, end_ms, clip_path, created_at
            )
            SELECT id, 1, source_video_id, annotation_dataset_id,
                   start_ms, end_ms, clip_path, created_at
            FROM clips
            """,
            """
            CREATE TABLE model_target_versions (
                target_id TEXT NOT NULL,
                version TEXT NOT NULL,
                contract_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (target_id, version)
            )
            """,
            """
            CREATE TABLE model_suggestions (
                id TEXT PRIMARY KEY,
                annotation_dataset_id TEXT NOT NULL
                    REFERENCES annotation_datasets(id) ON DELETE RESTRICT,
                source_video_id TEXT NOT NULL,
                clip_id TEXT,
                model_id TEXT NOT NULL CHECK (model_id IN ('yolo', 'action')),
                task TEXT NOT NULL CHECK (task IN ('detection', 'action_group')),
                checkpoint_ref TEXT NOT NULL,
                checkpoint_sha256 TEXT,
                model_version TEXT NOT NULL,
                class_map_ref TEXT NOT NULL,
                class_map_sha256 TEXT NOT NULL,
                class_id INTEGER NOT NULL CHECK (class_id >= 0),
                predicted_label TEXT NOT NULL,
                confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
                timestamp_ms INTEGER NOT NULL CHECK (timestamp_ms >= 0),
                frame_width INTEGER,
                frame_height INTEGER,
                bbox_json TEXT,
                action_predictions_json TEXT NOT NULL DEFAULT '[]',
                crop_metadata_json TEXT NOT NULL DEFAULT '{}',
                inference_mode TEXT NOT NULL DEFAULT 'unknown'
                    CHECK (inference_mode IN (
                        'verified_contract', 'experimental_unvalidated',
                        'synthetic_fixture', 'unknown'
                    )),
                current_status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (current_status IN ('pending', 'accepted', 'rejected', 'corrected')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (source_video_id, annotation_dataset_id)
                    REFERENCES source_videos(id, annotation_dataset_id) ON DELETE RESTRICT,
                FOREIGN KEY (clip_id, annotation_dataset_id)
                    REFERENCES clips(id, annotation_dataset_id) ON DELETE RESTRICT
            )
            """,
            """
            CREATE TABLE model_suggestion_decisions (
                id TEXT PRIMARY KEY,
                suggestion_id TEXT NOT NULL
                    REFERENCES model_suggestions(id) ON DELETE RESTRICT,
                revision INTEGER NOT NULL CHECK (revision > 0),
                decision TEXT NOT NULL CHECK (decision IN ('accepted', 'rejected', 'corrected')),
                actor TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                final_label TEXT,
                final_bbox_json TEXT,
                frame_annotation_id TEXT
                    REFERENCES frame_annotations(id) ON DELETE RESTRICT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (suggestion_id, revision)
            )
            """,
            """
            CREATE TABLE frame_annotations (
                id TEXT PRIMARY KEY,
                annotation_dataset_id TEXT NOT NULL,
                source_video_id TEXT NOT NULL,
                clip_id TEXT,
                timestamp_ms INTEGER NOT NULL CHECK (timestamp_ms >= 0),
                frame_width INTEGER NOT NULL CHECK (frame_width > 0),
                frame_height INTEGER NOT NULL CHECK (frame_height > 0),
                class_id INTEGER NOT NULL CHECK (class_id >= 0),
                class_code TEXT NOT NULL,
                bbox_json TEXT NOT NULL,
                origin TEXT NOT NULL CHECK (
                    origin IN ('user_created', 'user_corrected', 'ai_accepted_by_user')
                ),
                review_status TEXT NOT NULL DEFAULT 'unverified'
                    CHECK (review_status IN ('unverified', 'reviewed', 'verified')),
                actor TEXT NOT NULL,
                source_suggestion_id TEXT
                    REFERENCES model_suggestions(id) ON DELETE RESTRICT,
                supersedes_id TEXT REFERENCES frame_annotations(id) ON DELETE RESTRICT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (source_video_id, annotation_dataset_id)
                    REFERENCES source_videos(id, annotation_dataset_id) ON DELETE RESTRICT,
                FOREIGN KEY (clip_id, annotation_dataset_id)
                    REFERENCES clips(id, annotation_dataset_id) ON DELETE RESTRICT
            )
            """,
            """
            CREATE TABLE training_dataset_versions (
                id TEXT PRIMARY KEY,
                training_dataset_id TEXT NOT NULL
                    REFERENCES training_datasets(id) ON DELETE RESTRICT,
                version_number INTEGER NOT NULL CHECK (version_number > 0),
                target_id TEXT NOT NULL,
                eligibility_json TEXT NOT NULL,
                manifest_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (training_dataset_id, version_number)
            )
            """,
            """
            CREATE TABLE training_examples (
                id TEXT PRIMARY KEY,
                version_id TEXT NOT NULL
                    REFERENCES training_dataset_versions(id) ON DELETE RESTRICT,
                source_video_id TEXT NOT NULL
                    REFERENCES source_videos(id) ON DELETE RESTRICT,
                frame_annotation_id TEXT
                    REFERENCES frame_annotations(id) ON DELETE RESTRICT,
                annotation_revision_id TEXT
                    REFERENCES clip_annotations(id) ON DELETE RESTRICT,
                split TEXT NOT NULL CHECK (split IN ('train', 'validation', 'test')),
                label_json TEXT NOT NULL,
                input_path TEXT NOT NULL,
                source_sha256 TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            CREATE TABLE video_exports (
                id TEXT PRIMARY KEY,
                clip_id TEXT NOT NULL REFERENCES clips(id) ON DELETE RESTRICT,
                clip_revision INTEGER NOT NULL,
                annotation_revision_id TEXT
                    REFERENCES clip_annotations(id) ON DELETE RESTRICT,
                source_sha256 TEXT NOT NULL,
                output_path TEXT NOT NULL,
                output_sha256 TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (clip_id, clip_revision)
                    REFERENCES clip_versions(clip_id, revision) ON DELETE RESTRICT
            )
            """,
            """
            CREATE TABLE dataset_exports (
                id TEXT PRIMARY KEY,
                version_id TEXT NOT NULL
                    REFERENCES training_dataset_versions(id) ON DELETE RESTRICT,
                output_path TEXT NOT NULL,
                manifest_sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            ALTER TABLE clip_annotations ADD COLUMN origin TEXT NOT NULL DEFAULT 'user_created'
                CHECK (origin IN ('user_created', 'user_corrected', 'ai_accepted_by_user'))
            """,
            """
            ALTER TABLE clip_annotations ADD COLUMN review_status TEXT NOT NULL DEFAULT 'unverified'
                CHECK (review_status IN ('unverified', 'reviewed', 'verified'))
            """,
            """
            ALTER TABLE clip_annotations ADD COLUMN created_by TEXT
            """,
            """
            ALTER TABLE clip_annotations ADD COLUMN source_suggestion_id TEXT
                REFERENCES model_suggestions(id) ON DELETE RESTRICT
            """,
            """
            ALTER TABLE clip_annotations ADD COLUMN supersedes_id TEXT
                REFERENCES clip_annotations(id) ON DELETE RESTRICT
            """,
            """
            ALTER TABLE training_datasets ADD COLUMN training_config_json TEXT NOT NULL
                DEFAULT '{"epochs":25}'
            """,
            """
            CREATE INDEX idx_clip_versions_latest ON clip_versions(clip_id, revision DESC)
            """,
            """
            CREATE INDEX idx_annotations_latest ON clip_annotations(clip_id, revision DESC)
            """,
            """
            CREATE INDEX idx_suggestions_pending
                ON model_suggestions(annotation_dataset_id, current_status, created_at)
            """,
            """
            CREATE INDEX idx_frame_annotations_source_time
                ON frame_annotations(source_video_id, timestamp_ms, created_at)
            """,
            """
            CREATE INDEX idx_training_examples_version
                ON training_examples(version_id, split)
            """,
        ),
    ),
    (
        4,
        "clip_review_workflow_state",
        (
            """
            CREATE TABLE clip_workflow_states (
                clip_id TEXT PRIMARY KEY
                    REFERENCES clips(id) ON DELETE RESTRICT,
                status TEXT NOT NULL
                    CHECK (status IN ('proposed', 'approved', 'rejected')),
                evidence_json TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
        ),
    ),
    (
        5,
        "ai_clip_proposal_provenance",
        (
            """
            CREATE TABLE proposal_generation_runs (
                id TEXT PRIMARY KEY,
                source_video_id TEXT NOT NULL
                    REFERENCES source_videos(id) ON DELETE RESTRICT,
                source_sha256 TEXT NOT NULL,
                model_id TEXT NOT NULL,
                checkpoint_ref TEXT NOT NULL,
                checkpoint_sha256 TEXT NOT NULL,
                model_version TEXT NOT NULL,
                class_mapping_json TEXT NOT NULL,
                sampling_config_json TEXT NOT NULL,
                sampling_config_sha256 TEXT NOT NULL,
                status TEXT NOT NULL CHECK (
                    status IN ('running', 'completed', 'cancelled', 'failed')
                ),
                candidate_count INTEGER NOT NULL DEFAULT 0 CHECK (candidate_count >= 0),
                error_message TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                completed_at TEXT
            )
            """,
            """
            CREATE INDEX idx_proposal_generation_duplicate_check
                ON proposal_generation_runs(
                    source_sha256, checkpoint_sha256,
                    sampling_config_sha256, status
                )
            """,
            """
            CREATE TABLE clip_proposal_provenance (
                clip_id TEXT PRIMARY KEY
                    REFERENCES clips(id) ON DELETE RESTRICT,
                generation_id TEXT NOT NULL
                    REFERENCES proposal_generation_runs(id) ON DELETE RESTRICT,
                candidate_id TEXT NOT NULL,
                parent_candidate_id TEXT,
                start_uncertainty_ms INTEGER NOT NULL
                    CHECK (start_uncertainty_ms >= 0),
                end_uncertainty_ms INTEGER NOT NULL
                    CHECK (end_uncertainty_ms >= 0),
                generation_status TEXT NOT NULL CHECK (
                    generation_status IN ('running', 'completed', 'cancelled', 'failed')
                ),
                provenance_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            CREATE INDEX idx_clip_proposal_generation
                ON clip_proposal_provenance(generation_id)
            """,
        ),
    ),
    (
        6,
        "annotation_modifier_migration_metadata",
        (
            """
            ALTER TABLE clip_annotations ADD COLUMN modifier_metadata_json TEXT NOT NULL
                DEFAULT '{}'
            """,
        ),
    ),
    (
        7,
        "action_frame_identity",
        (
            """
            ALTER TABLE frame_annotations ADD COLUMN frame_index INTEGER
                CHECK (frame_index IS NULL OR frame_index >= 0)
            """,
            """
            ALTER TABLE frame_annotations ADD COLUMN source_frame_sha256 TEXT
            """,
            """
            ALTER TABLE frame_annotations ADD COLUMN timestamp_method TEXT
            """,
        ),
    ),
    (
        8,
        "legacy_action_sample_reviews",
        (
            """
            CREATE TABLE legacy_action_sample_reviews (
                review_id TEXT PRIMARY KEY,
                dataset_root TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                image_sha256 TEXT CHECK (
                    image_sha256 IS NULL OR length(image_sha256) = 64
                ),
                split TEXT NOT NULL CHECK (split IN ('train', 'val')),
                class_name TEXT NOT NULL,
                class_id INTEGER CHECK (class_id IS NULL OR class_id >= 0),
                decision TEXT NOT NULL CHECK (
                    decision IN (
                        'needs_review',
                        'label_correct',
                        'label_incorrect',
                        'ambiguous',
                        'unusable_image'
                    )
                ),
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX idx_legacy_action_sample_reviews_latest
                ON legacy_action_sample_reviews(
                    dataset_root, relative_path, created_at, review_id
                )
            """,
        ),
    ),
    (
        9,
        "managed_action_sample_persistence",
        (
            """
            CREATE TABLE managed_action_samples (
                sample_id TEXT PRIMARY KEY,
                version TEXT NOT NULL,
                publication_group_id TEXT NOT NULL,
                source_video_id TEXT NOT NULL
                    REFERENCES source_videos(id) ON DELETE RESTRICT,
                clip_id TEXT NOT NULL REFERENCES clips(id) ON DELETE RESTRICT,
                annotation_revision_id TEXT NOT NULL
                    REFERENCES clip_annotations(id) ON DELETE RESTRICT,
                frame_annotation_id TEXT NOT NULL
                    REFERENCES frame_annotations(id) ON DELETE RESTRICT,
                split TEXT NOT NULL CHECK (split IN ('train', 'validation')),
                action_class TEXT NOT NULL,
                image_path TEXT NOT NULL,
                image_sha256 TEXT NOT NULL CHECK (length(image_sha256) = 64),
                provenance_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(version, frame_annotation_id)
            )
            """,
            """
            CREATE INDEX idx_managed_action_samples_source_split
                ON managed_action_samples(source_video_id, split)
            """,
        ),
    ),
)


class DatasetDatabase:
    """Transactional SQLite store; model-target labels never overwrite annotations."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection: Optional[sqlite3.Connection] = sqlite3.connect(
            str(self.db_path), isolation_level=None
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._migrate()

    @property
    def connection(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RuntimeError("Database is closed.")
        return self._connection

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self.connection
        connection.execute("BEGIN")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise

    def _migrate(self) -> None:
        connection = self.connection
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        applied = {
            row["version"]
            for row in connection.execute("SELECT version FROM schema_migrations")
        }
        for version, name, statements in _MIGRATIONS:
            if version in applied:
                continue
            connection.execute("BEGIN IMMEDIATE")
            try:
                for statement in statements:
                    connection.execute(statement)
                connection.execute(
                    "INSERT INTO schema_migrations(version, name) VALUES (?, ?)",
                    (version, name),
                )
                connection.execute(f"PRAGMA user_version = {version}")
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    def migrate(self) -> int:
        self._migrate()
        return int(self.connection.execute("PRAGMA user_version").fetchone()[0])

    def register_taxonomy_version(self, version_id: str, taxonomy_id: str,
                                  version_name: str, schema_version: str,
                                  taxonomy_json: Dict[str, Any]) -> None:
        if not all((version_id, taxonomy_id, version_name, schema_version)):
            raise ValueError("Taxonomy version identifiers are required.")
        payload = json.dumps(taxonomy_json, sort_keys=True, ensure_ascii=False)
        with self.transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM taxonomy_versions WHERE version_id = ?",
                (version_id,),
            ).fetchone()
            if existing is not None:
                if (
                    existing["taxonomy_id"] != taxonomy_id
                    or existing["version_name"] != version_name
                    or existing["schema_version"] != schema_version
                    or existing["taxonomy_json"] != payload
                ):
                    raise ValueError(
                        f"Taxonomy version {version_id!r} is immutable and already "
                        "contains a different snapshot."
                    )
                return
            connection.execute(
                """
                INSERT INTO taxonomy_versions (
                    version_id, taxonomy_id, version_name, schema_version, taxonomy_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (version_id, taxonomy_id, version_name, schema_version, payload),
            )

    def migrate_annotation_datasets(
        self, old_version_id: str, new_version_id: str
    ) -> int:
        if not old_version_id or not new_version_id or old_version_id == new_version_id:
            raise ValueError("Distinct old and new taxonomy version identifiers are required.")
        with self.transaction() as connection:
            old_version = connection.execute(
                "SELECT taxonomy_id FROM taxonomy_versions WHERE version_id = ?",
                (old_version_id,),
            ).fetchone()
            new_version = connection.execute(
                "SELECT taxonomy_id FROM taxonomy_versions WHERE version_id = ?",
                (new_version_id,),
            ).fetchone()
            if old_version is None or new_version is None:
                raise ValueError("Both taxonomy versions must be registered before migration.")
            if old_version["taxonomy_id"] != new_version["taxonomy_id"]:
                raise ValueError("Annotation Dataset migration cannot change taxonomy identity.")
            result = connection.execute(
                """
                UPDATE annotation_datasets
                SET taxonomy_version_id = ?, updated_at = CURRENT_TIMESTAMP
                WHERE taxonomy_version_id = ?
                """,
                (new_version_id, old_version_id),
            )
            return result.rowcount

    def get_taxonomy_version(self, version_id: str) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            "SELECT * FROM taxonomy_versions WHERE version_id = ?", (version_id,)
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["taxonomy_json"] = json.loads(result["taxonomy_json"])
        return result

    def create_annotation_dataset(self, dataset_id: str, name: str,
                                  taxonomy_version_id: str, *,
                                  description: str = "", metadata: Optional[Dict[str, Any]] = None,
                                  status: str = "draft") -> Dict[str, Any]:
        self._require_text(dataset_id, "dataset_id")
        self._require_text(name, "name")
        payload = json.dumps(metadata or {}, sort_keys=True)
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO annotation_datasets (
                    id, name, description, status, taxonomy_version_id, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (dataset_id, name, description, status, taxonomy_version_id, payload),
            )
        result = self.get_annotation_dataset(dataset_id)
        if result is None:
            raise RuntimeError(f"Annotation Dataset was not persisted: {dataset_id}")
        return result

    def get_annotation_dataset(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            "SELECT * FROM annotation_datasets WHERE id = ?", (dataset_id,)
        ).fetchone()
        return dict(row) if row else None

    def create_source_video(self, source_video_id: str, annotation_dataset_id: str,
                            source_path: str, *,
                            metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._require_text(source_video_id, "source_video_id")
        self._require_text(source_path, "source_path")
        payload = json.dumps(metadata or {}, sort_keys=True)
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO source_videos(id, annotation_dataset_id, source_path, metadata_json)
                VALUES (?, ?, ?, ?)
                """,
                (source_video_id, annotation_dataset_id, source_path, payload),
            )
        row = self.connection.execute(
            "SELECT * FROM source_videos WHERE id = ?", (source_video_id,)
        ).fetchone()
        return dict(row)

    def get_source_video(self, source_video_id: str) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            "SELECT * FROM source_videos WHERE id = ?", (source_video_id,)
        ).fetchone()
        return dict(row) if row else None

    def create_clip(self, clip_id: str, annotation_dataset_id: str, source_video_id: str,
                    start_ms: int, end_ms: int, *, clip_path: Optional[str] = None) -> Dict[str, Any]:
        self._require_text(clip_id, "clip_id")
        if isinstance(start_ms, bool) or isinstance(end_ms, bool) or start_ms < 0 or end_ms <= start_ms:
            raise ValueError("Clip interval must satisfy 0 <= start_ms < end_ms.")
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO clips(id, annotation_dataset_id, source_video_id, clip_path, start_ms, end_ms)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (clip_id, annotation_dataset_id, source_video_id, clip_path, start_ms, end_ms),
            )
            connection.execute(
                """
                INSERT INTO clip_versions(
                    clip_id, revision, source_video_id, annotation_dataset_id,
                    start_ms, end_ms, clip_path
                ) VALUES (?, 1, ?, ?, ?, ?, ?)
                """,
                (clip_id, source_video_id, annotation_dataset_id, start_ms, end_ms, clip_path),
            )
        result = self.get_clip(clip_id)
        if result is None:
            raise RuntimeError(f"Clip was not persisted: {clip_id}")
        return result

    def revise_clip(self, clip_id: str, start_ms: int, end_ms: int, *,
                    clip_path: Optional[str] = None,
                    metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if isinstance(start_ms, bool) or isinstance(end_ms, bool) or start_ms < 0 or end_ms <= start_ms:
            raise ValueError("Clip interval must satisfy 0 <= start_ms < end_ms.")
        with self.transaction() as connection:
            clip = connection.execute(
                "SELECT * FROM clips WHERE id = ?", (clip_id,)
            ).fetchone()
            if clip is None:
                raise ValueError(f"Unknown Clip: {clip_id}")
            latest = connection.execute(
                "SELECT revision, start_ms, end_ms, clip_path, metadata_json FROM clip_versions WHERE clip_id = ? ORDER BY revision DESC LIMIT 1",
                (clip_id,),
            ).fetchone()
            if latest is not None and int(latest["start_ms"]) == int(start_ms) and int(latest["end_ms"]) == int(end_ms):
                return self.get_clip(clip_id)
            revision = int((latest["revision"] if latest else 0)) + 1
            previous = connection.execute(
                "SELECT clip_path FROM clip_versions WHERE clip_id = ? AND revision = ?",
                (clip_id, revision - 1),
            ).fetchone()
            connection.execute(
                """
                INSERT INTO clip_versions(
                    clip_id, revision, source_video_id, annotation_dataset_id,
                    start_ms, end_ms, clip_path, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clip_id, revision, clip["source_video_id"], clip["annotation_dataset_id"],
                    start_ms, end_ms,
                    clip_path if clip_path is not None else (previous["clip_path"] if previous else None),
                    json.dumps(metadata or {}, sort_keys=True),
                ),
            )
        result = self.get_clip(clip_id)
        if result is None:
            raise RuntimeError(f"Clip revision was not persisted: {clip_id}")
        return result

    def list_clips(self, annotation_dataset_id: str) -> list[Dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT clips.id, clips.annotation_dataset_id, source_videos.id AS source_video_id,
                   source_videos.source_path, latest.revision AS clip_revision,
                   latest.start_ms, latest.end_ms, latest.clip_path,
                   latest.metadata_json AS clip_metadata_json,
                   workflow.status AS workflow_status,
                   workflow.evidence_json AS evidence_json,
                   proposal.provenance_json AS proposal_provenance_json,
                   proposal.generation_status AS proposal_generation_status,
                   proposal.start_uncertainty_ms AS proposal_start_uncertainty_ms,
                   proposal.end_uncertainty_ms AS proposal_end_uncertainty_ms
            FROM clips
            JOIN source_videos ON source_videos.id = clips.source_video_id
                               AND source_videos.annotation_dataset_id = clips.annotation_dataset_id
            JOIN clip_versions AS latest ON latest.clip_id = clips.id
              AND latest.revision = (
                  SELECT MAX(revision) FROM clip_versions WHERE clip_id = clips.id
              )
            LEFT JOIN clip_workflow_states AS workflow ON workflow.clip_id = clips.id
            LEFT JOIN clip_proposal_provenance AS proposal
              ON proposal.clip_id = clips.id
            WHERE clips.annotation_dataset_id = ?
            ORDER BY clips.created_at, clips.id
            """,
            (annotation_dataset_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def begin_proposal_generation(
        self,
        generation_id: str,
        source_video_id: str,
        source_sha256: str,
        model_id: str,
        checkpoint_ref: str,
        checkpoint_sha256: str,
        model_version: str,
        class_mapping: Dict[str, Any],
        sampling_config: Dict[str, Any],
        *,
        allow_regeneration: bool = False,
    ) -> Dict[str, Any]:
        for value, name in (
            (generation_id, "generation_id"),
            (source_video_id, "source_video_id"),
            (model_id, "model_id"),
            (checkpoint_ref, "checkpoint_ref"),
            (model_version, "model_version"),
        ):
            self._require_text(value, name)
        for digest, name in (
            (source_sha256, "source_sha256"),
            (checkpoint_sha256, "checkpoint_sha256"),
        ):
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest.")
        source = self.get_source_video(source_video_id)
        if source is None:
            raise ValueError(f"Unknown Source Video: {source_video_id}")
        class_mapping_json = json.dumps(
            class_mapping, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        sampling_config_json = json.dumps(
            sampling_config, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        sampling_config_sha256 = hashlib.sha256(
            sampling_config_json.encode("utf-8")
        ).hexdigest()
        with self.transaction() as connection:
            previous = connection.execute(
                """
                SELECT id, candidate_count, created_at, status
                FROM proposal_generation_runs
                WHERE source_sha256 = ? AND checkpoint_sha256 = ?
                  AND sampling_config_sha256 = ?
                  AND status IN ('running', 'completed')
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                (source_sha256, checkpoint_sha256, sampling_config_sha256),
            ).fetchone()
            if previous is not None and not allow_regeneration:
                return {
                    "duplicate": True,
                    "existing_generation_id": previous["id"],
                    "existing_candidate_count": int(previous["candidate_count"]),
                    "existing_status": previous["status"],
                    "sampling_config_sha256": sampling_config_sha256,
                }
            connection.execute(
                """
                INSERT INTO proposal_generation_runs(
                    id, source_video_id, source_sha256, model_id,
                    checkpoint_ref, checkpoint_sha256, model_version,
                    class_mapping_json, sampling_config_json,
                    sampling_config_sha256, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running')
                """,
                (
                    generation_id,
                    source_video_id,
                    source_sha256,
                    model_id,
                    checkpoint_ref,
                    checkpoint_sha256,
                    model_version,
                    class_mapping_json,
                    sampling_config_json,
                    sampling_config_sha256,
                ),
            )
        return {
            "duplicate": False,
            "generation_id": generation_id,
            "sampling_config_sha256": sampling_config_sha256,
        }

    def record_clip_proposal_provenance(
        self,
        clip_id: str,
        generation_id: str,
        candidate_id: str,
        parent_candidate_id: Optional[str],
        start_uncertainty_ms: int,
        end_uncertainty_ms: int,
        provenance: Dict[str, Any],
    ) -> None:
        self._require_text(clip_id, "clip_id")
        self._require_text(generation_id, "generation_id")
        self._require_text(candidate_id, "candidate_id")
        if start_uncertainty_ms < 0 or end_uncertainty_ms < 0:
            raise ValueError("Boundary uncertainty cannot be negative.")
        payload = json.dumps(provenance, sort_keys=True, ensure_ascii=False)
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO clip_proposal_provenance(
                    clip_id, generation_id, candidate_id, parent_candidate_id,
                    start_uncertainty_ms, end_uncertainty_ms,
                    generation_status, provenance_json
                ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?)
                """,
                (
                    clip_id,
                    generation_id,
                    candidate_id,
                    parent_candidate_id,
                    start_uncertainty_ms,
                    end_uncertainty_ms,
                    payload,
                ),
            )

    def create_generated_clip(
        self,
        clip_id: str,
        annotation_dataset_id: str,
        source_video_id: str,
        start_ms: int,
        end_ms: int,
        *,
        generation_id: str,
        candidate_id: str,
        parent_candidate_id: Optional[str],
        start_uncertainty_ms: int,
        end_uncertainty_ms: int,
        provenance: Dict[str, Any],
        workflow_evidence: Dict[str, Any],
    ) -> Dict[str, Any]:
        self._require_text(clip_id, "clip_id")
        self._require_text(generation_id, "generation_id")
        self._require_text(candidate_id, "candidate_id")
        if (
            isinstance(start_ms, bool)
            or isinstance(end_ms, bool)
            or start_ms < 0
            or end_ms <= start_ms
        ):
            raise ValueError("Clip interval must satisfy 0 <= start_ms < end_ms.")
        if start_uncertainty_ms < 0 or end_uncertainty_ms < 0:
            raise ValueError("Boundary uncertainty cannot be negative.")
        with self.transaction() as connection:
            generation = connection.execute(
                "SELECT source_video_id, status FROM proposal_generation_runs WHERE id = ?",
                (generation_id,),
            ).fetchone()
            if generation is None or generation["status"] != "running":
                raise ValueError(f"Proposal generation is not running: {generation_id}")
            if generation["source_video_id"] != source_video_id:
                raise ValueError("Generated Clip source does not match its proposal generation.")
            connection.execute(
                """
                INSERT INTO clips(
                    id, annotation_dataset_id, source_video_id, start_ms, end_ms
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (clip_id, annotation_dataset_id, source_video_id, start_ms, end_ms),
            )
            connection.execute(
                """
                INSERT INTO clip_versions(
                    clip_id, revision, source_video_id, annotation_dataset_id,
                    start_ms, end_ms
                ) VALUES (?, 1, ?, ?, ?, ?)
                """,
                (clip_id, source_video_id, annotation_dataset_id, start_ms, end_ms),
            )
            connection.execute(
                """
                INSERT INTO clip_workflow_states(clip_id, status, evidence_json)
                VALUES (?, 'proposed', ?)
                """,
                (
                    clip_id,
                    json.dumps(workflow_evidence, sort_keys=True, ensure_ascii=False),
                ),
            )
            connection.execute(
                """
                INSERT INTO clip_proposal_provenance(
                    clip_id, generation_id, candidate_id, parent_candidate_id,
                    start_uncertainty_ms, end_uncertainty_ms,
                    generation_status, provenance_json
                ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?)
                """,
                (
                    clip_id,
                    generation_id,
                    candidate_id,
                    parent_candidate_id,
                    start_uncertainty_ms,
                    end_uncertainty_ms,
                    json.dumps(provenance, sort_keys=True, ensure_ascii=False),
                ),
            )
        result = self.get_clip(clip_id)
        if result is None:
            raise RuntimeError(f"Generated Clip was not persisted: {clip_id}")
        return result

    def finish_proposal_generation(
        self,
        generation_id: str,
        status: str,
        candidate_count: int,
        *,
        error_message: Optional[str] = None,
    ) -> None:
        if status not in {"completed", "cancelled", "failed"}:
            raise ValueError(f"Unsupported proposal generation status: {status!r}")
        if candidate_count < 0:
            raise ValueError("candidate_count cannot be negative.")
        with self.transaction() as connection:
            result = connection.execute(
                """
                UPDATE proposal_generation_runs
                SET status = ?, candidate_count = ?, error_message = ?,
                    completed_at = CURRENT_TIMESTAMP
                WHERE id = ? AND status = 'running'
                """,
                (status, candidate_count, error_message, generation_id),
            )
            if result.rowcount != 1:
                raise ValueError(
                    f"Proposal generation is missing or no longer running: {generation_id}"
                )
            connection.execute(
                """
                UPDATE clip_proposal_provenance
                SET generation_status = ?
                WHERE generation_id = ?
                """,
                (status, generation_id),
            )
            proposals = connection.execute(
                """
                SELECT clip_id, provenance_json
                FROM clip_proposal_provenance WHERE generation_id = ?
                """,
                (generation_id,),
            ).fetchall()
            for proposal in proposals:
                provenance = json.loads(proposal["provenance_json"])
                provenance["generation_status"] = status
                connection.execute(
                    """
                    UPDATE clip_proposal_provenance
                    SET provenance_json = ? WHERE clip_id = ?
                    """,
                    (
                        json.dumps(provenance, sort_keys=True, ensure_ascii=False),
                        proposal["clip_id"],
                    ),
                )

    def get_clip_proposal_provenance(self, clip_id: str) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            "SELECT * FROM clip_proposal_provenance WHERE clip_id = ?", (clip_id,)
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["provenance"] = json.loads(result.pop("provenance_json"))
        return result

    def set_clip_workflow_status(
        self, clip_id: str, status: str, *, evidence: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if status not in {"proposed", "approved", "rejected"}:
            raise ValueError(f"Unsupported Clip workflow status: {status!r}")
        if self.get_clip(clip_id) is None:
            raise ValueError(f"Unknown Clip: {clip_id}")
        if evidence is None:
            current_state = self.get_clip_workflow_state(clip_id)
            evidence_json = json.dumps(
                current_state["evidence"] if current_state else {},
                sort_keys=True,
            )
        else:
            evidence_json = json.dumps(evidence, sort_keys=True)
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO clip_workflow_states(clip_id, status, evidence_json)
                VALUES (?, ?, ?)
                ON CONFLICT(clip_id) DO UPDATE SET
                    status = excluded.status,
                    evidence_json = excluded.evidence_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (clip_id, status, evidence_json),
            )
        result = self.get_clip_workflow_state(clip_id)
        if result is None:
            raise RuntimeError(f"Clip workflow status was not persisted: {clip_id}")
        return result

    def get_clip_workflow_state(self, clip_id: str) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            "SELECT * FROM clip_workflow_states WHERE clip_id = ?", (clip_id,)
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["evidence"] = json.loads(result.pop("evidence_json"))
        return result

    def create_annotation(self, annotation_id: str, clip_id: str, revision: int,
                          taxonomy_version_id: str, main_tags: list[dict[str, Any]],
                          sub_tags: Optional[list[dict[str, Any]]] = None, *,
                          review_state: str = "draft", raw_legacy_value: Optional[str] = None,
                          provenance: str = "manual", origin: str = "user_created",
                          review_status: str = "unverified",
                          created_by: Optional[str] = None,
                          source_suggestion_id: Optional[str] = None,
                          supersedes_id: Optional[str] = None,
                          modifier_metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not main_tags:
            raise ValueError("An annotation requires at least one Main Tag.")
        if len(main_tags) > 2:
            raise ValueError("An annotation may have at most two Main Tags.")
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO clip_annotations(
                    id, clip_id, revision, taxonomy_version_id, main_tags_json,
                    sub_tags_json, review_state, raw_legacy_value, provenance,
                    origin, review_status, created_by, source_suggestion_id, supersedes_id,
                    modifier_metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    annotation_id,
                    clip_id,
                    revision,
                    taxonomy_version_id,
                    json.dumps(main_tags, sort_keys=True),
                    json.dumps(sub_tags or [], sort_keys=True),
                    review_state,
                    raw_legacy_value,
                    provenance,
                    origin,
                    review_status,
                    created_by,
                    source_suggestion_id,
                    supersedes_id,
                    json.dumps(modifier_metadata or {}, sort_keys=True),
                ),
            )
        row = self.connection.execute(
            "SELECT * FROM clip_annotations WHERE id = ?", (annotation_id,)
        ).fetchone()
        return dict(row)

    def get_annotation(self, annotation_id: str) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            "SELECT * FROM clip_annotations WHERE id = ?", (annotation_id,)
        ).fetchone()
        return dict(row) if row else None

    def create_training_dataset(self, dataset_id: str, name: str, model_type: str,
                                annotation_dataset_id: str, taxonomy_version_id: str,
                                target_definition: Dict[str, Any], *,
                                metadata: Optional[Dict[str, Any]] = None,
                                status: str = "draft",
                                training_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._require_text(dataset_id, "dataset_id")
        self._require_text(model_type, "model_type")
        labels = target_definition.get("labels")
        if not isinstance(labels, list) or not labels or not all(
            isinstance(label, str) and label for label in labels
        ):
            raise ValueError("Training target definition requires a non-empty label list.")
        if len(set(labels)) != len(labels):
            raise ValueError("Training target definition contains duplicate labels.")
        definition = dict(target_definition)
        definition.setdefault("kind", "single_label")
        payload = json.dumps(metadata or {}, sort_keys=True)
        target_payload = json.dumps(definition, sort_keys=True)
        config = dict(training_config or {})
        config.setdefault("epochs", 25)
        if isinstance(config["epochs"], bool) or not isinstance(config["epochs"], int) or config["epochs"] < 1:
            raise ValueError("Training epochs must be a positive integer.")
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO training_datasets(
                    id, name, model_type, annotation_dataset_id, taxonomy_version_id,
                    target_definition_json, status, metadata_json, training_config_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id, name, model_type, annotation_dataset_id, taxonomy_version_id,
                    target_payload, status, payload, json.dumps(config, sort_keys=True),
                ),
            )
        result = self.get_training_dataset(dataset_id)
        if result is None:
            raise RuntimeError(f"Training Dataset was not persisted: {dataset_id}")
        return result

    def add_training_label(self, label_id: str, training_dataset_id: str, clip_id: str,
                          split: str, label: str | list[str]) -> Dict[str, Any]:
        dataset = self.get_training_dataset(training_dataset_id)
        if dataset is None:
            raise ValueError(f"Unknown Training Dataset: {training_dataset_id}")
        clip = self.get_clip(clip_id)
        if clip is None:
            raise ValueError(f"Unknown Clip: {clip_id}")
        if clip["annotation_dataset_id"] != dataset["annotation_dataset_id"]:
            raise ValueError("Training Clip must belong to the linked Annotation Dataset.")
        definition = json.loads(dataset["target_definition_json"])
        labels = definition["labels"]
        if definition.get("kind") == "multi_label":
            submitted = label if isinstance(label, list) else [label]
            if not submitted or any(value not in labels for value in submitted):
                raise ValueError("Training label contains an invalid model-specific value.")
            if len(set(submitted)) != len(submitted):
                raise ValueError("Training label contains duplicate values.")
            normalized: str | list[str] = submitted
        else:
            if not isinstance(label, str) or label not in labels:
                raise ValueError("Training label is not in this model's label map.")
            normalized = label
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO training_dataset_labels(
                    id, training_dataset_id, clip_id, split, label_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (label_id, training_dataset_id, clip_id, split, json.dumps(normalized)),
            )
        row = self.connection.execute(
            "SELECT * FROM training_dataset_labels WHERE id = ?", (label_id,)
        ).fetchone()
        return dict(row)

    def get_training_labels(self, training_dataset_id: str) -> list[Dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM training_dataset_labels WHERE training_dataset_id = ? ORDER BY id",
            (training_dataset_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_training_dataset(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            "SELECT * FROM training_datasets WHERE id = ?", (dataset_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_clip(self, clip_id: str) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            """
            SELECT clips.id, clips.annotation_dataset_id, clips.source_video_id,
                   source_videos.source_path AS source_path,
                   clips.created_at, latest.revision AS clip_revision,
                   latest.clip_path, latest.start_ms, latest.end_ms,
                   latest.metadata_json AS clip_metadata_json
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

    def capture_export_snapshot(self, clip_id: str) -> Dict[str, Any]:
        with self.transaction() as connection:
            clip = connection.execute(
                """
                SELECT clips.id, clips.annotation_dataset_id, clips.source_video_id,
                       source_videos.source_path AS source_path,
                       latest.revision AS clip_revision,
                       latest.start_ms, latest.end_ms,
                       latest.metadata_json AS clip_metadata_json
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
            if clip is None:
                raise ValueError(f"Unknown Clip: {clip_id}")
            clip_data = dict(clip)

            annotation_row = connection.execute(
                """
                SELECT * FROM clip_annotations
                WHERE clip_id = ?
                ORDER BY revision DESC LIMIT 1
                """,
                (clip_id,),
            ).fetchone()
            annotation = dict(annotation_row) if annotation_row else None

            source_row = connection.execute(
                "SELECT * FROM source_videos WHERE id = ?",
                (clip_data["source_video_id"],),
            ).fetchone()
            if source_row is None:
                raise RuntimeError("Clip source-video record is missing.")
            source = dict(source_row)

            dataset = connection.execute(
                "SELECT * FROM annotation_datasets WHERE id = ?",
                (clip_data["annotation_dataset_id"],),
            ).fetchone()
            if dataset is None:
                raise RuntimeError("Clip is not linked to an Annotation Dataset.")

        source_path = Path(source["source_path"]).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Video source does not exist: {source_path}")
        digest = hashlib.sha256()
        with source_path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        live_sha256 = digest.hexdigest()

        try:
            source_metadata = json.loads(source["metadata_json"])
        except (json.JSONDecodeError, TypeError) as exc:
            raise RuntimeError("Source video metadata is corrupt.") from exc
        imported_sha256 = source_metadata.get("sha256")
        if isinstance(imported_sha256, str) and imported_sha256 != live_sha256:
            raise ValueError(
                "Source video changed after import; refusing to export this Clip."
            )

        return {
            "clip": clip_data,
            "annotation": annotation,
            "dataset": dict(dataset),
            "source": source,
            "source_sha256": live_sha256,
        }

    def list_annotation_datasets(self) -> list[Dict[str, Any]]:
        return [
            dict(row) for row in self.connection.execute(
                "SELECT * FROM annotation_datasets ORDER BY created_at DESC"
            ).fetchall()
        ]

    def list_training_datasets(self) -> list[Dict[str, Any]]:
        return [
            dict(row) for row in self.connection.execute(
                "SELECT * FROM training_datasets ORDER BY created_at DESC"
            ).fetchall()
        ]

    def list_annotations(self, clip_id: str) -> list[Dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM clip_annotations WHERE clip_id = ? ORDER BY revision",
            (clip_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def latest_annotation(self, clip_id: str) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            "SELECT * FROM clip_annotations WHERE clip_id = ? ORDER BY revision DESC LIMIT 1",
            (clip_id,),
        ).fetchone()
        return dict(row) if row else None

    def add_legacy_action_sample_review(
        self,
        *,
        dataset_root: str,
        relative_path: str,
        image_sha256: str | None,
        split: str,
        class_name: str,
        class_id: int | None,
        decision: str,
        note: str = "",
    ) -> Dict[str, Any]:
        for value, name in (
            (dataset_root, "dataset_root"),
            (relative_path, "relative_path"),
            (split, "split"),
            (class_name, "class_name"),
            (decision, "decision"),
        ):
            self._require_text(value, name)
        if image_sha256 is not None and not isinstance(image_sha256, str):
            raise ValueError("image_sha256 must be text or None.")
        relative = PurePosixPath(relative_path)
        if (
            relative.is_absolute()
            or "\\" in relative_path
            or any(part in {"", ".", ".."} for part in relative.parts)
        ):
            raise ValueError("relative_path must be a normalized dataset-relative path.")
        if image_sha256 is not None and (
            len(image_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in image_sha256.lower()
            )
        ):
            raise ValueError("image_sha256 must be a 64-character hexadecimal digest.")
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'.")
        if class_id is not None and (
            isinstance(class_id, bool)
            or not isinstance(class_id, int)
            or class_id < 0
        ):
            raise ValueError("class_id must be a non-negative integer or None.")
        if decision not in {
            "needs_review",
            "label_correct",
            "label_incorrect",
            "ambiguous",
            "unusable_image",
        }:
            raise ValueError("Unsupported legacy Action review decision.")
        if not isinstance(note, str):
            raise ValueError("note must be text.")

        review = {
            "review_id": uuid.uuid4().hex,
            "dataset_root": dataset_root,
            "relative_path": relative.as_posix(),
            "image_sha256": image_sha256.lower() if image_sha256 else None,
            "split": split,
            "class_name": class_name,
            "class_id": class_id,
            "decision": decision,
            "note": note.strip(),
            "created_at": datetime.now(timezone.utc).isoformat(
                timespec="microseconds"
            ),
        }
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO legacy_action_sample_reviews(
                    review_id, dataset_root, relative_path, image_sha256,
                    split, class_name, class_id, decision, note, created_at
                ) VALUES (
                    :review_id, :dataset_root, :relative_path, :image_sha256,
                    :split, :class_name, :class_id, :decision, :note, :created_at
                )
                """,
                review,
            )
        return review

    def latest_legacy_action_sample_reviews(
        self, dataset_root: str
    ) -> Dict[str, Dict[str, Any]]:
        self._require_text(dataset_root, "dataset_root")
        rows = self.connection.execute(
            """
            SELECT review_id, dataset_root, relative_path, image_sha256,
                   split, class_name, class_id, decision, note, created_at
            FROM legacy_action_sample_reviews
            WHERE dataset_root = ?
            ORDER BY created_at, review_id
            """,
            (dataset_root,),
        ).fetchall()
        latest = {}
        for row in rows:
            latest[row["relative_path"]] = dict(row)
        return latest

    @staticmethod
    def _require_text(value: str, field_name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} is required.")

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> "DatasetDatabase":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
