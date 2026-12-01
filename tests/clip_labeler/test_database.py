import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from clip_labeler.db import DatasetDatabase, _MIGRATIONS
from clip_labeler.runtime_paths import canonical_database_path
from clip_labeler.taxonomy import TaxonomyEngine


class DatasetDatabaseIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "clip-labeler.sqlite3"
        self.assertNotEqual(self.db_path.resolve(), canonical_database_path())
        self.db = DatasetDatabase(self.db_path)
        self.taxonomy = TaxonomyEngine()
        self.taxonomy_id = f"{self.taxonomy.taxonomy_id}:v{self.taxonomy.taxonomy_version}"
        self.db.register_taxonomy_version(
            self.taxonomy_id,
            self.taxonomy.taxonomy_id,
            f"v{self.taxonomy.taxonomy_version}",
            self.taxonomy.schema_version,
            self.taxonomy.taxonomy_snapshot(),
        )
        self.db.create_annotation_dataset(
            "annotations-1",
            "Integration fixture",
            self.taxonomy_id,
            description="Temporary integration data",
        )
        self.db.create_source_video(
            "source-video-1",
            "annotations-1",
            r"C:\temporary\source.mp4",
            metadata={"fixture": True},
        )
        self.db.create_clip(
            "clip-1",
            "annotations-1",
            "source-video-1",
            1250,
            4250,
            clip_path=r"C:\temporary\clip.webm",
        )
        self.db.create_annotation(
            "annotation-1",
            "clip-1",
            1,
            self.taxonomy_id,
            [{"code": "fuck_pussy", "attributes": ["orgasm"]}],
            [{"code": "bedroom", "only": False}],
            review_state="confirmed",
            raw_legacy_value="fuck_pussy_orgasm-bedroom",
            provenance="human_confirmed",
        )

    def tearDown(self):
        if self.db is not None:
            self.db.close()
        self.temp_dir.cleanup()

    def test_fresh_migrations_apply_and_are_idempotent(self):
        migration_rows = self.db.connection.execute(
            "SELECT version, name FROM schema_migrations ORDER BY version"
        ).fetchall()
        self.assertEqual(
            [row["version"] for row in migration_rows],
            list(range(1, 10)),
        )
        self.assertEqual(
            self.db.connection.execute("PRAGMA user_version").fetchone()[0], 9
        )
        self.assertTrue(
            self.db.connection.execute(
                """
                SELECT 1 FROM sqlite_master
                WHERE type = 'table' AND name = 'managed_action_samples'
                """
            ).fetchone()
        )
        indexes = {
            row["name"]
            for row in self.db.connection.execute(
                "PRAGMA index_list('managed_action_samples')"
            )
        }
        self.assertIn("idx_managed_action_samples_source_split", indexes)
        foreign_keys = {
            row["table"]
            for row in self.db.connection.execute(
                "PRAGMA foreign_key_list('managed_action_samples')"
            )
        }
        self.assertEqual(
            foreign_keys,
            {"source_videos", "clips", "clip_annotations", "frame_annotations"},
        )
        counts_before = {
            table: self.db.connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
            for table in (
                "clips",
                "clip_annotations",
                "managed_action_samples",
                "schema_migrations",
            )
        }
        self.assertEqual(self.db.migrate(), 9)
        self.assertEqual(
            self.db.connection.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0],
            9,
        )
        self.assertEqual(
            {
                table: self.db.connection.execute(
                    f"SELECT COUNT(*) FROM {table}"
                ).fetchone()[0]
                for table in counts_before
            },
            counts_before,
        )
        self.assertEqual(
            self.db.connection.execute("PRAGMA foreign_key_check").fetchall(), []
        )
        self.assertEqual(
            self.db.connection.execute("PRAGMA integrity_check").fetchone()[0], "ok"
        )
        self.assertEqual(
            self.db.latest_annotation("clip-1")["modifier_metadata_json"],
            "{}",
        )

    def test_database_fixture_never_uses_application_database_path(self):
        self.assertEqual(
            self.db_path.resolve(),
            (Path(self.temp_dir.name) / "clip-labeler.sqlite3").resolve(),
        )
        self.assertNotEqual(self.db.db_path, canonical_database_path())
        self.assertTrue(self.db_path.is_relative_to(Path(self.temp_dir.name)))

    def test_modifier_metadata_is_persisted_separately_from_content_tags(self):
        modifier_metadata = {
            "migration_version": 1,
            "status": "unresolved",
            "evidence": [{
                "modifier": "ignore",
                "original_value": {"code": "br_i", "only": False},
            }],
        }
        annotation = self.db.create_annotation(
            "annotation-with-modifier",
            "clip-1",
            2,
            self.taxonomy_id,
            [{
                "code": "fuck_pussy",
                "attributes": ["orgasm"],
                "modifier": "ignore",
            }],
            [{"code": "bedroom", "only": False}],
            modifier_metadata=modifier_metadata,
        )
        self.assertEqual(
            json.loads(annotation["main_tags_json"]),
            [{
                "code": "fuck_pussy",
                "attributes": ["orgasm"],
                "modifier": "ignore",
            }],
        )
        self.assertEqual(
            json.loads(annotation["modifier_metadata_json"]),
            modifier_metadata,
        )

    def test_taxonomy_snapshots_are_immutable_and_dataset_migration_preserves_history(self):
        old_snapshot = {"taxonomy_id": self.taxonomy.taxonomy_id, "taxonomy_version": 1}
        old_version = f"{self.taxonomy.taxonomy_id}:v1"
        self.db.register_taxonomy_version(
            old_version,
            self.taxonomy.taxonomy_id,
            "v1",
            "1.0",
            old_snapshot,
        )
        old_dataset = "legacy-annotations"
        self.db.create_annotation_dataset(old_dataset, "Legacy", old_version)
        self.db.create_source_video(
            "legacy-source", old_dataset, r"C:\temporary\legacy.mp4"
        )
        self.db.create_clip(old_dataset + "-clip", old_dataset, "legacy-source", 0, 1000)
        self.db.create_annotation(
            "legacy-orgasm",
            old_dataset + "-clip",
            1,
            old_version,
            [{"code": "orgasm", "attributes": []}],
            review_status="verified",
        )
        new_version = self.taxonomy_id
        self.assertEqual(
            self.db.migrate_annotation_datasets(old_version, new_version),
            1,
        )
        dataset = self.db.get_annotation_dataset(old_dataset)
        annotation = self.db.get_annotation("legacy-orgasm")
        self.assertEqual(dataset["taxonomy_version_id"], new_version)
        self.assertEqual(annotation["taxonomy_version_id"], old_version)
        self.assertEqual(
            json.loads(annotation["main_tags_json"]),
            [{"code": "orgasm", "attributes": []}],
        )
        with self.assertRaisesRegex(ValueError, "immutable"):
            self.db.register_taxonomy_version(
                new_version,
                self.taxonomy.taxonomy_id,
                "v2",
                self.taxonomy.schema_version,
                old_snapshot,
            )

    def test_v3_migration_preserves_existing_v2_clip_and_annotation_rows(self):
        legacy_path = Path(self.temp_dir.name) / "legacy-v2.sqlite3"
        connection = sqlite3.connect(legacy_path)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            CREATE TABLE schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        for version, name, statements in _MIGRATIONS[:2]:
            connection.execute("BEGIN IMMEDIATE")
            for statement in statements:
                connection.execute(statement)
            connection.execute(
                "INSERT INTO schema_migrations(version, name) VALUES (?, ?)",
                (version, name),
            )
            connection.commit()
        connection.execute(
            """
            INSERT INTO taxonomy_versions(
                version_id, taxonomy_id, version_name, schema_version, taxonomy_json
            ) VALUES ('legacy-taxonomy', 'legacy', 'v1', '1', '{}')
            """
        )
        connection.execute(
            """
            INSERT INTO annotation_datasets(id, name, taxonomy_version_id)
            VALUES ('legacy-annotations', 'Legacy', 'legacy-taxonomy')
            """
        )
        connection.execute(
            """
            INSERT INTO source_videos(id, annotation_dataset_id, source_path)
            VALUES ('legacy-source', 'legacy-annotations', 'legacy.mp4')
            """
        )
        connection.execute(
            """
            INSERT INTO clips(id, annotation_dataset_id, source_video_id, start_ms, end_ms)
            VALUES ('legacy-clip', 'legacy-annotations', 'legacy-source', 100, 900)
            """
        )
        connection.execute(
            """
            INSERT INTO clip_annotations(
                id, clip_id, revision, taxonomy_version_id, main_tags_json, review_state
            ) VALUES ('legacy-revision', 'legacy-clip', 1, 'legacy-taxonomy', '[]', 'confirmed')
            """
        )
        connection.commit()
        connection.close()

        with DatasetDatabase(legacy_path) as upgraded:
            clip = upgraded.get_clip("legacy-clip")
            self.assertEqual(
                (clip["clip_revision"], clip["start_ms"], clip["end_ms"]),
                (1, 100, 900),
            )
            annotation = upgraded.get_annotation("legacy-revision")
            self.assertEqual(annotation["origin"], "user_created")
            self.assertEqual(annotation["review_status"], "unverified")
            self.assertEqual(
                upgraded.connection.execute("PRAGMA user_version").fetchone()[0], 9
            )
            self.assertEqual(
                upgraded.connection.execute(
                    "SELECT COUNT(*) FROM clips WHERE id = 'legacy-clip'"
                ).fetchone()[0],
                1,
            )
            self.assertEqual(
                upgraded.connection.execute(
                    "SELECT COUNT(*) FROM clip_annotations "
                    "WHERE id = 'legacy-revision'"
                ).fetchone()[0],
                1,
            )
            self.assertTrue(
                upgraded.connection.execute(
                    """
                    SELECT 1 FROM sqlite_master
                    WHERE type = 'index'
                      AND name = 'idx_managed_action_samples_source_split'
                    """
                ).fetchone()
            )
            self.assertEqual(
                upgraded.connection.execute("PRAGMA foreign_key_check").fetchall(),
                [],
            )
            migration_count = upgraded.connection.execute(
                "SELECT COUNT(*) FROM schema_migrations"
            ).fetchone()[0]
            self.assertEqual(upgraded.migrate(), 9)
            self.assertEqual(
                upgraded.connection.execute(
                    "SELECT COUNT(*) FROM schema_migrations"
                ).fetchone()[0],
                migration_count,
            )

    def test_v3_upgrade_preserves_legacy_clip_without_review_history(self):
        clip = self.db.get_clip("clip-1")
        self.assertIsNotNone(clip)
        self.db.close()
        self.db = None

        with sqlite3.connect(self.db_path) as connection:
            connection.execute("DROP TABLE clip_proposal_provenance")
            connection.execute("DROP TABLE proposal_generation_runs")
            connection.execute("DROP TABLE clip_workflow_states")
            connection.execute("DELETE FROM schema_migrations WHERE version = 4")
            connection.execute("DELETE FROM schema_migrations WHERE version = 5")
            connection.execute("DELETE FROM schema_migrations WHERE version = 6")
            connection.execute("DELETE FROM schema_migrations WHERE version = 7")
            connection.execute("DROP TABLE legacy_action_sample_reviews")
            connection.execute("DELETE FROM schema_migrations WHERE version = 8")
            connection.execute("DROP TABLE managed_action_samples")
            connection.execute("DELETE FROM schema_migrations WHERE version = 9")
            connection.execute(
                "ALTER TABLE clip_annotations DROP COLUMN modifier_metadata_json"
            )
            connection.execute(
                "ALTER TABLE frame_annotations DROP COLUMN frame_index"
            )
            connection.execute(
                "ALTER TABLE frame_annotations DROP COLUMN source_frame_sha256"
            )
            connection.execute(
                "ALTER TABLE frame_annotations DROP COLUMN timestamp_method"
            )
            connection.execute("PRAGMA user_version = 3")
        connection.close()

        upgraded = DatasetDatabase(self.db_path)
        self.db = upgraded
        self.assertEqual(upgraded.get_clip("clip-1")["start_ms"], 1250)
        self.assertIsNone(upgraded.get_clip_workflow_state("clip-1"))
        row = next(
            clip for clip in upgraded.list_clips("annotations-1")
            if clip["id"] == "clip-1"
        )
        self.assertIsNone(row["workflow_status"])
        self.assertEqual(
            upgraded.connection.execute("PRAGMA user_version").fetchone()[0], 9
        )

    def test_clip_workflow_state_is_persisted_without_changing_annotations(self):
        annotation_before = self.db.latest_annotation("clip-1")
        status = self.db.set_clip_workflow_status(
            "clip-1", "proposed", evidence={"summary": "Manual boundary proposal"}
        )
        self.assertEqual(status["status"], "proposed")
        self.assertEqual(status["evidence"]["summary"], "Manual boundary proposal")
        approved = self.db.set_clip_workflow_status("clip-1", "approved")
        self.assertEqual(approved["evidence"]["summary"], "Manual boundary proposal")
        self.assertEqual(self.db.latest_annotation("clip-1"), annotation_before)
        with self.assertRaisesRegex(ValueError, "Unsupported Clip workflow status"):
            self.db.set_clip_workflow_status("clip-1", "pending")

    def test_legacy_action_reviews_are_append_only_and_separate(self):
        annotation_before = self.db.latest_annotation("clip-1")
        first = self.db.add_legacy_action_sample_review(
            dataset_root=r"C:\legacy\action_classifier_data",
            relative_path="train/unmapped/sample.jpg",
            image_sha256=None,
            split="train",
            class_name="unmapped",
            class_id=None,
            decision="needs_review",
        )
        second = self.db.add_legacy_action_sample_review(
            dataset_root=r"C:\legacy\action_classifier_data",
            relative_path="train/unmapped/sample.jpg",
            image_sha256=None,
            split="train",
            class_name="unmapped",
            class_id=None,
            decision="unusable_image",
            note="Unreadable source image",
        )
        self.assertNotEqual(first["review_id"], second["review_id"])
        self.assertEqual(
            self.db.latest_legacy_action_sample_reviews(
                r"C:\legacy\action_classifier_data"
            )["train/unmapped/sample.jpg"]["decision"],
            "unusable_image",
        )
        self.assertEqual(
            self.db.connection.execute(
                "SELECT COUNT(*) FROM legacy_action_sample_reviews"
            ).fetchone()[0],
            2,
        )
        self.assertEqual(
            self.db.connection.execute(            "SELECT COUNT(*) FROM training_dataset_labels").fetchone()[0],
            0,
        )
        self.assertEqual(self.db.latest_annotation("clip-1"), annotation_before)

        self.db.close()
        self.db = DatasetDatabase(self.db_path)
        persisted = self.db.latest_legacy_action_sample_reviews(
            r"C:\legacy\action_classifier_data"
        )["train/unmapped/sample.jpg"]
        self.assertEqual(persisted["decision"], "unusable_image")
        self.assertEqual(persisted["note"], "Unreadable source image")

    def test_legacy_action_review_rejects_non_relative_paths_and_unknown_decisions(self):
        with self.assertRaisesRegex(ValueError, "dataset-relative"):
            self.db.add_legacy_action_sample_review(
                dataset_root="legacy",
                relative_path="../outside.jpg",
                image_sha256=None,
                split="train",
                class_name="class",
                class_id=0,
                decision="needs_review",
            )
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            self.db.add_legacy_action_sample_review(
                dataset_root="legacy",
                relative_path="train/class/image.jpg",
                image_sha256=None,
                split="train",
                class_name="class",
                class_id=0,
                decision="edit_label",
            )

    def test_persistence_relationships_and_training_isolation_survive_reopen(self):
        before = self.db.get_annotation("annotation-1")
        for dataset_id, model_type, labels in (
            ("training-yolo", "yolo", ["action_event", "person"]),
            ("training-action", "action_group", ["cumshot", "clothing"]),
        ):
            self.db.create_training_dataset(
                dataset_id,
                dataset_id,
                model_type,
                "annotations-1",
                self.taxonomy_id,
                {"kind": "single_label", "labels": labels},
            )
        self.db.add_training_label(
            "training-label-1", "training-yolo", "clip-1", "train", "action_event"
        )
        self.db.add_training_label(
            "training-label-2", "training-action", "clip-1", "validation", "clothing"
        )
        self.assertEqual(self.db.get_annotation("annotation-1"), before)

        self.db.close()
        self.db = None
        reopened = DatasetDatabase(self.db_path)
        self.db = reopened

        dataset = reopened.get_annotation_dataset("annotations-1")
        self.assertEqual(dataset["taxonomy_version_id"], self.taxonomy_id)
        self.assertIsNotNone(reopened.get_taxonomy_version(self.taxonomy_id))
        self.assertEqual(reopened.get_source_video("source-video-1")["source_path"], r"C:\temporary\source.mp4")
        clip = reopened.get_clip("clip-1")
        self.assertEqual(clip["source_video_id"], "source-video-1")
        self.assertEqual(clip["source_path"], r"C:\temporary\source.mp4")
        self.assertEqual((clip["start_ms"], clip["end_ms"]), (1250, 4250))
        self.assertEqual(json.loads(reopened.get_annotation("annotation-1")["main_tags_json"]),
                         [{"attributes": ["orgasm"], "code": "fuck_pussy"}])
        self.assertEqual(len(reopened.list_training_datasets()), 2)
        self.assertEqual(len(reopened.get_training_labels("training-yolo")), 1)

    def test_invalid_operation_rolls_back_prior_writes_in_transaction(self):
        with self.assertRaises(sqlite3.IntegrityError):
            with self.db.transaction() as connection:
                connection.execute(
                    """
                    INSERT INTO source_videos(id, annotation_dataset_id, source_path)
                    VALUES (?, ?, ?)
                    """,
                    ("source-rollback", "annotations-1", r"C:\temporary\rollback.mp4"),
                )
                connection.execute(
                    """
                    INSERT INTO clips(id, annotation_dataset_id, source_video_id, start_ms, end_ms)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    ("clip-invalid", "annotations-1", "missing-source-video", 0, 1000),
                )
        self.assertIsNone(self.db.get_source_video("source-rollback"))
        self.assertIsNone(self.db.get_clip("clip-invalid"))

    def test_dataset_link_and_model_label_validation_are_enforced(self):
        original_annotation = self.db.get_annotation("annotation-1")
        self.db.create_training_dataset(
            "training-valid",
            "Action model",
            "action_group",
            "annotations-1",
            self.taxonomy_id,
            {"kind": "single_label", "labels": ["clothing", "cumshot"]},
        )
        with self.assertRaisesRegex(ValueError, "label map"):
            self.db.add_training_label(
                "invalid-label", "training-valid", "clip-1", "train", "not-a-model-label"
            )
        self.assertEqual(self.db.get_annotation("annotation-1"), original_annotation)

        self.db.create_annotation_dataset(
            "annotations-2", "Other set", self.taxonomy_id
        )
        self.db.create_source_video(
            "source-video-2", "annotations-2", r"C:\temporary\other.mp4"
        )
        self.db.create_clip("clip-2", "annotations-2", "source-video-2", 0, 1000)
        with self.assertRaisesRegex(ValueError, "belong to the linked"):
            self.db.add_training_label(
                "wrong-source", "training-valid", "clip-2", "train", "clothing"
            )

    def test_invalid_training_label_cardinality_is_rejected(self):
        self.db.create_training_dataset(
            "training-multi",
            "Fine-grained tags",
            "main_tags",
            "annotations-1",
            self.taxonomy_id,
            {"kind": "multi_label", "labels": ["fuck_pussy", "slap_ass"]},
        )
        with self.assertRaisesRegex(ValueError, "invalid model-specific"):
            self.db.add_training_label(
                "multi-invalid",
                "training-multi",
                "clip-1",
                "train",
                ["fuck_pussy", "invented-tag"],
            )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.db.add_training_label(
                "multi-duplicate",
                "training-multi",
                "clip-1",
                "train",
                ["fuck_pussy", "fuck_pussy"],
            )


if __name__ == "__main__":
    unittest.main()
