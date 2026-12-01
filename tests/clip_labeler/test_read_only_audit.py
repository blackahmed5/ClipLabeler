import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from clip_labeler.dataset_builder import (
    DatasetQuota,
    YoloActionEventDatasetBuilder,
)
from clip_labeler.db import DatasetDatabase
from clip_labeler.model_targets import (
    ACTION_TARGET,
    YOLO_TARGET,
    get_model_target,
    training_dataset_kind,
)
from clip_labeler.read_only_audit import (
    audit_annotation_database,
    audit_managed_datasets,
)
from clip_labeler.taxonomy import TaxonomyEngine


class ReadOnlyAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.database_path = self.root / "annotations.sqlite3"
        self.database = DatasetDatabase(self.database_path)
        self.taxonomy = TaxonomyEngine()
        self.taxonomy_id = (
            f"{self.taxonomy.taxonomy_id}:v{self.taxonomy.taxonomy_version}"
        )
        self.database.register_taxonomy_version(
            self.taxonomy_id,
            self.taxonomy.taxonomy_id,
            "v1",
            self.taxonomy.schema_version,
            self.taxonomy.taxonomy_snapshot(),
        )
        self.database.create_annotation_dataset(
            "annotations-1",
            "Read-only audit fixture",
            self.taxonomy_id,
        )
        self.database.create_source_video(
            "source-1",
            "annotations-1",
            str(self.root / "source.mp4"),
            metadata={"sha256": "fixture"},
        )
        self.database.create_clip(
            "clip-1",
            "annotations-1",
            "source-1",
            0,
            1000,
        )

    def tearDown(self):
        self.database.close()
        self.temp_dir.cleanup()

    def _add_annotation_without_attributes(self):
        self.database.create_annotation(
            "annotation-1",
            "clip-1",
            1,
            self.taxonomy_id,
            [{"code": "blowjob", "attributes": []}],
            [],
        )

    def _create_registered_training_dataset(
        self,
        dataset_id="training-target",
        target_id="yolo_detection_v1",
        *,
        model_type=None,
        target_updates=None,
        metadata=None,
    ):
        target = get_model_target(target_id)
        contract = target.contract()
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO model_target_versions(
                    target_id, version, contract_json
                )
                VALUES (?, ?, ?)
                """,
                (
                    target.target_id,
                    target.version,
                    json.dumps(contract, sort_keys=True),
                ),
            )
        definition = {
            "target_id": target.target_id,
            "target_version": target.version,
            "labels": list(target.labels),
            "kind": training_dataset_kind(target),
            "input_contract": target.input_contract,
            "output_contract": target.output_contract,
        }
        definition.update(target_updates or {})
        return self.database.create_training_dataset(
            dataset_id,
            dataset_id,
            model_type or target.model_id,
            "annotations-1",
            self.taxonomy_id,
            definition,
            metadata=metadata
            if metadata is not None
            else {
                "target_id": target.target_id,
                "target_version": target.version,
            },
        )

    @staticmethod
    def _file_digest(path):
        with path.open("rb") as stream:
            return hashlib.sha256(stream.read()).hexdigest()

    def test_annotation_audit_accepts_no_attributes_and_does_not_write(self):
        self._add_annotation_without_attributes()
        self.database.close()
        before = self._file_digest(self.database_path)
        directory_before = {path.name for path in self.root.iterdir()}

        report = audit_annotation_database(self.database_path)

        self.assertTrue(report["valid"], report["errors"])
        self.assertTrue(report["read_only"])
        self.assertEqual(report["annotation_count"], 1)
        self.assertEqual(report["errors"], [])
        self.assertEqual(self._file_digest(self.database_path), before)
        self.assertEqual(
            {path.name for path in self.root.iterdir()},
            directory_before,
        )

    def test_training_modifier_values_are_rejected_by_audit(self):
        self._add_annotation_without_attributes()
        target = self._create_registered_training_dataset(
            "training-1",
            target_updates={"labels": list(YOLO_TARGET.labels) + ["not"]},
        )
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO training_dataset_labels(
                    id, training_dataset_id, clip_id, split, label_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                ("label-1", target["id"], "clip-1", "train", json.dumps("not")),
            )
        self.database.close()

        report = audit_annotation_database(self.database_path)

        self.assertFalse(report["valid"])
        self.assertTrue(
            any("modifiers cannot be model classes" in error for error in report["errors"])
        )
        self.assertTrue(
            any("cannot be training labels" in error for error in report["errors"])
        )

    def test_registered_yolo_and_action_targets_are_accepted(self):
        self._add_annotation_without_attributes()
        self._create_registered_training_dataset("training-yolo")
        action_dataset = self._create_registered_training_dataset(
            "training-action", "action_group_frame_v1"
        )
        self.database.add_training_label(
            "action-label",
            action_dataset["id"],
            "clip-1",
            "train",
            ACTION_TARGET.labels[0],
        )
        self.database.close()

        report = audit_annotation_database(self.database_path)

        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["errors"], [])

    def test_object_detection_rejects_clip_level_classification_labels(self):
        self._add_annotation_without_attributes()
        dataset = self._create_registered_training_dataset("training-yolo-label")
        self.database.add_training_label(
            "yolo-clip-label",
            dataset["id"],
            "clip-1",
            "train",
            YOLO_TARGET.labels[0],
        )
        self.database.close()

        report = audit_annotation_database(self.database_path)

        self.assertFalse(report["valid"])
        self.assertTrue(
            any(
                "object-detection labels must be represented by verified frame annotations"
                in error
                for error in report["errors"]
            )
        )

    def test_unknown_target_id_is_rejected(self):
        self._add_annotation_without_attributes()
        self._create_registered_training_dataset("training-unknown")
        dataset = self.database.get_training_dataset("training-unknown")
        target = json.loads(dataset["target_definition_json"])
        target["target_id"] = "unknown_target_v99"
        with self.database.transaction() as connection:
            connection.execute(
                "UPDATE training_datasets SET target_definition_json = ? WHERE id = ?",
                (json.dumps(target), "training-unknown"),
            )
        self.database.close()

        report = audit_annotation_database(self.database_path)

        self.assertFalse(report["valid"])
        self.assertTrue(any("Unknown Model Target" in error for error in report["errors"]))

    def test_unsupported_target_version_is_rejected(self):
        self._add_annotation_without_attributes()
        self._create_registered_training_dataset("training-version")
        dataset = self.database.get_training_dataset("training-version")
        target = json.loads(dataset["target_definition_json"])
        target["target_version"] = "2"
        with self.database.transaction() as connection:
            connection.execute(
                "UPDATE training_datasets SET target_definition_json = ? WHERE id = ?",
                (json.dumps(target), "training-version"),
            )
        self.database.close()

        report = audit_annotation_database(self.database_path)

        self.assertFalse(report["valid"])
        self.assertTrue(
            any("Unsupported Model Target version" in error for error in report["errors"])
        )

    def test_inconsistent_target_contract_fields_are_rejected(self):
        self._add_annotation_without_attributes()
        self._create_registered_training_dataset("training-invalid-contract")
        dataset = self.database.get_training_dataset("training-invalid-contract")
        target = json.loads(dataset["target_definition_json"])
        target["kind"] = "single_label"
        target["labels"][0], target["labels"][1] = (
            target["labels"][1],
            target["labels"][0],
        )
        target["input_contract"] = "wrong input"
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE training_datasets
                SET model_type = ?, target_definition_json = ?
                WHERE id = ?
                """,
                ("action", json.dumps(target), "training-invalid-contract"),
            )
        self.database.close()

        report = audit_annotation_database(self.database_path)

        self.assertFalse(report["valid"])
        self.assertTrue(any("target kind" in error for error in report["errors"]))
        self.assertTrue(any("model type" in error for error in report["errors"]))
        self.assertTrue(any("label order" in error for error in report["errors"]))
        self.assertTrue(any("input_contract" in error for error in report["errors"]))

    def test_malformed_target_definition_is_rejected(self):
        self._add_annotation_without_attributes()
        self._create_registered_training_dataset("training-malformed")
        self._create_registered_training_dataset("training-invalid-json")
        with self.database.transaction() as connection:
            connection.execute(
                "UPDATE training_datasets SET target_definition_json = ? WHERE id = ?",
                ("[]", "training-malformed"),
            )
            connection.execute(
                "UPDATE training_datasets SET target_definition_json = ? WHERE id = ?",
                ("{", "training-invalid-json"),
            )
        self.database.close()

        report = audit_annotation_database(self.database_path)

        self.assertFalse(report["valid"])
        self.assertTrue(
            any("target definition must be an object" in error for error in report["errors"])
        )
        self.assertTrue(
            any("invalid target JSON" in error for error in report["errors"])
        )

    def test_target_version_must_be_registered_with_matching_contract(self):
        self._add_annotation_without_attributes()
        self._create_registered_training_dataset("training-registry")
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE model_target_versions SET contract_json = ?
                WHERE target_id = ? AND version = ?
                """,
                ("{}", YOLO_TARGET.target_id, YOLO_TARGET.version),
            )
        self.database.close()

        report = audit_annotation_database(self.database_path)

        self.assertFalse(report["valid"])
        self.assertTrue(
            any("registered target contract differs" in error for error in report["errors"])
        )

    def test_target_version_must_exist_in_database_registry(self):
        self._add_annotation_without_attributes()
        self._create_registered_training_dataset("training-unregistered")
        with self.database.transaction() as connection:
            connection.execute(
                "DELETE FROM model_target_versions WHERE target_id = ? AND version = ?",
                (YOLO_TARGET.target_id, YOLO_TARGET.version),
            )
        self.database.close()

        report = audit_annotation_database(self.database_path)

        self.assertFalse(report["valid"])
        self.assertTrue(any("is not registered in this database" in error for error in report["errors"]))

    def test_target_metadata_must_match_registered_version(self):
        self._add_annotation_without_attributes()
        self._create_registered_training_dataset(
            "training-metadata",
            metadata={"target_id": YOLO_TARGET.target_id, "target_version": "2"},
        )
        self.database.close()

        report = audit_annotation_database(self.database_path)

        self.assertFalse(report["valid"])
        self.assertTrue(any("metadata version does not match" in error for error in report["errors"]))

    def test_managed_dataset_validation_is_read_only(self):
        self._add_annotation_without_attributes()
        builder = YoloActionEventDatasetBuilder(
            self.root / "managed",
            DatasetQuota(minimum_free_bytes=0),
        )
        version_root = builder.create_initial_version()
        manifest_path = version_root / "manifest.json"
        before = manifest_path.read_bytes()

        self.database.close()
        connection = sqlite3.connect(
            self.database_path.resolve().as_uri() + "?mode=ro",
            uri=True,
        )
        connection.row_factory = sqlite3.Row
        try:
            report = audit_managed_datasets(self.root / "managed", connection)
        finally:
            connection.close()

        self.assertTrue(report["valid"], json.dumps(report, indent=2))
        self.assertTrue(
            report["tasks"]["yolo_action_event"]["versions"]["v1"]["valid"]
        )
        self.assertEqual(manifest_path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
