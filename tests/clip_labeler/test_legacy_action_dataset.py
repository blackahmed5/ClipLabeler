from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from clip_labeler.support.model_registry import ACTION_CLASSES
from clip_labeler.action_training import ActionCNNTrainingService, ActionTrainingError
from clip_labeler.db import DatasetDatabase
from clip_labeler.legacy_action_dataset import LegacyActionDatasetAdapter


class LegacyActionDatasetAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "action_classifier_data"
        self.database = DatasetDatabase(
            Path(self.temporary.name) / "annotations.sqlite3"
        )

    def tearDown(self):
        self.database.close()
        self.temporary.cleanup()

    @staticmethod
    def _write_map(root: Path, mapping: dict | None = None) -> None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "action_class_map.json").write_text(
            json.dumps(ACTION_CLASSES if mapping is None else mapping),
            encoding="utf-8",
        )

    @staticmethod
    def _write_image(path: Path, color: tuple[int, int, int]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 12), color).save(path, format="JPEG")

    def _seed_complete_dataset(self) -> dict[str, bytes]:
        self._write_map(self.root)
        class_map_path = self.root / "action_class_map.json"
        snapshots = {
            class_map_path.relative_to(self.root).as_posix():
                class_map_path.read_bytes()
        }
        for split_index, split in enumerate(("train", "val")):
            for class_index, label in enumerate(ACTION_CLASSES):
                path = self.root / split / label / f"{label}-{split}.jpg"
                color = (
                    (class_index * 23 + split_index * 7) % 256,
                    (class_index * 41 + split_index * 11) % 256,
                    (class_index * 59 + split_index * 13) % 256,
                )
                self._write_image(path, color)
                snapshots[path.relative_to(self.root).as_posix()] = path.read_bytes()
        return snapshots

    def test_discovers_canonical_imagefolder_splits_without_modifying_files(self):
        original_files = self._seed_complete_dataset()

        report = LegacyActionDatasetAdapter(self.root).inspect()

        self.assertEqual(report.root_status, "ready")
        self.assertEqual(report.class_map_status, "valid")
        self.assertEqual(report.sample_count, 18)
        self.assertEqual(report.usable_count, 18)
        self.assertTrue(report.training_ready, report.issues)
        self.assertEqual(
            report.class_counts,
            {
                split: {label: 1 for label in ACTION_CLASSES}
                for split in ("train", "val")
            },
        )
        self.assertEqual(report.validation_leakage_groups, ())
        self.assertEqual(
            {sample.split for sample in report.samples}, {"train", "val"}
        )
        self.assertEqual(
            {
                sample.class_id
                for sample in report.samples
                if sample.class_id is not None
            },
            set(ACTION_CLASSES.values()),
        )
        self.assertEqual(
            {
                path.relative_to(self.root).as_posix(): path.read_bytes()
                for path in self.root.rglob("*")
                if path.is_file()
            },
            original_files,
        )

    def test_missing_root_is_reported_without_creating_it(self):
        report = LegacyActionDatasetAdapter(self.root).inspect()

        self.assertEqual(report.root_status, "missing")
        self.assertEqual(report.sample_count, 0)
        self.assertIn("missing_root", {issue.code for issue in report.issues})
        self.assertFalse(self.root.exists())

    def test_unreadable_root_is_not_reported_as_empty(self):
        self._write_map(self.root)
        with patch.object(
            Path, "iterdir", side_effect=PermissionError("access denied")
        ):
            report = LegacyActionDatasetAdapter(self.root).inspect()

        self.assertEqual(report.root_status, "unreadable")
        self.assertEqual(report.sample_count, 0)
        self.assertIn("unreadable_root", {issue.code for issue in report.issues})

    def test_invalid_images_unknown_classes_and_class_map_mismatch_are_reported(self):
        wrong_map = dict(ACTION_CLASSES)
        wrong_map["action_group_cumshot"] = 8
        self._write_map(self.root, wrong_map)
        known_label = next(iter(ACTION_CLASSES))
        invalid_path = self.root / "train" / known_label / "corrupt.jpg"
        invalid_path.parent.mkdir(parents=True, exist_ok=True)
        invalid_path.write_bytes(b"not an image")
        unknown_path = self.root / "train" / "unmapped_action" / "sample.jpg"
        self._write_image(unknown_path, (10, 20, 30))

        report = LegacyActionDatasetAdapter(self.root).inspect()

        self.assertEqual(report.class_map_status, "invalid")
        self.assertEqual(report.usable_count, 0)
        self.assertIn("unmapped_action", report.unknown_classes)
        issue_codes = {issue.code for issue in report.issues}
        self.assertIn("invalid_image", issue_codes)
        self.assertIn("unknown_class_directory", issue_codes)
        self.assertIn("class_map_mismatch", issue_codes)
        self.assertFalse(report.training_ready)
        invalid_sample = next(
            sample
            for sample in report.samples
            if sample.relative_path == "train/" + known_label + "/corrupt.jpg"
        )
        self.assertIsNotNone(invalid_sample.sha256)
        self.assertFalse(invalid_sample.usable)

    def test_exact_cross_split_duplicate_blocks_training(self):
        self._write_map(self.root)
        for split_index, split in enumerate(("train", "val")):
            for label_index, label in enumerate(ACTION_CLASSES):
                path = self.root / split / label / f"{label}.jpg"
                split_color = 0 if label_index == 0 else split_index * 40
                self._write_image(
                    path, (label_index * 19, 30 + split_color, 80)
                )
        duplicate_bytes = (self.root / "train" / next(iter(ACTION_CLASSES)) / (
            f"{next(iter(ACTION_CLASSES))}.jpg"
        )).read_bytes()
        val_duplicate = self.root / "val" / next(iter(ACTION_CLASSES)) / (
            f"{next(iter(ACTION_CLASSES))}.jpg"
        )
        val_duplicate.write_bytes(duplicate_bytes)

        report = LegacyActionDatasetAdapter(self.root).inspect()

        self.assertEqual(len(report.duplicate_groups), 1)
        self.assertEqual(len(report.validation_leakage_groups), 1)
        self.assertIn(
            "train_validation_duplicate",
            {issue.code for issue in report.issues},
        )
        self.assertFalse(report.training_ready)

    def test_audit_reports_image_metrics_and_near_duplicate_candidates_read_only(self):
        original_files = self._seed_complete_dataset()
        label = next(iter(ACTION_CLASSES))
        train_sample = self.root / "train" / label / f"{label}-train.jpg"
        validation_sample = self.root / "val" / label / f"{label}-val.jpg"

        report = LegacyActionDatasetAdapter(self.root).inspect()

        self.assertIn("near_duplicate_pairs", report.to_dict())
        self.assertTrue(
            any(
                pair.across_splits
                and {pair.first_path, pair.second_path}
                == {
                    train_sample.relative_to(self.root).as_posix(),
                    validation_sample.relative_to(self.root).as_posix(),
                }
                for pair in report.near_duplicate_pairs
            )
        )
        sample = next(
            item
            for item in report.samples
            if item.relative_path == train_sample.relative_to(self.root).as_posix()
        )
        self.assertEqual((sample.image_width, sample.image_height), (16, 12))
        self.assertTrue(
            {"very_low_resolution", "near_uniform"}.issubset(
                {finding.code for finding in sample.findings}
            )
        )
        self.assertEqual(report.class_distribution[next(iter(ACTION_CLASSES))]["total"], 2)
        self.assertEqual(report.split_distribution["train"], 9)
        self.assertIn("label_quality", report.readiness)
        self.assertIn("source-video", report.readiness["provenance_confidence"])
        self.assertEqual(
            {
                path.relative_to(self.root).as_posix(): path.read_bytes()
                for path in self.root.rglob("*")
                if path.is_file()
            },
            original_files,
        )

    def test_exact_duplicates_within_split_and_unusual_structure_are_reported(self):
        self._write_map(self.root)
        label = next(iter(ACTION_CLASSES))
        source = self.root / "train" / label / "source.jpg"
        self._write_image(source, (20, 40, 60))
        duplicate = self.root / "train" / label / "duplicate.jpg"
        duplicate.write_bytes(source.read_bytes())
        (self.root / "train" / "notes.txt").write_text("unexpected", encoding="utf-8")
        (self.root / "train" / label / "nested").mkdir()

        report = LegacyActionDatasetAdapter(self.root).inspect()

        issue_codes = {issue.code for issue in report.issues}
        self.assertIn("duplicate_image", issue_codes)
        self.assertIn("unexpected_class_entry", issue_codes)
        self.assertIn("nested_directory", issue_codes)
        self.assertEqual(len(report.duplicate_groups), 1)
        self.assertTrue(
            all(
                "exact_duplicate" in {finding.code for finding in sample.findings}
                for sample in report.samples
            )
        )

    def test_class_distribution_flags_imbalance_without_rebalancing(self):
        self._seed_complete_dataset()
        label = next(iter(ACTION_CLASSES))
        for index in range(4):
            self._write_image(
                self.root / "train" / label / f"additional-{index}.jpg",
                (index * 17 + 3, index * 23 + 5, index * 29 + 7),
            )
        original_paths = {
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
            if path.is_file()
        }

        report = LegacyActionDatasetAdapter(self.root).inspect()

        self.assertIn(
            "class_imbalance", {finding.code for finding in report.findings}
        )
        self.assertEqual(report.class_distribution[label]["total"], 6)
        self.assertEqual(
            {
                path.relative_to(self.root).as_posix()
                for path in self.root.rglob("*")
                if path.is_file()
            },
            original_paths,
        )

    def test_candidate_audit_accepts_legacy_imagefolder_without_managed_merge(self):
        self._seed_complete_dataset()
        dataset_root = self.root.parent
        service = ActionCNNTrainingService(
            self.database,
            dataset_root,
            {
                "action_group_classifier": {
                    "max_storage_bytes": 5 * 1024**3,
                    "max_samples": 1000,
                    "warning_threshold": 0.8,
                    "minimum_free_bytes": 0,
                }
            },
            candidate_root=dataset_root / "candidates",
        )

        report = service.validate_training_data(data_source="legacy")

        self.assertTrue(report["training_ready"], report["training_readiness_reasons"])
        self.assertEqual(report["data_source"], "legacy")
        self.assertEqual(report["sample_count"], 18)
        self.assertFalse(report["source_video_provenance_available"])
        self.assertIsNone(report["source_split_count"])
        self.assertTrue(
            all(
                item["train"] == 1 and item["validation"] == 1
                for item in report["class_counts"].values()
            )
        )
        staging_root = dataset_root / "unused-staging"
        train_root, validation_root = service._training_image_roots(
            "legacy",
            staging_root,
            list(report["legacy_report"].usable_samples),
        )
        self.assertEqual(train_root, self.root / "train")
        self.assertEqual(validation_root, self.root / "val")
        self.assertFalse(staging_root.exists())
        train, validation = service._load_imagefolder_datasets(
            train_root, validation_root, None
        )
        canonical_map = {name: index for name, index in ACTION_CLASSES.items()}
        self.assertEqual(train.class_to_idx, canonical_map)
        self.assertEqual(validation.class_to_idx, canonical_map)
        self.assertEqual(len(train), 9)
        self.assertEqual(len(validation), 9)
        self.assertFalse((dataset_root / "action_group_classifier").exists())
        self.assertFalse((dataset_root / "candidates").exists())

    def test_legacy_validation_leakage_blocks_candidate_before_training(self):
        self._seed_complete_dataset()
        first_label = next(iter(ACTION_CLASSES))
        train_image = self.root / "train" / first_label / f"{first_label}-train.jpg"
        validation_image = self.root / "val" / first_label / f"{first_label}-val.jpg"
        validation_image.write_bytes(train_image.read_bytes())
        original_files = {
            path.relative_to(self.root).as_posix(): path.read_bytes()
            for path in self.root.rglob("*")
            if path.is_file()
        }
        dataset_root = self.root.parent
        candidate_root = dataset_root / "candidates"
        service = ActionCNNTrainingService(
            self.database,
            dataset_root,
            {
                "action_group_classifier": {
                    "max_storage_bytes": 5 * 1024**3,
                    "max_samples": 1000,
                    "warning_threshold": 0.8,
                    "minimum_free_bytes": 0,
                }
            },
            candidate_root=candidate_root,
        )

        report = service.validate_training_data(data_source="legacy")

        self.assertFalse(report["training_ready"])
        self.assertIn(
            "validation",
            " ".join(report["training_readiness_reasons"]).casefold(),
        )
        with self.assertRaisesRegex(ActionTrainingError, "blocked"):
            service.train_candidate(data_source="legacy", epochs=1)
        self.assertFalse(candidate_root.exists())
        self.assertEqual(
            {
                path.relative_to(self.root).as_posix(): path.read_bytes()
                for path in self.root.rglob("*")
                if path.is_file()
            },
            original_files,
        )


if __name__ == "__main__":
    unittest.main()
