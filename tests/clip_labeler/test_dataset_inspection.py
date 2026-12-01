import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from clip_labeler.support.model_registry import ACTION_CLASSES, YOLO_CLASSES
from clip_labeler.action_dataset import ActionSampleCollectionService
from clip_labeler.db import DatasetDatabase
from clip_labeler.dataset_inspection import (
    ACTION_POOL_CAP_BYTES,
    YOLO_POOL_CAP_BYTES,
    ActionGroupInspectionService,
    DatasetLifecycle,
    DatasetSchema,
    InspectionStatus,
    YoloActionEventInspectionService,
    _hash_if_available,
    _is_over_pool_cap,
)
from clip_labeler.media import sha256_file
from clip_labeler.model_targets import YOLO_TARGET
from clip_labeler.taxonomy import TaxonomyEngine


class SyntheticMedia:
    @staticmethod
    def frame(frame_index):
        image = Image.new("RGB", (64, 64), "black")
        draw = ImageDraw.Draw(image)
        for row in range(8):
            for column in range(8):
                enabled = (
                    row % 2 == 0
                    if frame_index == 0
                    else column % 2 == 0
                    if frame_index == 1
                    else (row + column) % 2 == 0
                )
                if enabled:
                    draw.rectangle(
                        (column * 8, row * 8, column * 8 + 7, row * 8 + 7),
                        fill="white",
                    )
        return image

    def extract_frame(self, _source_path, timestamp_ms, output_path, *, source_metadata=None):
        del source_metadata
        frame_index, decoded_timestamp = {
            500: (0, 500),
            1200: (1, 1200),
            2400: (2, 2400),
        }[timestamp_ms]
        self.frame(frame_index).save(output_path, format="JPEG", quality=95)
        return {
            "frame_index": frame_index,
            "timestamp_ms": decoded_timestamp,
            "frame_sha256": sha256_file(output_path),
            "timestamp_method": "synthetic_pts",
            "width": 64,
            "height": 64,
            "output_path": str(output_path),
        }


class DatasetInspectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2]
        )
        self.root = Path(self.temporary.name)
        self.database = None

    def tearDown(self):
        if self.database is not None:
            self.database.close()
        self.temporary.cleanup()

    @staticmethod
    def _write_json(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _write_active_yolo(self, version="v1", *, split="train", source_sha=None):
        version_root = self.root / "shared" / "yolo_action_event" / version
        image_relative = f"images/{'val' if split == 'validation' else 'train'}/frame-{version}.jpg"
        label_relative = f"labels/{'val' if split == 'validation' else 'train'}/frame-{version}.txt"
        image_path = version_root / image_relative
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (20, 20), (30, 60, 90)).save(image_path, format="JPEG")
        label_path = version_root / label_relative
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("7 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        source_sha = source_sha or hashlib.sha256(version.encode()).hexdigest()
        frame_id = f"frame-annotation-{version}"
        manifest = {
            "schema_version": 1,
            "dataset_schema_version": 1,
            "task": "yolo_action_event",
            "version": version,
            "state": "validated",
            "annotation_dataset_id": f"project-{version}",
            "target": YOLO_TARGET.contract(),
            "sources": [
                {
                    "source_video_id": f"source-{version}",
                    "source_path": f"C:/synthetic/{version}.mp4",
                    "sha256": source_sha,
                }
            ],
            "examples": [
                {
                    "source_video_id": f"source-{version}",
                    "source_sha256": source_sha,
                    "timestamp_ms": 500,
                    "split": split,
                    "image_path": image_relative,
                    "label_path": label_relative,
                    "image_sha256": sha256_file(image_path),
                    "labels": [
                        {
                            "class_id": 7,
                            "class_code": "action_event",
                            "bbox_xyxy": [5, 5, 15, 15],
                            "frame_annotation_id": frame_id,
                            "origin": "user_created",
                            "review_status": "verified",
                            "source_suggestion_id": None,
                        }
                    ],
                    "frame_index": 1,
                    "decoded_timestamp_ms": 500,
                    "timestamp_method": "synthetic_pts",
                }
            ],
        }
        data_yaml = version_root / "data.yaml"
        data_yaml.write_text(
            "path: .\ntrain: images/train\nval: images/val\nnc: 32\nnames:\n"
            + "".join(
                f"  {index}: {json.dumps(name)}\n"
                for index, name in YOLO_CLASSES.items()
            ),
            encoding="utf-8",
        )
        self._write_json(version_root / "manifest.json", manifest)
        return version_root, frame_id

    def _create_yolo_provenance_database(self, path, frame_id):
        connection = sqlite3.connect(path)
        connection.executescript(
            """
            CREATE TABLE clips(id TEXT, annotation_dataset_id TEXT);
            CREATE TABLE frame_annotations(
                id TEXT, class_id INTEGER, class_code TEXT, bbox_json TEXT,
                frame_width INTEGER, frame_height INTEGER, timestamp_ms INTEGER,
                frame_index INTEGER, origin TEXT, review_status TEXT,
                source_suggestion_id TEXT, clip_id TEXT, source_video_id TEXT
            );
            INSERT INTO clips VALUES ('clip-v1', 'project-v1');
            """
        )
        connection.execute(
            """
            INSERT INTO frame_annotations VALUES (
                ?, 7, 'action_event', '[5, 5, 15, 15]', 20, 20, 500, 1,
                'user_created', 'verified', NULL, 'clip-v1', 'source-v1'
            )
            """,
            (frame_id,),
        )
        connection.commit()
        connection.close()

    def _write_generic_yolo(self):
        version_root = self.root / "shared" / "yolo_action_event" / "v1"
        sample_id = "generic-sample"
        sample_root = version_root / "samples" / sample_id
        sample_root.mkdir(parents=True, exist_ok=True)
        image_path = sample_root / "crop.jpg"
        image_path.write_bytes(b"not an image")
        sample = {
            "sample_id": sample_id,
            "files": {
                "image": {"path": "crop.jpg", "size_bytes": image_path.stat().st_size,
                          "sha256": sha256_file(image_path)},
                "labels": {"path": "labels.txt", "size_bytes": 0, "sha256": "0" * 64},
            },
            "metadata": {
                "split": "train",
                "frame_width": 20,
                "frame_height": 20,
                "main_tags": [{"code": "not-a-box-source"}],
                "labels": [
                    {
                        "class_id": 32,
                        "class_code": "not_a_class",
                        "bbox_xyxy": [0, 0, 40, 40],
                        "frame_annotation_id": "stored-detection",
                    }
                ],
            },
        }
        self._write_json(sample_root / "sample.json", sample)
        orphan_root = version_root / "samples" / "orphan"
        orphan_root.mkdir(parents=True)
        (orphan_root / "orphan.jpg").write_bytes(b"orphan")
        (orphan_root / "labels.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        manifest = {
            "manifest_schema_version": 1,
            "task": "yolo_action_event",
            "version": "v1",
            "target_contract": YOLO_TARGET.contract(),
            "class_map": {str(index): name for index, name in YOLO_CLASSES.items()},
            "samples": [sample],
        }
        self._write_json(version_root / "manifest.json", manifest)
        return version_root

    def _create_action_database_and_dataset(self, dataset_root):
        database_path = self.root / "annotations.sqlite3"
        database = DatasetDatabase(database_path)
        self.database = database
        taxonomy = TaxonomyEngine()
        taxonomy_version = (
            f"{taxonomy.taxonomy_id}:v{taxonomy.taxonomy_version}"
        )
        database.register_taxonomy_version(
            taxonomy_version,
            taxonomy.taxonomy_id,
            f"v{taxonomy.taxonomy_version}",
            taxonomy.schema_version,
            taxonomy.taxonomy_snapshot(),
        )
        database.create_annotation_dataset(
            "dataset", "Synthetic inspection dataset", taxonomy_version
        )
        source_path = self.root / "synthetic-source.mp4"
        source_path.write_bytes(b"synthetic-video-placeholder")
        source_sha = sha256_file(source_path)
        database.create_source_video(
            "source",
            "dataset",
            str(source_path),
            metadata={"sha256": source_sha, "duration_ms": 4000},
        )
        database.create_clip("clip", "dataset", "source", 0, 3000)
        database.create_annotation(
            "verified-label",
            "clip",
            1,
            taxonomy_version,
            [{"code": "fuck_pussy", "attributes": []}],
            [],
            review_state="confirmed",
            origin="ai_accepted_by_user",
            review_status="verified",
        )
        media = SyntheticMedia()
        for frame_index, timestamp_ms in enumerate((500, 1200, 2400)):
            expected_path = self.root / f"frame-{frame_index}.jpg"
            media.frame(frame_index).save(expected_path, format="JPEG", quality=95)
            database.connection.execute(
                """
                INSERT INTO frame_annotations(
                    id, annotation_dataset_id, source_video_id, clip_id,
                    timestamp_ms, frame_width, frame_height, class_id, class_code,
                    bbox_json, origin, review_status, actor, frame_index,
                    source_frame_sha256, timestamp_method
                ) VALUES (?, 'dataset', 'source', 'clip', ?, 64, 64, 7,
                          'action_event', '[0, 0, 64, 64]',
                          'ai_accepted_by_user', 'verified', 'reviewer', ?,
                          ?, 'synthetic_pts')
                """,
                (
                    f"frame-{frame_index}",
                    timestamp_ms,
                    frame_index,
                    sha256_file(expected_path),
                ),
            )
        database.connection.commit()
        quotas = {
            "action_group_classifier": {
                "max_storage_bytes": 5 * 1024**3,
                "max_samples": 3,
                "warning_threshold": 0.8,
                "minimum_free_bytes": 0,
            }
        }
        collector = ActionSampleCollectionService(
            database, media, dataset_root, quotas
        )
        result = collector.collect_clip("clip")
        self.assertEqual(result["status"], "collected")
        self.assertEqual(result["sample_count"], 3)
        return database, database_path, collector

    def test_active_exporter_uses_stored_boxes_and_optional_db_provenance(self):
        version_root, frame_id = self._write_active_yolo()
        database_path = self.root / "provenance.sqlite3"
        self._create_yolo_provenance_database(database_path, frame_id)
        before = database_path.read_bytes()

        report = YoloActionEventInspectionService(
            self.root / "shared", database_path
        ).inspect()
        version = report.versions[0]

        self.assertEqual(version.schema, DatasetSchema.YOLO_EXPORTER)
        self.assertEqual(version.status, InspectionStatus.VALID)
        self.assertEqual(version.class_distribution["action_event"], 1)
        self.assertEqual(version.split_distribution["train"], 1)
        self.assertEqual(version.split_distribution["validation"], 0)
        self.assertEqual(version.samples[0].bbox_count, 1)
        self.assertEqual(
            version.samples[0].provenance.frame_annotation_ids,
            (frame_id,),
        )
        self.assertEqual(
            version.samples[0].provenance.annotation_dataset_id,
            "project-v1",
        )
        self.assertEqual(database_path.read_bytes(), before)
        self.assertTrue((version_root / "manifest.json").is_file())

        without_database = YoloActionEventInspectionService(
            self.root / "shared"
        ).inspect()
        self.assertEqual(
            without_database.versions[0].samples[0].provenance.availability,
            "partial",
        )

    def test_generic_yolo_sidecar_orphans_and_invalid_data_are_reported(self):
        self._write_generic_yolo()
        report = YoloActionEventInspectionService(
            self.root / "shared"
        ).inspect()
        version = report.versions[0]
        codes = {issue.code for issue in version.issues}

        self.assertEqual(version.schema, DatasetSchema.GENERIC_YOLO)
        self.assertEqual(version.lifecycle, DatasetLifecycle.LEGACY_UNKNOWN)
        self.assertEqual(version.status, InspectionStatus.INVALID)
        self.assertEqual(version.samples[0].bbox_count, 0)
        self.assertIn("invalid_class_id", codes)
        self.assertIn("invalid_manifest_box", codes)
        self.assertIn("corrupt_image", codes)
        self.assertIn("missing_label", codes)
        self.assertIn("orphan_image", codes)
        self.assertIn("orphan_label", codes)
        self.assertEqual(version.class_distribution["action_event"], 0)

    def test_generic_yolo_uses_only_the_stored_box_not_main_tags(self):
        version_root = self.root / "shared" / "yolo_action_event" / "v1"
        sample_id = "stored-box-sample"
        sample_root = version_root / "samples" / sample_id
        sample_root.mkdir(parents=True)
        image_path = sample_root / "image.jpg"
        Image.new("RGB", (20, 20), (10, 20, 30)).save(image_path, format="JPEG")
        labels_path = sample_root / "labels.txt"
        labels_path.write_text("7 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        sample = {
            "sample_id": sample_id,
            "files": {
                "image": {
                    "path": "image.jpg",
                    "size_bytes": image_path.stat().st_size,
                    "sha256": sha256_file(image_path),
                },
                "labels": {
                    "path": "labels.txt",
                    "size_bytes": labels_path.stat().st_size,
                    "sha256": sha256_file(labels_path),
                },
            },
            "metadata": {
                "split": "validation",
                "frame_width": 20,
                "frame_height": 20,
                "main_tags": [{"code": "unrelated_main_tag"}],
                "labels": [
                    {
                        "class_id": 7,
                        "class_code": "action_event",
                        "bbox_xyxy": [5, 5, 15, 15],
                        "frame_annotation_id": "stored-detection",
                    }
                ],
            },
        }
        self._write_json(sample_root / "sample.json", sample)
        self._write_json(
            version_root / "manifest.json",
            {
                "manifest_schema_version": 1,
                "task": "yolo_action_event",
                "version": "v1",
                "target_contract": YOLO_TARGET.contract(),
                "class_map": {str(index): name for index, name in YOLO_CLASSES.items()},
                "samples": [sample],
            },
        )

        version = YoloActionEventInspectionService(
            self.root / "shared"
        ).inspect().versions[0]

        self.assertEqual(version.schema, DatasetSchema.GENERIC_YOLO)
        self.assertEqual(version.status, InspectionStatus.LEGACY_UNKNOWN)
        self.assertEqual(version.samples[0].class_ids, (7,))
        self.assertEqual(version.samples[0].bbox_count, 1)
        self.assertEqual(version.split_distribution["validation"], 1)
        self.assertEqual(version.class_distribution["action_event"], 1)

    def test_generic_yolo_detects_malformed_rows_invalid_classes_and_boxes(self):
        version_root = self.root / "shared" / "yolo_action_event" / "v1"
        sample_id = "invalid-label-rows"
        sample_root = version_root / "samples" / sample_id
        sample_root.mkdir(parents=True)
        image_path = sample_root / "image.jpg"
        Image.new("RGB", (20, 20), (10, 20, 30)).save(image_path, format="JPEG")
        labels_path = sample_root / "labels.txt"
        labels_path.write_text(
            "malformed row\n32 0.5 0.5 0.5 0.5\n7 1.2 0.5 0.5 0.5\n",
            encoding="utf-8",
        )
        sample = {
            "sample_id": sample_id,
            "files": {
                "image": {
                    "path": "image.jpg",
                    "size_bytes": image_path.stat().st_size,
                    "sha256": sha256_file(image_path),
                },
                "labels": {
                    "path": "labels.txt",
                    "size_bytes": labels_path.stat().st_size,
                    "sha256": sha256_file(labels_path),
                },
            },
            "metadata": {
                "split": "train",
                "frame_width": 20,
                "frame_height": 20,
                "labels": [],
            },
        }
        self._write_json(sample_root / "sample.json", sample)
        self._write_json(
            version_root / "manifest.json",
            {
                "manifest_schema_version": 1,
                "task": "yolo_action_event",
                "version": "v1",
                "target_contract": YOLO_TARGET.contract(),
                "class_map": {str(index): name for index, name in YOLO_CLASSES.items()},
                "samples": [sample],
            },
        )

        version = YoloActionEventInspectionService(
            self.root / "shared"
        ).inspect().versions[0]
        codes = {issue.code for issue in version.issues}

        self.assertIn("malformed_label", codes)
        self.assertIn("invalid_class_id", codes)
        self.assertIn("invalid_box", codes)

    def test_unsupported_schema_and_missing_configured_root_are_explicit(self):
        version_root = self.root / "shared" / "yolo_action_event" / "v1"
        version_root.mkdir(parents=True)
        self._write_json(version_root / "manifest.json", {"version": "v1"})
        report = YoloActionEventInspectionService(
            self.root / "shared"
        ).inspect()
        self.assertEqual(
            report.versions[0].status,
            InspectionStatus.UNSUPPORTED_SCHEMA,
        )
        missing = YoloActionEventInspectionService(
            self.root / "missing"
        ).inspect()
        self.assertEqual(missing.status, InspectionStatus.MISSING_ROOT)
        self.assertEqual(missing.errors[0].code, "missing_root")
        self.assertEqual(missing.errors[0].path, str((self.root / "missing").resolve()))
        self.assertIsNone(missing.total_bytes)
        self.assertIsNone(missing.sample_count)

    def test_existing_configured_root_with_missing_managed_pool_is_distinct(self):
        configured_root = self.root / "existing-root"
        configured_root.mkdir()

        report = YoloActionEventInspectionService(configured_root).inspect()

        expected_pool = configured_root / "yolo_action_event"
        self.assertEqual(report.status, InspectionStatus.MISSING_POOL)
        self.assertEqual(report.configured_root, str(configured_root.resolve()))
        self.assertEqual(report.pool_root, str(expected_pool.resolve()))
        self.assertEqual(report.errors[0].code, "missing_pool")
        self.assertEqual(report.errors[0].path, str(expected_pool.resolve()))
        self.assertIsNone(report.total_bytes)
        self.assertIsNone(report.version_count)
        self.assertIsNone(report.sample_count)
        self.assertIsNone(report.image_count)

    def test_existing_empty_managed_pool_is_distinct_from_missing_pool(self):
        configured_root = self.root / "existing-root"
        pool_root = configured_root / "yolo_action_event"
        pool_root.mkdir(parents=True)

        report = YoloActionEventInspectionService(configured_root).inspect()

        self.assertEqual(report.status, InspectionStatus.VALID)
        self.assertEqual(report.configured_root, str(configured_root.resolve()))
        self.assertEqual(report.pool_root, str(pool_root.resolve()))
        self.assertEqual(report.total_bytes, 0)
        self.assertEqual(report.version_count, 0)
        self.assertEqual(report.sample_count, 0)
        self.assertEqual(report.image_count, 0)
        self.assertEqual(report.errors, ())

    def test_unreadable_configured_root_is_a_read_failure(self):
        configured_root = self.root / "unreadable-root"
        configured_root.mkdir()
        original_scandir = os.scandir

        def deny_configured_root(path):
            if Path(path).resolve() == configured_root.resolve():
                raise PermissionError("synthetic access denied")
            return original_scandir(path)

        with patch(
            "clip_labeler.dataset_inspection.os.scandir",
            side_effect=deny_configured_root,
        ):
            report = YoloActionEventInspectionService(configured_root).inspect()

        self.assertEqual(report.status, InspectionStatus.READ_FAILURE)
        self.assertEqual(
            report.errors[0].code, "configured_root_read_failure"
        )
        self.assertEqual(
            report.errors[0].path, str(configured_root.resolve())
        )
        self.assertIn("synthetic access denied", report.errors[0].message)
        self.assertIsNone(report.total_bytes)
        self.assertIsNone(report.version_count)
        self.assertIsNone(report.sample_count)

    def test_legacy_named_roots_are_not_imported_or_modified_by_inspection(self):
        root = self.root / "legacy-datasets"
        yolo_image = root / "yolo_data" / "dataset" / "images" / "train" / "frame.jpg"
        yolo_label = root / "yolo_data" / "dataset" / "labels" / "train" / "frame.txt"
        action_image = (
            root / "action_classifier_data" / "train"
            / "action_group_oral" / "crop.jpg"
        )
        self._write_json(
            root / "yolo_data" / "placeholder.json",
            {"legacy": True},
        )
        yolo_image.parent.mkdir(parents=True, exist_ok=True)
        yolo_image.write_bytes(b"legacy yolo image")
        yolo_label.parent.mkdir(parents=True, exist_ok=True)
        yolo_label.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        action_image.parent.mkdir(parents=True, exist_ok=True)
        action_image.write_bytes(b"legacy action crop")
        before = {
            path.relative_to(root).as_posix(): (
                path.is_dir(),
                path.stat().st_size if path.is_file() else None,
                path.read_bytes() if path.is_file() else None,
            )
            for path in root.rglob("*")
            if not path.is_symlink()
        }

        yolo = YoloActionEventInspectionService(root).inspect()
        action = ActionGroupInspectionService(root).inspect()

        after = {
            path.relative_to(root).as_posix(): (
                path.is_dir(),
                path.stat().st_size if path.is_file() else None,
                path.read_bytes() if path.is_file() else None,
            )
            for path in root.rglob("*")
            if not path.is_symlink()
        }
        self.assertEqual(yolo.status, InspectionStatus.MISSING_POOL)
        self.assertEqual(action.status, InspectionStatus.MISSING_POOL)
        self.assertIsNone(yolo.total_bytes)
        self.assertIsNone(action.total_bytes)
        self.assertFalse((root / "yolo_action_event").exists())
        self.assertFalse((root / "action_group_classifier").exists())
        self.assertEqual(after, before)

    def test_shared_pool_counts_versions_but_not_project_exports(self):
        self._write_active_yolo("v1", split="train")
        self._write_active_yolo("v2", split="validation")
        export = self.root / "shared" / "project-exports" / "ordinary.webm"
        export.parent.mkdir(parents=True)
        export.write_bytes(b"project export outside the shared pool")

        yolo = YoloActionEventInspectionService(
            self.root / "shared"
        ).inspect()
        self.assertEqual(yolo.version_count, 2)
        self.assertEqual(yolo.sample_count, 2)
        self.assertEqual(
            yolo.total_bytes,
            sum(path.stat().st_size for path in (self.root / "shared" / "yolo_action_event").rglob("*") if path.is_file()),
        )
        self.assertEqual(
            yolo.total_bytes + export.stat().st_size,
            sum(
                path.stat().st_size
                for path in (self.root / "shared").rglob("*")
                if path.is_file()
            ),
        )
        self.assertEqual(yolo.cap_bytes, YOLO_POOL_CAP_BYTES)
        self.assertEqual(ACTION_POOL_CAP_BYTES, YOLO_POOL_CAP_BYTES)
        self.assertFalse(_is_over_pool_cap(YOLO_POOL_CAP_BYTES, YOLO_POOL_CAP_BYTES))
        self.assertTrue(_is_over_pool_cap(YOLO_POOL_CAP_BYTES + 1, YOLO_POOL_CAP_BYTES))

    def test_yolo_and_action_accounting_are_separate_pools(self):
        shared_root = self.root / "shared"
        yolo_root = shared_root / "yolo_action_event"
        action_root = shared_root / "action_group_classifier"
        yolo_root.mkdir(parents=True)
        action_root.mkdir(parents=True)
        (yolo_root / "unversioned.bin").write_bytes(b"yolo-only")
        (action_root / "unversioned.bin").write_bytes(b"action-crops-only-data")

        yolo = YoloActionEventInspectionService(shared_root).inspect()
        action = ActionGroupInspectionService(shared_root).inspect()

        self.assertEqual(yolo.total_bytes, len(b"yolo-only"))
        self.assertEqual(action.total_bytes, len(b"action-crops-only-data"))
        self.assertEqual(yolo.cap_bytes, YOLO_POOL_CAP_BYTES)
        self.assertEqual(action.cap_bytes, ACTION_POOL_CAP_BYTES)
        self.assertEqual(yolo.status, InspectionStatus.VALID)
        self.assertEqual(action.status, InspectionStatus.VALID)

    def test_action_inspector_reports_current_then_stale_without_writes(self):
        dataset_root = self.root / "shared"
        database, database_path, _ = self._create_action_database_and_dataset(
            dataset_root
        )
        task_root = dataset_root / "action_group_classifier"
        before_files = {
            path.relative_to(task_root).as_posix(): path.read_bytes()
            for path in task_root.rglob("*")
            if path.is_file()
        }
        database_before = database_path.read_bytes()
        report = ActionGroupInspectionService(
            dataset_root, database_path
        ).inspect()
        sample = report.versions[0].samples[0]

        self.assertEqual(report.versions[0].schema, DatasetSchema.ACTION_CROPS)
        self.assertEqual(report.versions[0].status, InspectionStatus.VALID)
        self.assertEqual(report.versions[0].image_count, 3)
        self.assertEqual(len(report.versions[0].class_distribution), 9)
        self.assertEqual(sum(report.versions[0].class_distribution.values()), 3)
        self.assertEqual(sample.eligibility, "current_eligible")
        self.assertEqual(sample.label_kind, "approved_training_label")
        self.assertEqual(sample.provenance.annotation_dataset_id, "dataset")
        self.assertEqual(sample.provenance.clip_revision, 1)
        self.assertEqual(
            set(sample.provenance.frame_annotation_ids),
            {"frame-0", "frame-1", "frame-2"},
        )
        self.assertEqual(
            {
                path.relative_to(task_root).as_posix(): path.read_bytes()
                for path in task_root.rglob("*")
                if path.is_file()
            },
            before_files,
        )
        self.assertEqual(database_path.read_bytes(), database_before)

        database.revise_clip("clip", 0, 3500)
        stale = ActionGroupInspectionService(
            dataset_root, database_path
        ).inspect()
        self.assertEqual(stale.versions[0].status, InspectionStatus.STALE)
        self.assertTrue(
            all(item.eligibility == "stale" for item in stale.versions[0].samples)
        )
        self.assertTrue(
            all(
                item.label_kind == "human_feedback_or_correction"
                for item in stale.versions[0].samples
            )
        )

    def test_action_missing_sidecar_corrupt_crop_and_hash_mismatch(self):
        database, database_path, _ = self._create_action_database_and_dataset(
            self.root / "shared"
        )
        version_root = self.root / "shared" / "action_group_classifier" / "v1"
        manifest = json.loads((version_root / "manifest.json").read_text(encoding="utf-8"))
        record = manifest["samples"][0]
        sample_root = version_root / "samples" / record["sample_id"]
        (sample_root / "sample.json").unlink()
        image_path = sample_root / record["files"]["image"]["path"]
        image_path.write_bytes(b"corrupt crop")

        report = ActionGroupInspectionService(
            self.root / "shared", database_path
        ).inspect()
        codes = {issue.code for issue in report.versions[0].issues}
        self.assertIn("missing_sidecar", codes)
        self.assertIn("image_hash_mismatch", codes)
        self.assertIn("corrupt_image", codes)

    def test_raw_model_prediction_is_not_reported_as_approved_training_label(self):
        _, database_path, _ = self._create_action_database_and_dataset(
            self.root / "shared"
        )
        version_root = self.root / "shared" / "action_group_classifier" / "v1"
        manifest_path = version_root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        record = manifest["samples"][0]
        record["metadata"]["annotation_origin"] = "ai_suggested"
        record["metadata"]["annotation_review_status"] = "unverified"
        record["metadata"]["review_status"] = "unverified"
        sidecar = version_root / "samples" / record["sample_id"] / "sample.json"
        self._write_json(sidecar, record)
        self._write_json(manifest_path, manifest)
        self._set_physical_storage_size(version_root, manifest_path)

        report = ActionGroupInspectionService(
            self.root / "shared", database_path
        ).inspect()
        sample = next(
            item for item in report.versions[0].samples
            if item.sample_id == record["sample_id"]
        )
        self.assertEqual(sample.label_kind, "raw_model_prediction")
        self.assertEqual(sample.eligibility, "invalid_sample")
        self.assertEqual(sample.status, InspectionStatus.INVALID)

    def test_action_incomplete_groups_and_duplicate_source_split_leakage(self):
        database, database_path, _ = self._create_action_database_and_dataset(
            self.root / "shared"
        )
        task_root = self.root / "shared" / "action_group_classifier"
        version_root = task_root / "v1"
        manifest_path = version_root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        removed = manifest["samples"].pop()
        manifest["sample_count"] = len(manifest["samples"])
        shutil.rmtree(version_root / "samples" / removed["sample_id"])
        self._write_json(manifest_path, manifest)
        self._set_physical_storage_size(version_root, manifest_path)
        incomplete = ActionGroupInspectionService(
            self.root / "shared", database_path
        ).inspect()
        self.assertEqual(incomplete.versions[0].status, InspectionStatus.INCOMPLETE)
        self.assertIn(
            "incomplete_group",
            {issue.code for issue in incomplete.versions[0].issues},
        )

        shutil.copytree(version_root, task_root / "v2")
        second_manifest_path = task_root / "v2" / "manifest.json"
        second = json.loads(second_manifest_path.read_text(encoding="utf-8"))
        second["version"] = "v2"
        second["samples"] = json.loads(
            json.dumps(manifest["samples"])
        )
        second["sample_count"] = len(second["samples"])
        for sample in second["samples"]:
            metadata = sample["metadata"]
            metadata["split"] = (
                "validation" if metadata["split"] == "train" else "train"
            )
            sidecar_path = task_root / "v2" / "samples" / sample["sample_id"] / "sample.json"
            self._write_json(sidecar_path, sample)
        self._write_json(second_manifest_path, second)
        self._set_physical_storage_size(
            task_root / "v2", second_manifest_path
        )
        pool = ActionGroupInspectionService(
            self.root / "shared", database_path
        ).inspect()
        self.assertEqual(pool.version_count, 2)
        self.assertIn(
            "duplicate_image_hash",
            {issue.code for issue in pool.issues},
        )
        self.assertIn(
            "source_split_leakage",
            {issue.code for issue in pool.issues},
        )

    def test_action_without_database_does_not_claim_eligibility(self):
        database, _, _ = self._create_action_database_and_dataset(
            self.root / "shared"
        )
        report = ActionGroupInspectionService(self.root / "shared").inspect()
        self.assertEqual(report.status, InspectionStatus.VALID)
        self.assertEqual(report.versions[0].samples[0].eligibility, "unavailable")
        self.assertEqual(
            report.versions[0].samples[0].provenance.availability,
            "partial",
        )

    def test_generic_yolo_rejects_traversal_and_absolute_image_paths(self):
        version_root = self._write_generic_yolo()
        manifest_path = version_root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        record = manifest["samples"][0]
        sidecar_path = (
            version_root / "samples" / record["sample_id"] / "sample.json"
        )
        outside = self.root / "shared" / "outside.jpg"
        outside.write_bytes(b"must not be read")
        original_bytes = outside.read_bytes()

        for unsafe_path in ("../../../../outside.jpg", "C:/outside.jpg"):
            record["files"]["image"]["path"] = unsafe_path
            self._write_json(sidecar_path, record)
            self._write_json(manifest_path, manifest)
            with (
                patch(
                    "clip_labeler.dataset_inspection._hash_if_available"
                ) as hash_file,
                patch(
                    "clip_labeler.dataset_inspection._check_image"
                ) as check_image,
            ):
                report = YoloActionEventInspectionService(
                    self.root / "shared"
                ).inspect()
            codes = {
                issue.code for issue in report.versions[0].samples[0].issues
            }
            self.assertIn("unsafe_image_path", codes)
            self.assertEqual(hash_file.call_count, 0)
            self.assertEqual(check_image.call_count, 0)
            self.assertEqual(outside.read_bytes(), original_bytes)

    def test_action_malformed_metadata_is_reported_without_crashing(self):
            _, database_path, _ = self._create_action_database_and_dataset(
                self.root / "shared"
            )
            version_root = self.root / "shared" / "action_group_classifier" / "v1"
            manifest_path = version_root / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            record = manifest["samples"][0]
            metadata = record["metadata"]
            metadata["action_class"] = []
            metadata["annotation_origin"] = []
            metadata["split"] = []
            metadata["sample_group_frame_ids"] = [["malformed"]]
            record["files"]["image"].pop("sha256")
            self._write_json(
                version_root / "samples" / record["sample_id"] / "sample.json",
                record,
            )
            self._write_json(manifest_path, manifest)
            report = ActionGroupInspectionService(
                self.root / "shared", database_path
            ).inspect()
            codes = {issue.code for issue in report.versions[0].issues}
            self.assertIn("invalid_action_class", codes)
            self.assertIn("invalid_annotation_origin", codes)
            self.assertIn("invalid_split", codes)
            self.assertIn("incomplete_group", codes)

    def test_action_rejects_traversal_sample_and_image_paths_before_reads(self):
        _, database_path, _ = self._create_action_database_and_dataset(
            self.root / "shared"
        )
        version_root = self.root / "shared" / "action_group_classifier" / "v1"
        manifest_path = version_root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        record = manifest["samples"][0]
        outside = self.root / "shared" / "outside.jpg"
        outside.write_bytes(b"must not be read")
        original_bytes = outside.read_bytes()

        for unsafe_path in ("../../../../outside.jpg", "C:/outside.jpg"):
            record["files"]["image"]["path"] = unsafe_path
            self._write_json(
                version_root / "samples" / record["sample_id"] / "sample.json",
                record,
            )
            self._write_json(manifest_path, manifest)
            with patch(
                "clip_labeler.dataset_inspection._hash_if_available",
                wraps=_hash_if_available,
            ) as hash_file:
                report = ActionGroupInspectionService(
                    self.root / "shared", database_path
                ).inspect()
            sample = next(
                sample for sample in report.versions[0].samples
                if sample.sample_id == record["sample_id"]
            )
            self.assertIn(
                "unsafe_crop_path", {issue.code for issue in sample.issues}
            )
            self.assertNotIn(
                str(outside),
                {str(call.args[0]) for call in hash_file.call_args_list},
            )
            self.assertEqual(outside.read_bytes(), original_bytes)

        record["sample_id"] = "../../outside"
        self._write_json(manifest_path, manifest)
        report = ActionGroupInspectionService(
            self.root / "shared", database_path
        ).inspect()
        self.assertIn(
            "unsafe_sample_id",
            {issue.code for issue in report.versions[0].issues},
        )
        self.assertEqual(outside.read_bytes(), original_bytes)

    def test_symlink_crop_escape_is_not_opened(self):
        _, database_path, _ = self._create_action_database_and_dataset(
            self.root / "shared"
        )
        version_root = self.root / "shared" / "action_group_classifier" / "v1"
        manifest_path = version_root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        record = manifest["samples"][0]
        image_path = (
            version_root / "samples" / record["sample_id"]
            / record["files"]["image"]["path"]
        )
        outside = self.root / "outside.jpg"
        Image.new("RGB", (8, 8), 0xFF0000).save(outside, format="JPEG")
        original_bytes = outside.read_bytes()
        image_path.unlink()
        try:
            image_path.symlink_to(outside)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"Symlinks are unavailable: {exc}")

        with patch(
            "clip_labeler.dataset_inspection._check_image"
        ) as check_image:
            report = ActionGroupInspectionService(
                self.root / "shared", database_path
            ).inspect()
        self.assertIn(
            "unsafe_crop_path",
            {
                issue.code
                for issue in report.versions[0].samples[0].issues
            },
        )
        self.assertNotIn(
            str(outside),
            {str(call.args[0]) for call in check_image.call_args_list},
        )
        self.assertEqual(outside.read_bytes(), original_bytes)

    def test_capped_image_and_hash_inspection_is_explicitly_partial(self):
        yolo_root, _ = self._write_active_yolo()
        expected_yolo_bytes = sum(
            path.stat().st_size
            for path in yolo_root.rglob("*")
            if path.is_file()
        )
        with (
            patch("clip_labeler.dataset_inspection.MAX_HASHES", 0),
            patch("clip_labeler.dataset_inspection.MAX_IMAGE_CHECKS", 0),
        ):
            yolo = YoloActionEventInspectionService(
                self.root / "shared"
            ).inspect()
        self.assertEqual(yolo.status, InspectionStatus.PARTIAL)
        self.assertEqual(yolo.versions[0].status, InspectionStatus.PARTIAL)
        self.assertEqual(yolo.total_bytes, expected_yolo_bytes)
        self.assertTrue(
            {"hash_limit", "image_check_limit"}
            & {issue.code for issue in yolo.versions[0].issues}
        )

        _, database_path, _ = self._create_action_database_and_dataset(
            self.root / "action-shared"
        )
        action_root = (
            self.root / "action-shared" / "action_group_classifier"
        )
        expected_action_bytes = sum(
            path.stat().st_size
            for path in action_root.rglob("*")
            if path.is_file()
        )
        with (
            patch("clip_labeler.dataset_inspection.MAX_HASHES", 0),
            patch("clip_labeler.dataset_inspection.MAX_IMAGE_CHECKS", 0),
        ):
            action = ActionGroupInspectionService(
                self.root / "action-shared", database_path
            ).inspect()
        self.assertEqual(action.status, InspectionStatus.PARTIAL)
        self.assertEqual(action.versions[0].status, InspectionStatus.PARTIAL)
        self.assertEqual(action.total_bytes, expected_action_bytes)
        self.assertTrue(
            {"hash_limit", "image_check_limit"}
            & {issue.code for issue in action.versions[0].issues}
        )

    @staticmethod
    def _set_physical_storage_size(version_root, manifest_path):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for _ in range(4):
            size = sum(
                path.stat().st_size for path in version_root.rglob("*") if path.is_file()
            )
            if manifest.get("storage_size_bytes") == size:
                break
            manifest["storage_size_bytes"] = size
            DatasetInspectionTests._write_json(manifest_path, manifest)


if __name__ == "__main__":
    unittest.main()
