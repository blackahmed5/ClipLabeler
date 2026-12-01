import hashlib
import io
import json
import os
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtWidgets import QApplication

from clip_labeler.support.model_registry import ACTION_CLASSES, MODEL_REGISTRY
from clip_labeler.app import ClipLabelerWindow
from clip_labeler.config import load_config
from clip_labeler.db import DatasetDatabase
from clip_labeler.dataset_builder import (
    ActionGroupClassifierDatasetBuilder,
    DatasetBuildError,
    DatasetQuota,
    DatasetQuotaExceeded,
    DatasetRotationQuotaExceeded,
    DatasetRotationRecoveryRequired,
    DatasetVersionApprovalRequired,
    InsufficientDatasetSpace,
    YoloActionEventDatasetBuilder,
)
from clip_labeler.exports import TrainingDatasetService
from clip_labeler.taxonomy import TaxonomyEngine


class FixtureDatabase:
    def __init__(self):
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(
            """
            CREATE TABLE frame_annotations(
                id TEXT PRIMARY KEY, source_video_id TEXT, clip_id TEXT,
                review_status TEXT, class_id INTEGER, class_code TEXT,
                origin TEXT, timestamp_ms INTEGER, bbox_json TEXT,
                frame_width INTEGER, frame_height INTEGER
            );
            CREATE TABLE model_suggestion_decisions(
                id TEXT PRIMARY KEY, suggestion_id TEXT,
                decision TEXT, final_label TEXT, actor TEXT
            );
            CREATE TABLE model_suggestions(
                id TEXT PRIMARY KEY, model_id TEXT, task TEXT,
                current_status TEXT, predicted_label TEXT, checkpoint_ref TEXT,
                checkpoint_sha256 TEXT, model_version TEXT, class_map_sha256 TEXT,
                crop_metadata_json TEXT, inference_mode TEXT
            );
            """
        )
        self.sources = {"source-1": {"id": "source-1"}}
        self.clips = {
            "clip-1": {
                "id": "clip-1", "source_video_id": "source-1",
                "start_ms": 0, "end_ms": 2000,
            }
        }
        self.connection.execute(
            """
            INSERT INTO frame_annotations VALUES
                ('annotation-1', 'source-1', 'clip-1', 'verified', 7,
                 'action_event', 'user_created', 1000, '[25, 25, 75, 75]', 100, 100)
            """
        )
        self.connection.execute(
            """
            INSERT INTO frame_annotations VALUES
                ('detection-1', 'source-1', 'clip-1', 'verified', 7,
                 'action_event', 'user_created', 1000, '[25, 25, 75, 75]', 100, 100)
            """
        )
        self.connection.execute(
            """
            INSERT INTO frame_annotations VALUES
                ('annotation-2', 'source-1', 'clip-1', 'verified', 7,
                 'action_event', 'user_created', 1200, '[20, 20, 80, 80]', 100, 100)
            """
        )
        self.connection.execute(
            """
            INSERT INTO model_suggestions VALUES
                ('suggestion-1', 'action', 'action_group', 'accepted',
                 'action_group_oral', ?, ?, 'registry', ?, '{}', 'verified_contract')
            """,
            (
                str(MODEL_REGISTRY["action"].resolved_checkpoint()),
                "a" * 64,
                hashlib.sha256(
                    (
                        Path(__file__).resolve().parents[2]
                        / "clip_labeler"
                        / "support"
                        / "resources"
                        / "action_class_map.json"
                    ).read_bytes()
                ).hexdigest(),
            ),
        )
        self.connection.execute(
            """
            INSERT INTO model_suggestion_decisions VALUES
                ('decision-1', 'suggestion-1', 'accepted', 'action_group_oral', 'reviewer')
            """
        )
        self.connection.commit()

    def get_source_video(self, source_id):
        return self.sources.get(source_id)

    def get_clip(self, clip_id):
        return self.clips.get(clip_id)

    def close(self):
        self.connection.close()


def image_bytes(color=(90, 130, 170)):
    output = io.BytesIO()
    Image.new("RGB", (100, 100), color).save(output, format="JPEG")
    return output.getvalue()


def yolo_metadata(source_id="source-1", split="train"):
    return {
        "source_video_id": source_id,
        "source_sha256": "1" * 64,
        "clip_id": "clip-1",
        "timestamp_ms": 1000,
        "split": split,
        "review_status": "verified",
        "origin": "user_created",
        "frame_annotation_ids": ["annotation-1"],
        "frame_width": 100,
        "frame_height": 100,
        "labels": [
            {
                "frame_annotation_id": "annotation-1",
                "class_id": 7,
                "class_code": "action_event",
                "bbox_xyxy": [25, 25, 75, 75],
            }
        ],
    }


def action_metadata(image):
    digest = hashlib.sha256(image).hexdigest()
    return {
        "source_video_id": "source-1",
        "source_sha256": "1" * 64,
        "clip_id": "clip-1",
        "split": "train",
        "review_status": "verified",
        "origin": "ai_accepted_by_user",
        "source_suggestion_id": "suggestion-1",
        "detection_annotation_id": "detection-1",
        "checkpoint_ref": str(MODEL_REGISTRY["action"].resolved_checkpoint()),
        "checkpoint_sha256": "a" * 64,
        "class_map_sha256": hashlib.sha256(
            (
                Path(__file__).resolve().parents[2]
                / "clip_labeler"
                / "support"
                / "resources"
                / "action_class_map.json"
            ).read_bytes()
        ).hexdigest(),
        "class_map": {
            str(index): label for label, index in ACTION_CLASSES.items()
        },
        "model_prediction": {
            "label": "action_group_oral",
            "confidence": 0.8,
            "model_version": "registry",
        },
        "human_decision": {
            "decision_id": "decision-1",
            "actor": "reviewer",
            "outcome": "accepted",
            "final_label": "action_group_oral",
        },
        "crop_provenance": {
            "input_contract_verified": True,
            "strategy": "detector-box crop",
            "source_frame_sha256": "2" * 64,
            "bbox_xyxy": [25, 25, 75, 75],
            "frame_width": 100,
            "frame_height": 100,
            "crop_sha256": digest,
        },
    }


class DatasetBuilderGovernanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "datasets"
        self.database = FixtureDatabase()

    def tearDown(self):
        self.database.close()
        self.temp.cleanup()

    def make_yolo(self, *, quota=None):
        return YoloActionEventDatasetBuilder(
            self.root,
            quota or DatasetQuota(
                max_storage_bytes=1024**2,
                max_samples=10,
                warning_threshold=0.8,
                minimum_free_bytes=0,
            ),
            database=self.database,
        )

    def test_yolo_collector_uses_approval_without_action_lifecycle_states(self):
        builder = self.make_yolo(quota=DatasetQuota(100_000, 1, 0.8, 0))
        builder.create_initial_version()
        self.assertEqual(builder.version_state("v1"), "unmanaged")
        with self.assertRaises(DatasetVersionApprovalRequired):
            builder._create_version("v2")
        initial_manifest = (builder.task_root / "v1" / "manifest.json").read_bytes()
        with builder._task_rotation_lock(), builder._version_lock("v2"):
            with self.assertRaises(DatasetVersionApprovalRequired):
                builder._create_version_locked("v2")
        self.assertEqual(builder.list_versions(), ["v1"])
        self.assertEqual(
            (builder.task_root / "v1" / "manifest.json").read_bytes(),
            initial_manifest,
        )
        manifest_path = builder.task_root / "v1" / "manifest.json"
        self.assertNotIn("state", json.loads(manifest_path.read_text(encoding="utf-8")))
        builder.add_sample(
            "v1", "frame-a",
            {"image": image_bytes(), "labels": b"7 0.5 0.5 0.5 0.5\n"},
            yolo_metadata(),
        )

        with self.assertRaises(DatasetVersionApprovalRequired):
            builder.add_sample_automatically(
                "frame-b",
                {"image": image_bytes((12, 21, 33)), "labels": b"7 0.5 0.5 0.6 0.6\n"},
                yolo_metadata(),
            )
        self.assertEqual(builder.list_versions(), ["v1"])
        self.assertTrue(builder.create_next_version(approved=True).is_dir())
        self.assertEqual(builder.version_state("v1"), "unmanaged")
        self.assertEqual(builder.version_state("v2"), "unmanaged")

    def test_finalized_versions_reject_mutating_paths(self):
        builder = ActionGroupClassifierDatasetBuilder(
            self.root, DatasetQuota(100_000, 10, 0.8, 0), database=self.database
        )
        builder.create_initial_version()
        manifest_path = builder.task_root / "v1" / "manifest.json"
        builder.create_next_version(approved=True)
        finalized = manifest_path.read_bytes()
        version_root = builder.task_root / "v1"
        before_entries = {
            path.relative_to(version_root).as_posix():
                path.read_bytes() if path.is_file() else None
            for path in version_root.rglob("*")
        }

        with self.assertRaisesRegex(DatasetBuildError, "finalized"):
            with patch.object(builder, "_validate_metadata"):
                builder.add_sample(
                    "v1", "frame-a",
                    {"image": image_bytes(), "labels": b"7 0.5 0.5 0.5 0.5\n"},
                    {},
                )
        self.assertEqual(manifest_path.read_bytes(), finalized)
        after_entries = {
            path.relative_to(version_root).as_posix():
                path.read_bytes() if path.is_file() else None
            for path in version_root.rglob("*")
        }
        self.assertEqual(after_entries, before_entries)
        self.assertEqual(list(builder.task_root.glob(".action-rotation-*.stage")), [])
        with self.assertRaisesRegex(DatasetBuildError, "finalized"):
            builder.recover_incomplete_samples("v1")
        self.assertEqual(manifest_path.read_bytes(), finalized)

        with self.assertRaisesRegex(DatasetBuildError, "finalized"):
            with builder._task_rotation_lock(), builder._version_lock("v1"):
                builder._write_manifest(
                    builder.task_root / "v1", builder._read_manifest(manifest_path)
                )
        self.assertEqual(manifest_path.read_bytes(), finalized)

    def test_finalized_action_group_helper_rejects_without_filesystem_changes(self):
        builder = self.make_action_builder()
        builder.create_initial_version()
        builder.create_next_version(approved=True)
        version_root = builder.task_root / "v1"
        before = {
            path.relative_to(version_root).as_posix():
                path.read_bytes() if path.is_file() else None
            for path in version_root.rglob("*")
        }
        with builder._task_rotation_lock(), builder._version_lock("v1"):
            with self.assertRaisesRegex(DatasetBuildError, "finalized"):
                builder._add_sample_group_unlocked(
                    "v1", "rejected-group", [("sample", {}, {}, "0" * 64)]
                )
        after = {
            path.relative_to(version_root).as_posix():
                path.read_bytes() if path.is_file() else None
            for path in version_root.rglob("*")
        }
        self.assertEqual(after, before)
        self.assertEqual(list(builder.task_root.glob(".action-rotation-*.stage")), [])

    def make_action_builder(self):
        return ActionGroupClassifierDatasetBuilder(
            self.root, DatasetQuota(100_000, 10, 0.8, 0), database=self.database
        )

    @staticmethod
    def filesystem_snapshot(root):
        return {
            path.relative_to(root).as_posix():
                path.read_bytes() if path.is_file() else None
            for path in root.rglob("*")
        }

    def assert_no_action_rotation_artifacts(self, builder):
        self.assertFalse((builder.task_root / ".action-rotation.json").exists())
        self.assertEqual(
            list(builder.task_root.glob(".action-rotation-*.stage")), []
        )

    def test_action_rotation_directory_failure_preserves_collecting_version(self):
        builder = self.make_action_builder()
        builder.create_initial_version()
        original = (builder.task_root / "v1" / "manifest.json").read_bytes()
        mkdir = Path.mkdir

        def fail_stage(path, *args, **kwargs):
            if path.name.startswith(".action-rotation-") and path.name.endswith(".stage"):
                raise OSError("injected staging directory failure")
            return mkdir(path, *args, **kwargs)

        with patch.object(Path, "mkdir", new=fail_stage):
            with self.assertRaisesRegex(OSError, "staging directory"):
                builder.create_next_version(approved=True)

        self.assertEqual(builder.list_versions(), ["v1"])
        self.assertEqual((builder.task_root / "v1" / "manifest.json").read_bytes(), original)
        self.assertEqual(builder.version_state("v1"), "collecting")
        self.assert_no_action_rotation_artifacts(builder)

    def test_action_rotation_initial_manifest_failure_preserves_collecting_version(self):
        builder = self.make_action_builder()
        builder.create_initial_version()
        original = (builder.task_root / "v1" / "manifest.json").read_bytes()

        with patch.object(
            builder, "_write_initial_manifest_locked",
            side_effect=OSError("injected initial manifest failure"),
        ):
            with self.assertRaisesRegex(OSError, "initial manifest"):
                builder.create_next_version(approved=True)

        self.assertEqual(builder.list_versions(), ["v1"])
        self.assertEqual((builder.task_root / "v1" / "manifest.json").read_bytes(), original)
        self.assertEqual(builder.version_state("v1"), "collecting")
        self.assert_no_action_rotation_artifacts(builder)

    def test_action_rotation_finalization_failure_preserves_collecting_version(self):
        builder = self.make_action_builder()
        builder.create_initial_version()
        manifest_path = builder.task_root / "v1" / "manifest.json"
        original = manifest_path.read_bytes()
        write_manifest = builder._write_manifest_file

        def fail_finalization(root, manifest, **kwargs):
            if root.name == "v1" and manifest.get("state") == "finalized":
                raise OSError("injected old manifest failure")
            return write_manifest(root, manifest, **kwargs)

        with patch.object(builder, "_write_manifest_file", new=fail_finalization):
            with self.assertRaisesRegex(OSError, "old manifest"):
                builder.create_next_version(approved=True)

        self.assertEqual(manifest_path.read_bytes(), original)
        self.assertEqual(builder.version_state("v1"), "collecting")
        self.assertEqual(builder.list_versions(), ["v1"])
        self.assert_no_action_rotation_artifacts(builder)

    def test_action_rotation_enforces_staged_storage_quota(self):
        builder = self.make_action_builder()
        builder.create_initial_version()
        version_root = builder.task_root / "v1"
        original_manifest = (version_root / "manifest.json").read_bytes()
        current_size = builder._tree_size(version_root)
        builder.quota = DatasetQuota(current_size, 10, 0.8, 0)

        with self.assertRaises(DatasetRotationQuotaExceeded):
            builder.create_next_version(approved=True)

        self.assertEqual((version_root / "manifest.json").read_bytes(), original_manifest)
        self.assertEqual(builder.version_state("v1"), "collecting")
        self.assertEqual(builder.list_versions(), ["v1"])
        self.assertTrue((builder.task_root / ".action-rotation.json").is_file())
        self.assertEqual(len(list(builder.task_root.glob(".action-rotation-*.stage"))), 1)
        rejected_state = self.filesystem_snapshot(builder.task_root)
        with self.assertRaises(DatasetRotationQuotaExceeded):
            with builder._task_rotation_lock():
                pass
        self.assertEqual(self.filesystem_snapshot(builder.task_root), rejected_state)

    def test_action_rotation_enforces_minimum_free_space_before_staging(self):
        builder = self.make_action_builder()
        builder.create_initial_version()
        original_manifest = (builder.task_root / "v1" / "manifest.json").read_bytes()
        builder.quota = DatasetQuota(100_000, 10, 0.8, 10**15)

        with self.assertRaises(InsufficientDatasetSpace):
            builder.create_next_version(approved=True)

        rejected_state = self.filesystem_snapshot(builder.task_root)
        self.assertEqual(
            (builder.task_root / "v1" / "manifest.json").read_bytes(),
            original_manifest,
        )
        self.assertEqual(builder.version_state("v1"), "collecting")
        self.assertTrue((builder.task_root / ".action-rotation.json").is_file())
        self.assertEqual(len(list(builder.task_root.glob(".action-rotation-*.stage"))), 1)
        with self.assertRaises(InsufficientDatasetSpace):
            with builder._task_rotation_lock():
                pass
        self.assertEqual(self.filesystem_snapshot(builder.task_root), rejected_state)

    def test_action_recovery_preserves_quota_blocked_transaction_until_space_returns(self):
        builder = self.make_action_builder()
        builder.create_initial_version()
        original_recovery = builder._recover_action_rotation_locked
        recovery_calls = 0

        def stop_after_finalization():
            nonlocal recovery_calls
            recovery_calls += 1
            if recovery_calls == 1:
                return original_recovery()
            raise DatasetRotationRecoveryRequired("simulated interruption")

        with patch.object(
            builder, "_recover_action_rotation_locked", new=stop_after_finalization
        ):
            with patch(
                "clip_labeler.dataset_builder.os.rename",
                side_effect=OSError("simulated interruption"),
            ):
                with self.assertRaisesRegex(
                    DatasetRotationRecoveryRequired, "simulated interruption"
                ):
                    builder.create_next_version(approved=True)

        self.assertEqual(builder.version_state("v1"), "finalized")
        self.assertTrue((builder.task_root / ".action-rotation.json").is_file())
        self.assertEqual(len(list(builder.task_root.glob(".action-rotation-*.stage"))), 1)
        builder.quota = DatasetQuota(100_000, 10, 0.8, 10**15)
        blocked_state = self.filesystem_snapshot(builder.task_root)
        for _ in range(2):
            with self.assertRaises(InsufficientDatasetSpace):
                with builder._task_rotation_lock():
                    pass
            self.assertEqual(self.filesystem_snapshot(builder.task_root), blocked_state)

        builder.quota = DatasetQuota(100_000, 10, 0.8, 0)
        with builder._task_rotation_lock():
            pass
        self.assertEqual(builder.list_versions(), ["v1", "v2"])
        self.assertEqual(builder.version_state("v1"), "finalized")
        self.assertEqual(builder.version_state("v2"), "collecting")
        self.assert_no_action_rotation_artifacts(builder)

    def test_action_rotation_recovers_after_old_version_finalization(self):
        builder = self.make_action_builder()
        builder.create_initial_version()
        original_recovery = builder._recover_action_rotation_locked
        recovery_calls = 0

        def stop_after_finalization():
            nonlocal recovery_calls
            recovery_calls += 1
            if recovery_calls == 1:
                return original_recovery()
            raise DatasetRotationRecoveryRequired("simulated process interruption")

        with patch.object(builder, "_recover_action_rotation_locked", new=stop_after_finalization):
            with patch("clip_labeler.dataset_builder.os.rename", side_effect=OSError("stop")):
                with self.assertRaisesRegex(DatasetRotationRecoveryRequired, "interruption"):
                    builder.create_next_version(approved=True)

        self.assertEqual(builder.version_state("v1"), "finalized")
        self.assertTrue((builder.task_root / ".action-rotation.json").is_file())
        self.assertEqual(len(list(builder.task_root.glob(".action-rotation-*.stage"))), 1)

        with builder._task_rotation_lock():
            pass

        self.assertEqual(builder.list_versions(), ["v1", "v2"])
        self.assertEqual(builder.version_state("v1"), "finalized")
        self.assertEqual(builder.version_state("v2"), "collecting")
        self.assert_no_action_rotation_artifacts(builder)

    def test_action_rotation_recovers_if_published_phase_write_fails(self):
        builder = self.make_action_builder()
        builder.create_initial_version()
        write_journal = builder._write_rotation_journal

        def fail_published_phase(journal):
            if journal.get("phase") == "published":
                raise OSError("injected published journal failure")
            return write_journal(journal)

        with patch.object(builder, "_write_rotation_journal", new=fail_published_phase):
            with self.assertRaisesRegex(OSError, "published journal"):
                builder.create_next_version(approved=True)

        self.assertEqual(builder.list_versions(), ["v1", "v2"])
        self.assertEqual(builder.version_state("v1"), "finalized")
        self.assertEqual(builder.version_state("v2"), "collecting")
        self.assert_no_action_rotation_artifacts(builder)

    def test_action_legacy_validation_is_read_only_and_reports_unknown(self):
        builder = self.make_action_builder()
        builder.create_initial_version()
        manifest_path = builder.task_root / "v1" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.pop("state")
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        legacy_bytes = manifest_path.read_bytes()

        report = builder.validate_version("v1")
        self.assertEqual(report["state"], "legacy_unknown")
        self.assertEqual(manifest_path.read_bytes(), legacy_bytes)
        with builder._task_rotation_lock(), builder._version_lock("v1"):
            with self.assertRaisesRegex(DatasetBuildError, "read-only"):
                builder._ensure_version_writable(
                    builder.task_root / "v1", "test mutation"
                )
        self.assertEqual(manifest_path.read_bytes(), legacy_bytes)

    def test_action_missing_manifest_cannot_be_seeded_by_manifest_writer(self):
        builder = self.make_action_builder()
        builder.create_initial_version()
        version_root = builder.task_root / "v1"
        manifest_path = version_root / "manifest.json"
        manifest_path.unlink()
        before = sorted(path.name for path in version_root.iterdir())
        with patch.object(builder, "_recover_action_rotation_locked"):
            with builder._task_rotation_lock(), builder._version_lock("v1"):
                with self.assertRaisesRegex(DatasetBuildError, "missing dataset manifest"):
                    builder._write_manifest(version_root, builder._empty_manifest("v1"))
        self.assertFalse(manifest_path.exists())
        self.assertEqual(sorted(path.name for path in version_root.iterdir()), before)

    def test_action_internal_creation_and_manifest_state_changes_are_guarded(self):
        builder = self.make_action_builder()
        builder.create_initial_version()
        manifest_path = builder.task_root / "v1" / "manifest.json"
        original = manifest_path.read_bytes()
        with self.assertRaisesRegex(DatasetBuildError, "rotation transaction"):
            builder._create_version("v2")
        candidate = json.loads(original)
        candidate["state"] = "finalized"
        with builder._task_rotation_lock(), builder._version_lock("v1"):
            with self.assertRaisesRegex(DatasetBuildError, "cannot change"):
                builder._write_manifest(builder.task_root / "v1", candidate)
        self.assertEqual(manifest_path.read_bytes(), original)
        self.assertEqual(builder.list_versions(), ["v1"])
        self.assert_no_action_rotation_artifacts(builder)

    def test_competing_action_rotations_leave_one_collecting_version(self):
        builder = self.make_action_builder()
        builder.create_initial_version()
        second = ActionGroupClassifierDatasetBuilder(
            self.root, builder.quota, database=self.database
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(
                lambda item: item.create_next_version(approved=True),
                (builder, second),
            ))
        self.assertEqual({path.name for path in results}, {"v2", "v3"})
        self.assertEqual(
            [version for version in builder.list_versions()
             if builder.version_state(version) == "collecting"],
            ["v3"],
        )

    def test_action_insertion_lock_serializes_with_finalization(self):
        builder = self.make_action_builder()
        builder.create_initial_version()
        entered = threading.Event()
        allow_insert_to_finish = threading.Event()
        rotation_finished = threading.Event()
        common = {
            "sample_group_id": "racing-group",
            "sample_group_frame_ids": ["frame-a", "frame-b", "frame-c"],
            "source_video_id": "source",
            "source_sha256": "1" * 64,
            "annotation_dataset_id": "dataset",
            "clip_id": "clip",
            "clip_revision": 1,
            "clip_start_ms": 0,
            "clip_end_ms": 1000,
            "split": "train",
            "annotation_id": "annotation",
            "annotation_revision": 1,
            "annotation_review_status": "verified",
            "annotation_origin": "user_created",
            "taxonomy_version_id": "taxonomy",
            "main_tags": [],
            "action_class": "action_group_oral",
            "class_map": {},
            "class_map_version": "test",
            "class_map_sha256": "2" * 64,
            "frame_annotation_ids": ["frame-a", "frame-b", "frame-c"],
            "frame_evidence": [],
        }
        samples = [
            (
                f"racing-{index}",
                {"image": bytes([index])},
                dict(common, frame_annotation_id=frame_id),
            )
            for index, frame_id in enumerate(common["frame_annotation_ids"])
        ]

        def finish_insert_under_locks(version, group_id, prepared_samples):
            builder._assert_mutation_locks(version)
            version_root = builder._existing_version_root(version)
            builder._ensure_version_writable(version_root, "test insertion")
            manifest = builder._read_manifest(version_root / "manifest.json")
            manifest["test_insertion_marker"] = "complete"
            builder._write_manifest(version_root, manifest)
            entered.set()
            if not allow_insert_to_finish.wait(5):
                raise TimeoutError("test insertion was not released")
            return []

        def rotate():
            path = builder.create_next_version(approved=True)
            rotation_finished.set()
            return path

        with patch.object(builder, "_validate_metadata"):
            with patch.object(
                builder, "_add_sample_group_unlocked",
                new=finish_insert_under_locks,
            ):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    insertion = pool.submit(
                        builder.add_sample_group_automatically, "racing-group", samples
                    )
                    self.assertTrue(entered.wait(3))
                    rotation = pool.submit(rotate)
                    self.assertFalse(rotation_finished.wait(0.1))
                    self.assertEqual(builder.version_state("v1"), "collecting")
                    allow_insert_to_finish.set()
                    insertion.result(timeout=3)
                    self.assertEqual(rotation.result(timeout=3).name, "v2")

        self.assertTrue(rotation_finished.is_set())
        self.assertEqual(
            builder._read_manifest(builder.task_root / "v1" / "manifest.json")[
                "test_insertion_marker"
            ],
            "complete",
        )
        self.assertEqual(builder.version_state("v1"), "finalized")

    def test_model_tasks_have_separate_managed_version_roots(self):
        yolo = self.make_yolo(
            quota=DatasetQuota(1024**2, 1, 0.8, 0)
        )
        action = ActionGroupClassifierDatasetBuilder(
            self.root,
            DatasetQuota(1024**2, 2, 0.8, 0),
            database=self.database,
        )
        yolo_v1 = yolo.create_initial_version()
        action_v1 = action.create_initial_version()
        self.assertNotEqual(yolo_v1, action_v1)
        self.assertEqual(yolo_v1.relative_to(self.root).as_posix(), "yolo_action_event/v1")
        self.assertEqual(
            action_v1.relative_to(self.root).as_posix(),
            "action_group_classifier/v1",
        )

        yolo.add_sample(
            "v1", "frame-a",
            {"image": image_bytes(), "labels": b"7 0.5 0.5 0.5 0.5\n"},
            yolo_metadata(),
        )
        self.assertFalse(yolo.validate_version("v1")["training_ready"])
        with self.assertRaises(DatasetQuotaExceeded):
            yolo.add_sample(
                "v1", "frame-b",
                {"image": image_bytes((20, 30, 40)), "labels": b"7 0.5 0.5 0.5 0.5\n"},
                yolo_metadata(),
            )
        self.assertEqual(action.validate_version("v1")["sample_count"], 0)

    def test_sample_limit_preserves_data_and_requires_approval_before_next_version(self):
        builder = self.make_yolo(quota=DatasetQuota(1024**2, 1, 0.8, 0))
        builder.create_initial_version()
        builder.add_sample(
            "v1", "frame-a",
            {"image": image_bytes(), "labels": b"7 0.5 0.5 0.5 0.5\n"},
            yolo_metadata(),
        )
        original_manifest = (builder.task_root / "v1" / "manifest.json").read_bytes()
        with self.assertRaises(DatasetQuotaExceeded) as caught:
            builder.add_sample(
                "v1", "frame-b",
                {"image": image_bytes((10, 20, 30)), "labels": b"7 0.5 0.5 0.5 0.5\n"},
                yolo_metadata(),
            )
        self.assertEqual(caught.exception.next_version, "v2")
        self.assertEqual(builder.list_versions(), ["v1"])
        with self.assertRaises(DatasetVersionApprovalRequired):
            builder.create_next_version()
        self.assertEqual((builder.task_root / "v1" / "manifest.json").read_bytes(), original_manifest)
        self.assertEqual(builder.validate_version("v1")["sample_count"], 1)
        self.assertTrue(builder.create_next_version(approved=True).is_dir())
        with self.assertRaises(DatasetBuildError):
            builder.create_initial_version()

    def test_storage_quota_and_warning_threshold_are_enforced_per_version(self):
        warning_builder = self.make_yolo(
            quota=DatasetQuota(30_000, 10, 0.01, 0)
        )
        warning_builder.create_initial_version()
        result = warning_builder.add_sample(
            "v1", "frame-warning",
            {"image": image_bytes(), "labels": b"7 0.5 0.5 0.5 0.5\n"},
            yolo_metadata(),
        )
        self.assertTrue(result["warning"])
        self.assertIn("storage quota", result["warning_message"])

        limited = YoloActionEventDatasetBuilder(
            Path(self.temp.name) / "size-limit",
            DatasetQuota(2_500, 10, 0.8, 0),
            database=self.database,
        )
        limited.create_initial_version()
        with self.assertRaises(DatasetQuotaExceeded):
            limited.add_sample(
                "v1", "too-large",
                {"image": image_bytes(), "labels": b"7 0.5 0.5 0.5 0.5\n"},
                yolo_metadata(),
            )
        self.assertEqual(limited.validate_version("v1")["sample_count"], 0)
        self.assertEqual(list((limited.task_root / "v1").glob("samples/*")), [])

        too_small = YoloActionEventDatasetBuilder(
            Path(self.temp.name) / "manifest-limit",
            DatasetQuota(100, 10, 0.8, 0),
            database=self.database,
        )
        with self.assertRaisesRegex(DatasetBuildError, "initial dataset manifest"):
            too_small.create_initial_version()
        self.assertEqual(too_small.list_versions(), [])

    def test_invalid_labels_missing_provenance_and_invalid_clip_refs_are_rejected(self):
        builder = self.make_yolo()
        builder.create_initial_version()
        with self.assertRaisesRegex(DatasetBuildError, "class id/box"):
            builder.add_sample(
                "v1", "bad-label",
                {"image": image_bytes(), "labels": b"99 0.5 0.5 0.5 0.5\n"},
                yolo_metadata(),
            )
        with self.assertRaisesRegex(DatasetBuildError, "frame annotation provenance"):
            invalid = yolo_metadata()
            invalid["frame_annotation_ids"] = []
            builder.add_sample(
                "v1", "missing-annotation",
                {"image": image_bytes(), "labels": b"7 0.5 0.5 0.5 0.5\n"},
                invalid,
            )
        self.database.clips["clip-1"]["source_video_id"] = "other-source"
        with self.assertRaisesRegex(DatasetBuildError, "references do not match"):
            builder.add_sample(
                "v1", "bad-source",
                {"image": image_bytes(), "labels": b"7 0.5 0.5 0.5 0.5\n"},
                yolo_metadata(),
            )
        self.assertEqual(builder.validate_version("v1")["sample_count"], 0)

    def test_duplicate_samples_split_leakage_and_atomic_failure_rollback(self):
        builder = self.make_yolo()
        builder.create_initial_version()
        first_image = image_bytes()
        builder.add_sample(
            "v1", "frame-a",
            {"image": first_image, "labels": b"7 0.5 0.5 0.5 0.5\n"},
            yolo_metadata(),
        )
        first_manifest = (builder.task_root / "v1" / "manifest.json").read_bytes()
        with self.assertRaisesRegex(DatasetBuildError, "Duplicate sample file"):
            builder.add_sample(
                "v1", "frame-duplicate",
                {"image": first_image, "labels": b"7 0.5 0.5 0.5 0.5\n"},
                yolo_metadata(),
            )
        leaked = yolo_metadata(split="validation")
        leaked["timestamp_ms"] = 1200
        leaked["frame_annotation_ids"] = ["annotation-2"]
        leaked["labels"][0].update(
            {
                "frame_annotation_id": "annotation-2",
                "bbox_xyxy": [20, 20, 80, 80],
            }
        )
        with self.assertRaisesRegex(DatasetBuildError, "multiple splits"):
            builder.add_sample(
                "v1", "leaked-source",
                {
                    "image": image_bytes((40, 60, 90)),
                    "labels": b"7 0.5 0.5 0.6 0.6\n",
                },
                leaked,
            )
        self.assertEqual(
            (builder.task_root / "v1" / "manifest.json").read_bytes(),
            first_manifest,
        )
        self.assertEqual(builder.validate_version("v1")["sample_count"], 1)

        with patch.object(
            type(builder), "_write_manifest", side_effect=OSError("simulated commit failure")
        ):
            with self.assertRaisesRegex(OSError, "simulated commit failure"):
                builder.add_sample(
                    "v1", "rollback",
                    {"image": image_bytes((80, 90, 100)), "labels": b"7 0.5 0.5 0.5 0.5\n"},
                    yolo_metadata(),
                )
        self.assertEqual(builder.validate_version("v1")["sample_count"], 1)
        self.assertFalse((builder.task_root / "v1" / "samples" / "rollback").exists())

    def test_manifest_validation_detects_file_tampering_and_missing_database(self):
        builder = self.make_yolo()
        builder.create_initial_version()
        with self.assertRaisesRegex(DatasetBuildError, "database is required"):
            YoloActionEventDatasetBuilder(
                self.root, DatasetQuota(1024**2, 10, 0.8, 0)
            ).add_sample(
                "v1", "no-db",
                {"image": image_bytes(), "labels": b"7 0.5 0.5 0.5 0.5\n"},
                yolo_metadata(),
            )
        builder.add_sample(
            "v1", "frame-a",
            {"image": image_bytes(), "labels": b"7 0.5 0.5 0.5 0.5\n"},
            yolo_metadata(),
        )
        image_path = next((builder.task_root / "v1" / "samples").glob("*/image.jpg"))
        with image_path.open("ab") as stream:
            stream.write(b"tamper")
        report = builder.validate_version("v1")
        self.assertFalse(report["valid"])
        self.assertTrue(any(
            "differs from manifest" in error or "hash differs" in error
            for error in report["errors"]
        ))

    def test_action_task_rejects_legacy_prediction_decision_samples(self):
        builder = ActionGroupClassifierDatasetBuilder(
            self.root,
            DatasetQuota(1024**2, 10, 0.8, 0),
            database=self.database,
        )
        builder.create_initial_version()
        image = image_bytes((20, 40, 80))
        legacy_record = action_metadata(image)
        with self.assertRaisesRegex(DatasetBuildError, "reviewed-frame contract"):
            builder.add_sample(
                "v1", "legacy-prediction-sample", {"image": image}, legacy_record
            )
        report = builder.validate_version("v1")
        self.assertTrue(report["valid"])
        self.assertFalse(report["training_ready"])
        manifest = json.loads(
            (builder.task_root / "v1" / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertTrue(manifest["training_contract_exported"])
        self.assertEqual(manifest["sample_count"], 0)

    def test_insufficient_free_space_fails_before_commit(self):
        builder = self.make_yolo(
            quota=DatasetQuota(1024**2, 10, 0.8, 50)
        )
        builder.create_initial_version()
        with patch(
            "clip_labeler.dataset_builder.shutil.disk_usage",
            return_value=SimpleNamespace(free=100),
        ):
            with self.assertRaises(InsufficientDatasetSpace):
                builder.add_sample(
                    "v1", "no-space",
                    {"image": image_bytes(), "labels": b"7 0.5 0.5 0.5 0.5\n"},
                    yolo_metadata(),
                )
        self.assertEqual(builder.validate_version("v1")["sample_count"], 0)

    def test_interrupted_sample_publication_can_be_recovered_from_its_sidecar(self):
        builder = self.make_yolo()
        builder.create_initial_version()
        sample_root = builder.task_root / "v1" / "samples" / "frame-recovered"
        sample_root.mkdir(parents=True)
        image = image_bytes((25, 50, 75))
        (sample_root / "image.jpg").write_bytes(image)
        (sample_root / "labels.txt").write_text(
            "7 0.5 0.5 0.6 0.6\n", encoding="utf-8"
        )
        metadata = yolo_metadata()
        metadata["timestamp_ms"] = 1200
        metadata["frame_annotation_ids"] = ["annotation-2"]
        metadata["labels"][0].update(
            {
                "frame_annotation_id": "annotation-2",
                "bbox_xyxy": [20, 20, 80, 80],
            }
        )
        sample = {
            "sample_id": "frame-recovered",
            "files": {
                "image": {
                    "path": "image.jpg",
                    "size_bytes": (sample_root / "image.jpg").stat().st_size,
                    "sha256": hashlib.sha256(image).hexdigest(),
                },
                "labels": {
                    "path": "labels.txt",
                    "size_bytes": (sample_root / "labels.txt").stat().st_size,
                    "sha256": hashlib.sha256(
                        (sample_root / "labels.txt").read_bytes()
                    ).hexdigest(),
                },
            },
            "metadata": metadata,
        }
        (sample_root / "sample.json").write_text(
            json.dumps(sample, sort_keys=True, indent=2), encoding="utf-8"
        )

        result = builder.recover_incomplete_samples("v1")
        self.assertEqual(result, {"recovered": ["frame-recovered"], "errors": []})
        self.assertEqual(builder.validate_version("v1")["sample_count"], 1)
        self.assertEqual(
            builder.recover_incomplete_samples("v1"),
            {"recovered": [], "errors": []},
        )

    def test_recovery_refuses_an_orphan_that_would_exceed_the_storage_quota(self):
        builder = self.make_yolo(
            quota=DatasetQuota(2_500, 10, 0.8, 0)
        )
        builder.create_initial_version()
        sample_root = builder.task_root / "v1" / "samples" / "frame-over-quota"
        sample_root.mkdir(parents=True)
        image = image_bytes((25, 50, 75))
        (sample_root / "image.jpg").write_bytes(image)
        labels = b"7 0.5 0.5 0.5 0.5\n"
        (sample_root / "labels.txt").write_bytes(labels)
        metadata = yolo_metadata()
        sample = {
            "sample_id": "frame-over-quota",
            "files": {
                "image": {
                    "path": "image.jpg",
                    "size_bytes": len(image),
                    "sha256": hashlib.sha256(image).hexdigest(),
                },
                "labels": {
                    "path": "labels.txt",
                    "size_bytes": len(labels),
                    "sha256": hashlib.sha256(labels).hexdigest(),
                },
            },
            "metadata": metadata,
        }
        (sample_root / "sample.json").write_text(
            json.dumps(sample, sort_keys=True, indent=2),
            encoding="utf-8",
        )

        result = builder.recover_incomplete_samples("v1")

        self.assertEqual(result["recovered"], [])
        self.assertTrue(any("quota" in error.lower() for error in result["errors"]))
        self.assertTrue(sample_root.is_dir())
        self.assertEqual(
            builder._read_manifest(builder.task_root / "v1" / "manifest.json")[
                "sample_count"
            ],
            0,
        )


class DatasetStorageConfigurationTests(unittest.TestCase):
    def test_config_uses_ai_datasets_and_has_independent_task_quotas(self):
        config = load_config()
        self.assertEqual(config.dataset_root.name, "datasets")
        self.assertNotIn("GirlPacker", str(config.dataset_root))
        self.assertEqual(config.dataset_root.name, "datasets")
        self.assertEqual(
            set(config.dataset_quotas),
            {"yolo_action_event", "action_group_classifier"},
        )
        self.assertEqual(
            config.dataset_quotas["yolo_action_event"]["max_samples"],
            config.dataset_quotas["action_group_classifier"]["max_samples"],
        )
        self.assertEqual(
            config.dataset_quotas["action_group_classifier"]["max_storage_bytes"],
            5 * 1024**3,
        )

    def test_yolo_automatic_append_requires_approval_at_quota(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        database = FixtureDatabase()
        self.addCleanup(database.close)
        builder = YoloActionEventDatasetBuilder(
            Path(temporary.name) / "datasets",
            DatasetQuota(100_000, 1, 0.8, 0),
            database=database,
        )
        first = builder.add_sample_automatically(
            "auto-a",
            {"image": image_bytes((30, 50, 70)), "labels": b"7 0.5 0.5 0.5 0.5\n"},
            yolo_metadata(),
        )
        self.assertEqual(first["version"], "v1")
        duplicate = builder.add_sample_automatically(
            "auto-a",
            {"image": image_bytes((30, 50, 70)), "labels": b"7 0.5 0.5 0.5 0.5\n"},
            yolo_metadata(),
        )
        self.assertTrue(duplicate["already_present"])
        self.assertEqual(builder.list_versions(), ["v1"])

        second_metadata = yolo_metadata()
        second_metadata["timestamp_ms"] = 1200
        second_metadata["frame_annotation_ids"] = ["annotation-2"]
        second_metadata["labels"][0].update(
            {
                "frame_annotation_id": "annotation-2",
                "bbox_xyxy": [20, 20, 80, 80],
            }
        )
        with self.assertRaises(DatasetVersionApprovalRequired):
            builder.add_sample_automatically(
                "auto-b",
                {"image": image_bytes((35, 55, 75)), "labels": b"7 0.5 0.5 0.6 0.6\n"},
                second_metadata,
            )
        self.assertEqual(builder.list_versions(), ["v1"])
        builder.create_next_version(approved=True)
        second = builder.add_sample_automatically(
            "auto-b",
            {"image": image_bytes((35, 55, 75)), "labels": b"7 0.5 0.5 0.6 0.6\n"},
            second_metadata,
        )
        self.assertEqual(second["version"], "v2")
        builder.create_next_version(approved=True)
        with self.assertRaisesRegex(DatasetBuildError, "Duplicate sample file content"):
            builder.add_sample(
                "v3",
                "auto-c",
                {
                    "image": image_bytes((30, 50, 70)),
                    "labels": b"7 0.5 0.5 0.5 0.5\n",
                },
                second_metadata,
            )

    def test_concurrent_appends_keep_one_manifest_consistent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "datasets"
            database = FixtureDatabase()
            self.addCleanup(database.close)
            builder = YoloActionEventDatasetBuilder(
                root,
                DatasetQuota(100_000, 10, 0.8, 0),
                database=database,
            )
            builder.create_initial_version()
            barrier = threading.Barrier(2)

            def append(index):
                worker_database = FixtureDatabase()
                worker_builder = YoloActionEventDatasetBuilder(
                    root,
                    DatasetQuota(100_000, 10, 0.8, 0),
                    database=worker_database,
                )
                metadata = yolo_metadata()
                annotation_id = "annotation-1"
                label_line = "7 0.5 0.5 0.5 0.5\n"
                if index:
                    annotation_id = "annotation-2"
                    metadata["timestamp_ms"] = 1200
                    metadata["frame_annotation_ids"] = [annotation_id]
                    metadata["labels"][0].update(
                        {
                            "frame_annotation_id": annotation_id,
                            "bbox_xyxy": [20, 20, 80, 80],
                        }
                    )
                    label_line = "7 0.5 0.5 0.6 0.6\n"
                try:
                    barrier.wait()
                    return worker_builder.add_sample_automatically(
                        f"concurrent-{index}",
                        {
                            "image": image_bytes((20 + index, 40, 60)),
                            "labels": label_line.encode(),
                        },
                        metadata,
                    )
                finally:
                    worker_database.close()

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(append, range(2)))

            self.assertEqual({result["version"] for result in results}, {"v1"})
            self.assertEqual(builder.list_versions(), ["v1"])
            report = builder.validate_version("v1")
            self.assertTrue(report["valid"], report["errors"])
            self.assertEqual(report["sample_count"], 2)

    def test_managed_export_never_overwrites_or_creates_next_version_implicitly(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = DatasetDatabase(root / "test.sqlite3")
            try:
                taxonomy = TaxonomyEngine()
                taxonomy_version = (
                    f"{taxonomy.taxonomy_id}:v{taxonomy.taxonomy_version}"
                )
                database.register_taxonomy_version(
                    taxonomy_version,
                    taxonomy.taxonomy_id,
                    "v1",
                    taxonomy.schema_version,
                    taxonomy.taxonomy_snapshot(),
                )
                database.create_annotation_dataset(
                    "annotations", "Temporary dataset", taxonomy_version
                )
                service = TrainingDatasetService(database, taxonomy, object())
                dataset = service.create_dataset(
                    "training", "Test", "yolo_detection_v1", "annotations"
                )
                plan = service.managed_export_plan(dataset["id"], root / "configured")
                self.assertEqual(plan["version"], "v1")
                self.assertFalse(plan["approval_required"])
                self.assertFalse((root / "configured").exists())

                existing = root / "configured" / "yolo_action_event" / "v1"
                existing.mkdir(parents=True)
                marker = existing / "keep.txt"
                marker.write_text("existing version", encoding="utf-8")
                next_plan = service.managed_export_plan(
                    dataset["id"], root / "configured"
                )
                self.assertEqual(next_plan["version"], "v2")
                self.assertTrue(next_plan["approval_required"])
                with self.assertRaises(DatasetVersionApprovalRequired):
                    service.export_managed(
                        dataset["id"],
                        root / "configured",
                        quota=DatasetQuota(1024**2, 10, 0.8, 0),
                    )
                self.assertFalse(next_plan["destination"].exists())
                self.assertEqual(marker.read_text(encoding="utf-8"), "existing version")
            finally:
                database.close()

    def test_ui_storage_setting_persists_across_restart_and_never_moves_data(self):
        app = QApplication.instance() or QApplication(["clip-labeler-storage-test"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project_root_patch = patch(
                "clip_labeler.runtime_paths.REPOSITORY_ROOT", root
            )
            project_root_patch.start()
            self.addCleanup(project_root_patch.stop)
            settings_path = root / "settings.ini"
            first_db = root / "first.sqlite3"
            from PySide6.QtCore import QSettings

            initial_root = root / "old-datasets"
            initial_root.mkdir()
            old_settings = QSettings(str(settings_path), QSettings.IniFormat)
            old_settings.setValue("dataset_storage_root", str(initial_root))
            old_settings.sync()
            marker = initial_root / "keep-existing.dataset"
            marker.write_text("unchanged", encoding="utf-8")
            with patch("clip_labeler.runtime_paths.REPOSITORY_ROOT", root):
                first = ClipLabelerWindow(
                    database_path=first_db,
                    settings_path=settings_path,
                )
            previous = Path(first.dataset_storage_root)
            self.assertEqual(previous, initial_root.resolve())
            configured = root / "selected-datasets"
            with patch("clip_labeler.runtime_paths.REPOSITORY_ROOT", root):
                saved, error = first._apply_dataset_storage_root(str(configured))
            self.assertIsNone(error)
            self.assertEqual(Path(saved), configured.resolve())
            self.assertTrue(marker.is_file())
            first.close()
            first._thumbnail_pool.waitForDone(5000)
            first._media_pool.waitForDone(5000)
            first._inference_pool.waitForDone(5000)
            first._export_pool.waitForDone(5000)
            app.processEvents()
            if first.database._connection is not None:
                first.database.close()
            if first.thumbnail_directory.exists():
                from clip_labeler.runtime_paths import cleanup_temporary_directory

                cleanup_temporary_directory(first.thumbnail_directory)

            with patch("clip_labeler.runtime_paths.REPOSITORY_ROOT", root):
                second = ClipLabelerWindow(
                    database_path=root / "second.sqlite3",
                    settings_path=settings_path,
                )
            self.assertEqual(Path(second.dataset_storage_root), configured.resolve())
            invalid_file = root / "not-a-directory"
            invalid_file.write_text("blocker", encoding="utf-8")
            with patch("clip_labeler.runtime_paths.REPOSITORY_ROOT", root):
                _, error = second._apply_dataset_storage_root(str(invalid_file))
            self.assertTrue(error)
            with patch("clip_labeler.runtime_paths.REPOSITORY_ROOT", root):
                self.assertEqual(
                    Path(second._read_dataset_storage_root()), configured.resolve()
                )
            self.assertTrue(marker.is_file())
            second.close()
            second._thumbnail_pool.waitForDone(5000)
            second._media_pool.waitForDone(5000)
            second._inference_pool.waitForDone(5000)
            second._export_pool.waitForDone(5000)
            app.processEvents()
            if second.database._connection is not None:
                second.database.close()
            if second.thumbnail_directory.exists():
                from clip_labeler.runtime_paths import cleanup_temporary_directory

                cleanup_temporary_directory(second.thumbnail_directory)


class ManagedYoloExportTests(unittest.TestCase):
    class MediaFixture:
        def extract_frame(self, source_path, timestamp_ms, destination):
            image = image_bytes((35, 75, 115))
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(image)
            return {
                "width": 100,
                "height": 100,
                "frame_rate": 25.0,
                "timestamp_ms": timestamp_ms,
                "frame_index": 25,
                "timestamp_method": "fixture",
                "frame_sha256": hashlib.sha256(image).hexdigest(),
            }

    def test_managed_yolo_publishers_share_a_task_lock_without_action_journal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "yolo_action_event"
            first = TrainingDatasetService(None, None, None)
            second = TrainingDatasetService(None, None, None)
            acquired = threading.Event()

            def wait_for_lock():
                with second._managed_yolo_export_lock(root):
                    acquired.set()

            with ThreadPoolExecutor(max_workers=1) as pool:
                with first._managed_yolo_export_lock(root):
                    future = pool.submit(wait_for_lock)
                    self.assertFalse(acquired.wait(0.1))
                future.result(timeout=3)
            self.assertTrue(acquired.is_set())
            self.assertTrue((root / ".locks" / "yolo-export.lock").is_file())
            self.assertFalse((root / ".action-rotation.json").exists())
            self.assertFalse((root / ".locks" / "rotation.lock").exists())

    def test_managed_yolo_export_checks_hard_limits_and_version_approval(self):
        from clip_labeler.exports import TrainingDatasetService
        from clip_labeler.media import sha256_file
        from clip_labeler.taxonomy import TaxonomyEngine

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = DatasetDatabase(root / "managed.sqlite3")
            try:
                taxonomy = TaxonomyEngine()
                taxonomy_version = (
                    f"{taxonomy.taxonomy_id}:v{taxonomy.taxonomy_version}"
                )
                database.register_taxonomy_version(
                    taxonomy_version, taxonomy.taxonomy_id, "v1",
                    taxonomy.schema_version, taxonomy.taxonomy_snapshot(),
                )
                database.create_annotation_dataset(
                    "annotations", "Temporary export", taxonomy_version
                )
                source_values = []
                for index in range(100):
                    source_path = root / f"source-{index}.mp4"
                    source_path.write_bytes(f"source video {index}".encode())
                    digest = sha256_file(source_path)
                    split = TrainingDatasetService._split_for_group(digest, 0.5)
                    source_values.append((split, source_path, digest))
                    if {item[0] for item in source_values} == {"train", "validation"}:
                        break
                self.assertEqual(
                    {item[0] for item in source_values}, {"train", "validation"}
                )
                for index, (_, source_path, digest) in enumerate(source_values):
                    source_id = f"source-{index}"
                    database.create_source_video(
                        source_id,
                        "annotations",
                        str(source_path),
                        metadata={"sha256": digest, "duration_ms": 2000},
                    )
                    database.create_clip(
                        f"clip-{index}", "annotations", source_id, 0, 2000
                    )
                    database.connection.execute(
                        """
                        INSERT INTO frame_annotations(
                            id, annotation_dataset_id, source_video_id, clip_id,
                            timestamp_ms, frame_width, frame_height, class_id,
                            class_code, bbox_json, origin, review_status, actor
                        ) VALUES (?, 'annotations', ?, ?, 1000, 100, 100, 7,
                                  'action_event', '[25,25,75,75]',
                                  'user_created', 'verified', 'reviewer')
                        """,
                        (f"annotation-{index}", source_id, f"clip-{index}"),
                    )
                database.connection.commit()
                service = TrainingDatasetService(
                    database, taxonomy, self.MediaFixture()
                )
                training = service.create_dataset(
                    "training", "Action-event frames", "yolo_detection_v1",
                    "annotations", training_config={"split_ratio": 0.5},
                )
                storage_root = root / "managed-datasets"
                too_small = DatasetQuota(10**7, 1, 0.8, 0)
                database.connection.execute(
                    "UPDATE frame_annotations SET review_status = 'unverified'"
                )
                database.connection.commit()
                with self.assertRaisesRegex(
                    ValueError, "No frame annotations satisfy"
                ):
                    service.export_managed(
                        training["id"], storage_root, quota=too_small
                    )
                self.assertEqual(
                    database.connection.execute(
                        "SELECT COUNT(*) FROM training_examples"
                    ).fetchone()[0],
                    0,
                )
                database.connection.execute(
                    "UPDATE frame_annotations SET review_status = 'verified'"
                )
                database.connection.commit()
                with self.assertRaises(DatasetQuotaExceeded):
                    service.export_managed(
                        training["id"], storage_root, quota=too_small
                    )
                self.assertFalse(
                    (storage_root / "yolo_action_event" / "v1").exists()
                )
                self.assertEqual(
                    database.connection.execute(
                        "SELECT COUNT(*) FROM training_dataset_versions"
                    ).fetchone()[0],
                    0,
                )

                quota = DatasetQuota(10**7, 10, 0.01, 0)
                result = service.export_managed(
                    training["id"], storage_root, quota=quota
                )
                self.assertEqual(result["task"], "yolo_action_event")
                self.assertEqual(result["version"], "v1")
                self.assertEqual(result["example_count"], len(source_values))
                self.assertTrue(result["warning"])
                manifest_path = Path(result["path"]) / "manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                self.assertEqual(manifest["task"], "yolo_action_event")
                self.assertEqual(manifest["version"], "v1")
                self.assertEqual(manifest["sample_count"], len(source_values))
                self.assertEqual(manifest["state"], "validated")
                persisted_examples = database.connection.execute(
                    "SELECT COUNT(*) FROM training_examples"
                ).fetchone()[0]
                self.assertEqual(persisted_examples, len(source_values))
                for example in database.connection.execute(
                    "SELECT input_path, label_json, provenance_json FROM training_examples"
                ):
                    self.assertTrue(
                        Path(result["path"], example["input_path"]).is_file()
                    )
                    label = json.loads(example["label_json"])
                    self.assertEqual(label["review_status"], "verified")
                    provenance = json.loads(example["provenance_json"])
                    self.assertEqual(provenance["review_status"], "verified")
                validated_manifest = manifest_path.read_bytes()
                yolo_builder = YoloActionEventDatasetBuilder(
                    storage_root, quota=quota, database=database
                )
                with self.assertRaisesRegex(DatasetBuildError, "immutable"):
                    yolo_builder.add_sample(
                        "v1",
                        "editor-must-not-overwrite",
                        {
                            "image": image_bytes(),
                            "labels": b"7 0.5 0.5 0.5 0.5\n",
                        },
                        yolo_metadata(),
                    )
                self.assertEqual(manifest_path.read_bytes(), validated_manifest)
                self.assertEqual(
                    manifest["storage_size_bytes"],
                    sum(path.stat().st_size for path in Path(result["path"]).rglob("*") if path.is_file()),
                )
                plan = service.managed_export_plan(training["id"], storage_root)
                self.assertEqual(plan["version"], "v2")
                self.assertTrue(plan["approval_required"])
                with self.assertRaises(DatasetVersionApprovalRequired):
                    service.export_managed(
                        training["id"], storage_root, quota=quota
                    )
                self.assertFalse(plan["destination"].exists())
                managed_root = storage_root / "yolo_action_event"
                before_tree = {
                    path.relative_to(managed_root).as_posix():
                        path.read_bytes() if path.is_file() else None
                    for path in managed_root.rglob("*")
                }
                before_versions = database.connection.execute(
                    "SELECT COUNT(*) FROM training_dataset_versions"
                ).fetchone()[0]
                with self.assertRaises(DatasetVersionApprovalRequired):
                    service.export(
                        training["id"],
                        plan["destination"],
                        quota=quota,
                        task_version=plan["version"],
                    )
                with self.assertRaises(DatasetVersionApprovalRequired):
                    service._export_request(
                        training["id"],
                        plan["destination"],
                        quota=quota,
                        task_version=plan["version"],
                    )
                with self.assertRaises(DatasetVersionApprovalRequired):
                    service._export_yolo(
                        {}, None, plan["destination"], {}, 0.5,
                        quota=quota, task_version=plan["version"],
                    )
                with self.assertRaises(DatasetVersionApprovalRequired):
                    service._export_yolo_locked(
                        {}, None, plan["destination"], {}, 0.5,
                        quota=quota, task_version=plan["version"],
                    )
                self.assertFalse(plan["destination"].exists())
                after_tree = {
                    path.relative_to(managed_root).as_posix():
                        path.read_bytes() if path.is_file() else None
                    for path in managed_root.rglob("*")
                }
                self.assertEqual(after_tree, before_tree)
                self.assertEqual(
                    database.connection.execute(
                        "SELECT COUNT(*) FROM training_dataset_versions"
                    ).fetchone()[0],
                    before_versions,
                )
                approved_result = service.export_managed(
                    training["id"],
                    storage_root,
                    quota=quota,
                    version_approved=True,
                )
                self.assertEqual(approved_result["version"], "v2")
                approved_manifest = json.loads(
                    (Path(approved_result["path"]) / "manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(approved_manifest["state"], "validated")
            finally:
                database.close()


if __name__ == "__main__":
    unittest.main()
