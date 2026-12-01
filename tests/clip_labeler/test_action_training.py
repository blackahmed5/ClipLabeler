import hashlib
import io
import json
import shutil
import sqlite3
import tempfile
import threading
import unittest
import uuid
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from clip_labeler.support.model_registry import ACTION_CLASS_MAP_VERSION, ACTION_CLASSES, MODEL_REGISTRY
from clip_labeler.action_dataset import ActionSampleCollectionService
from clip_labeler.exports import ClipExportSnapshot
from clip_labeler.action_training import (
    ActionCNNTrainingService,
    ActionModelActivationService,
)
from clip_labeler.config import load_config
from clip_labeler.db import DatasetDatabase
from clip_labeler.dataset_builder import ActionGroupClassifierDatasetBuilder, DatasetQuota
from clip_labeler.dataset_builder import (
    DatasetBuildError,
    DatasetRotationRecoveryRequired,
    InsufficientDatasetSpace,
)
from clip_labeler.media import MediaError, sha256_file
from clip_labeler.read_only_audit import audit_managed_datasets
from clip_labeler.model_targets import ACTION_TARGET
from clip_labeler.taxonomy import TaxonomyEngine


class SyntheticMedia:
    def __init__(self):
        self.images = {}

    @staticmethod
    def _frame(frame_index: int) -> Image.Image:
        image = Image.new("RGB", (64, 64), "black")
        draw = ImageDraw.Draw(image)
        for row in range(8):
            for column in range(8):
                if frame_index == 0:
                    enabled = row % 2 == 0
                elif frame_index == 1:
                    enabled = column % 2 == 0
                else:
                    enabled = (row + column) % 2 == 0
                if enabled:
                    draw.rectangle(
                        (column * 8, row * 8, column * 8 + 7, row * 8 + 7),
                        fill="white",
                    )
        return image

    def extract_frame(
        self,
        _source_path,
        timestamp_ms,
        output_path,
        *,
        source_metadata=None,
    ):
        del source_metadata
        frame_index, decoded_timestamp = {
            500: (0, 500),
            1200: (1, 1200),
            2400: (2, 2400),
        }[timestamp_ms]
        frame = self._frame(frame_index)
        frame.save(output_path, format="JPEG", quality=95)
        frame_hash = sha256_file(output_path)
        self.images[timestamp_ms] = frame_hash
        return {
            "frame_index": frame_index,
            "timestamp_ms": decoded_timestamp,
            "frame_sha256": frame_hash,
            "timestamp_method": "synthetic_pts",
            "width": 64,
            "height": 64,
            "output_path": str(output_path),
        }


class ActionTrainingWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.database = DatasetDatabase(self.root / "annotations.sqlite3")
        self.taxonomy = TaxonomyEngine()
        self.taxonomy_version = (
            f"{self.taxonomy.taxonomy_id}:v{self.taxonomy.taxonomy_version}"
        )
        self.database.register_taxonomy_version(
            self.taxonomy_version,
            self.taxonomy.taxonomy_id,
            f"v{self.taxonomy.taxonomy_version}",
            self.taxonomy.schema_version,
            self.taxonomy.taxonomy_snapshot(),
        )
        self.database.create_annotation_dataset(
            "dataset",
            "Temporary Action workflow fixture",
            self.taxonomy_version,
        )
        self.source_path = self.root / "synthetic-source.mp4"
        self.source_path.write_bytes(b"synthetic-video-placeholder")
        self.source_sha = sha256_file(self.source_path)
        self.database.create_source_video(
            "source",
            "dataset",
            str(self.source_path),
            metadata={
                "path": str(self.source_path),
                "sha256": self.source_sha,
                "duration_ms": 4000,
            },
        )
        self.database.create_clip(
            "clip", "dataset", "source", 0, 3000
        )
        self.database.create_annotation(
            "verified-label",
            "clip",
            1,
            self.taxonomy_version,
            [{"code": "fuck_pussy", "attributes": []}],
            [],
            review_state="confirmed",
            origin="user_created",
            review_status="verified",
        )
        self.quotas = {
            "action_group_classifier": {
                "max_storage_bytes": 5 * 1024**3,
                "max_samples": 3,
                "warning_threshold": 0.8,
                "minimum_free_bytes": 0,
            }
        }
        self.media = SyntheticMedia()
        for frame_index, timestamp_ms in enumerate((500, 1200, 2400)):
            expected_frame_path = self.root / f"expected-frame-{frame_index}.jpg"
            self.media._frame(frame_index).save(
                expected_frame_path,
                format="JPEG",
                quality=95,
            )
            frame_sha256 = sha256_file(expected_frame_path)
            self.database.connection.execute(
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
                    frame_sha256,
                ),
            )
        self.database.connection.commit()

    def tearDown(self):
        self.database.close()
        self.temporary.cleanup()

    def _seed_complete_action_dataset(self, dataset_root: Path) -> None:
        collector = ActionSampleCollectionService(
            self.database, self.media, dataset_root, self.quotas
        )
        candidates = collector._candidates
        source_records = {}
        for split in ("train", "validation"):
            source_id = f"{split}-source"
            source_path = self.root / f"{source_id}.mp4"
            source_path.write_bytes(f"synthetic-{split}-source".encode())
            source_sha = sha256_file(source_path)
            self.database.create_source_video(
                source_id,
                "dataset",
                str(source_path),
                metadata={"path": str(source_path), "sha256": source_sha},
            )
            source_records[split] = (source_id, source_path, source_sha)

        for split in ("train", "validation"):
            source_id, _, source_sha = source_records[split]
            for class_index, action_class in enumerate(ACTION_CLASSES):
                tag_code = candidates[action_class][0]
                clip_id = f"clip-{split}-{class_index}"
                annotation_id = f"label-{split}-{class_index}"
                self.database.create_clip(
                    clip_id, "dataset", source_id, 0, 3000
                )
                self.database.create_annotation(
                    annotation_id,
                    clip_id,
                    1,
                    self.taxonomy_version,
                    [{"code": tag_code, "attributes": []}],
                    [],
                    review_state="confirmed",
                    origin="user_created",
                    review_status="verified",
                )

                evidence = []
                frame_annotations = []
                for frame_index, timestamp_ms in enumerate((500, 1200, 2400)):
                    frame_id = f"detection-{split}-{class_index}-{frame_index}"
                    frame_sha = hashlib.sha256(
                        f"{source_id}:{class_index}:{frame_index}".encode()
                    ).hexdigest()
                    evidence.append(
                        {
                            "frame_annotation_id": frame_id,
                            "timestamp_ms": timestamp_ms,
                            "frame_index": frame_index,
                            "source_frame_sha256": frame_sha,
                            "timestamp_method": "synthetic_pts",
                        }
                    )
                    frame_annotations.append(
                        (
                            frame_id,
                            timestamp_ms,
                            frame_index,
                            frame_sha,
                        )
                    )
                for frame_id, timestamp_ms, frame_index, frame_sha in frame_annotations:
                    self.database.connection.execute(
                        """
                        INSERT INTO frame_annotations(
                            id, annotation_dataset_id, source_video_id, clip_id,
                            timestamp_ms, frame_width, frame_height, class_id, class_code,
                            bbox_json, origin, review_status, actor, frame_index,
                            source_frame_sha256, timestamp_method
                        ) VALUES (?, 'dataset', ?, ?, ?, 64, 64, 7,
                                  'action_event', '[0, 0, 64, 64]',
                                  'user_created', 'verified', 'reviewer', ?,
                                  ?, 'synthetic_pts')
                        """,
                        (
                            frame_id,
                            source_id,
                            clip_id,
                            timestamp_ms,
                            frame_index,
                            frame_sha,
                        ),
                    )
                group_id = f"group-{split}-{class_index}"
                evidence_ids = [item["frame_annotation_id"] for item in evidence]
                samples = []
                for frame_index, item in enumerate(evidence):
                    seed = hashlib.sha256(
                        f"{split}:{class_index}:{frame_index}".encode()
                    ).digest()
                    pixel_bytes = (
                        seed * ((64 * 64 * 3 + len(seed) - 1) // len(seed))
                    )[: 64 * 64 * 3]
                    image = Image.frombytes(
                        "RGB", (64, 64), pixel_bytes
                    )
                    buffer = io.BytesIO()
                    image.save(buffer, format="JPEG", quality=95)
                    crop_bytes = buffer.getvalue()
                    crop_sha = hashlib.sha256(crop_bytes).hexdigest()
                    metadata = {
                        "sample_contract": "reviewed_action_frame_v1",
                        "sample_group_id": group_id,
                        "sample_group_frame_ids": evidence_ids,
                        "source_video_id": source_id,
                        "source_sha256": source_sha,
                        "annotation_dataset_id": "dataset",
                        "clip_id": clip_id,
                        "clip_revision": 1,
                        "clip_start_ms": 0,
                        "clip_end_ms": 3000,
                        "split": split,
                        "review_status": "verified",
                        "annotation_id": annotation_id,
                        "annotation_revision": 1,
                        "annotation_review_status": "verified",
                        "annotation_origin": "user_created",
                        "taxonomy_version_id": self.taxonomy_version,
                        "main_tags": [{"code": tag_code, "attributes": []}],
                        "action_class": action_class,
                        "class_map": collector.builder.class_map(),
                        "class_map_version": ACTION_CLASS_MAP_VERSION,
                        "class_map_sha256": collector.builder.class_map_sha256(),
                        "frame_annotation_id": item["frame_annotation_id"],
                        "frame_annotation_ids": evidence_ids,
                        "frame_evidence": evidence,
                        "timestamp_ms": item["timestamp_ms"],
                        "frame_index": item["frame_index"],
                        "timestamp_method": "synthetic_pts",
                        "frame_width": 64,
                        "frame_height": 64,
                        "origin": "user_created",
                        "crop_provenance": {
                            "input_contract": "verified_action_event_bbox_v1",
                            "source_frame_sha256": item["source_frame_sha256"],
                            "frame_index": item["frame_index"],
                            "timestamp_method": "synthetic_pts",
                            "bbox_xyxy": [0, 0, 64, 64],
                            "frame_width": 64,
                            "frame_height": 64,
                            "crop_sha256": crop_sha,
                            "color_format": "BGR",
                        },
                    }
                    samples.append(
                        (
                            f"sample-{split}-{class_index}-{frame_index}",
                            {"image": crop_bytes},
                            metadata,
                        )
                    )
                collector.builder.add_sample_group_automatically(group_id, samples)
        self.database.connection.commit()

    def _collect_test_action_group(self, dataset_root: Path | None = None):
        root = dataset_root or self.root / "managed-datasets"
        collector = ActionSampleCollectionService(
            self.database, self.media, root, self.quotas
        )
        result = collector.collect_clip("clip")
        self.assertEqual(result["status"], "collected")
        self.assertEqual(result["sample_count"], 3)
        return collector, result

    @staticmethod
    def _accepted_action_sample_snapshot(builder, version="v1"):
        root = builder._existing_version_root(version)
        manifest = builder._read_manifest(root / "manifest.json")
        entries = json.loads(json.dumps(manifest["samples"]))
        files = {
            entry["sample_id"]: (
                root / "samples" / entry["sample_id"]
                / entry["files"]["image"]["path"]
            ).read_bytes()
            for entry in entries
        }
        return entries, files

    def _replacement_action_group(self, builder, group_id):
        entries, _ = self._accepted_action_sample_snapshot(builder)
        sample_ids = [f"{group_id}-{index}" for index in range(len(entries))]
        samples = []
        for index, entry in enumerate(entries):
            image = Image.new("RGB", (64, 64), (30 + index, 80 + index, 130 + index))
            output = io.BytesIO()
            image.save(output, format="JPEG", quality=94)
            crop_bytes = output.getvalue()
            metadata = json.loads(json.dumps(entry["metadata"]))
            metadata["sample_group_id"] = group_id
            metadata["crop_provenance"]["crop_sha256"] = hashlib.sha256(
                crop_bytes
            ).hexdigest()
            samples.append(
                (sample_ids[index], {"image": crop_bytes}, metadata)
            )
        return samples

    @staticmethod
    def _filesystem_snapshot(root: Path):
        return {
            path.relative_to(root).as_posix():
                path.read_bytes() if path.is_file() else None
            for path in root.rglob("*")
        }

    def test_accepted_action_samples_survive_public_quota_rotation(self):
        collector, _ = self._collect_test_action_group()
        builder = collector.builder
        original_entries, original_files = self._accepted_action_sample_snapshot(
            builder
        )
        results = builder.add_sample_group_automatically(
            "replacement-group", self._replacement_action_group(
                builder, "replacement-group"
            )
        )

        self.assertEqual({result["version"] for result in results}, {"v2"})
        self.assertEqual(builder.list_versions(), ["v1", "v2"])
        self.assertEqual(builder.version_state("v1"), "finalized")
        self.assertEqual(builder.version_state("v2"), "collecting")
        final_entries, final_files = self._accepted_action_sample_snapshot(
            builder, "v1"
        )
        self.assertEqual(final_entries, original_entries)
        self.assertEqual(final_files, original_files)
        self.assertEqual(
            [version for version in builder.list_versions()
             if builder.version_state(version) == "collecting"],
            ["v2"],
        )
        self.assertFalse((builder.task_root / ".action-rotation.json").exists())
        self.assertEqual(
            list(builder.task_root.glob(".action-rotation-*.stage")), []
        )
        self.assertTrue((builder.task_root / ".locks" / "rotation.lock").is_file())
        self.assertFalse(
            (builder.task_root / ".locks" / "yolo-export.lock").exists()
        )

    def test_finalized_action_rejects_public_single_and_group_mutations(self):
        collector, _ = self._collect_test_action_group()
        builder = collector.builder
        manifest_path = builder.task_root / "v1" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["state"] = "finalized"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        before = self._filesystem_snapshot(builder.task_root)

        with self.assertRaisesRegex(ValueError, "finalized"):
            builder.add_sample("v1", "rejected-single", {"image": b"not-an-image"}, {})
        with self.assertRaisesRegex(ValueError, "finalized"):
            builder.add_sample_group_automatically(
                "rejected-group",
                self._replacement_action_group(builder, "rejected-group"),
            )

        self.assertEqual(self._filesystem_snapshot(builder.task_root), before)

    def test_accepted_action_samples_survive_failed_rotation_and_quota_recovery(self):
        collector, _ = self._collect_test_action_group()
        builder = collector.builder
        original_entries, original_files = self._accepted_action_sample_snapshot(
            builder
        )

        original_mkdir = Path.mkdir

        def fail_rotation_stage(path, *args, **kwargs):
            if path.name.startswith(".action-rotation-") and path.name.endswith(
                ".stage"
            ):
                raise OSError("injected staging directory failure")
            return original_mkdir(path, *args, **kwargs)

        with patch.object(Path, "mkdir", new=fail_rotation_stage):
            with self.assertRaisesRegex(OSError, "staging directory"):
                builder.create_next_version(approved=True)
        entries, files = self._accepted_action_sample_snapshot(builder)
        self.assertEqual(entries, original_entries)
        self.assertEqual(files, original_files)
        self.assertEqual(builder.version_state("v1"), "collecting")
        self.assertFalse((builder.task_root / ".action-rotation.json").exists())

        with patch.object(
            builder, "_write_initial_manifest_locked",
            side_effect=OSError("injected staged manifest failure"),
        ):
            with self.assertRaisesRegex(OSError, "staged manifest"):
                builder.create_next_version(approved=True)
        entries, files = self._accepted_action_sample_snapshot(builder)
        self.assertEqual(entries, original_entries)
        self.assertEqual(files, original_files)
        self.assertEqual(builder.version_state("v1"), "collecting")
        self.assertFalse((builder.task_root / ".action-rotation.json").exists())

        write_manifest = builder._write_manifest_file

        def fail_old_finalization(root, manifest, **kwargs):
            if root.name == "v1" and manifest.get("state") == "finalized":
                raise OSError("injected old manifest failure")
            return write_manifest(root, manifest, **kwargs)

        with patch.object(
            builder, "_write_manifest_file", new=fail_old_finalization
        ):
            with self.assertRaisesRegex(OSError, "old manifest"):
                builder.create_next_version(approved=True)
        entries, files = self._accepted_action_sample_snapshot(builder)
        self.assertEqual(entries, original_entries)
        self.assertEqual(files, original_files)
        self.assertEqual(builder.version_state("v1"), "collecting")
        self.assertFalse((builder.task_root / ".action-rotation.json").exists())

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

        entries, files = self._accepted_action_sample_snapshot(builder)
        self.assertEqual(entries, original_entries)
        self.assertEqual(files, original_files)
        self.assertEqual(builder.version_state("v1"), "finalized")
        builder.quota = DatasetQuota(5 * 1024**3, 3, 0.8, 10**15)
        blocked_state = self._filesystem_snapshot(builder.task_root)
        for _ in range(2):
            with self.assertRaises(InsufficientDatasetSpace):
                with builder._task_rotation_lock():
                    pass
            self.assertEqual(
                self._filesystem_snapshot(builder.task_root), blocked_state
            )
            entries, files = self._accepted_action_sample_snapshot(builder)
            self.assertEqual(entries, original_entries)
            self.assertEqual(files, original_files)

        builder.quota = DatasetQuota(5 * 1024**3, 3, 0.8, 0)
        with builder._task_rotation_lock():
            pass
        entries, files = self._accepted_action_sample_snapshot(builder)
        self.assertEqual(entries, original_entries)
        self.assertEqual(files, original_files)
        self.assertEqual(builder.version_state("v1"), "finalized")
        self.assertEqual(builder.version_state("v2"), "collecting")
        self.assertFalse((builder.task_root / ".action-rotation.json").exists())
        with builder._task_rotation_lock():
            pass
        self.assertEqual(builder.list_versions(), ["v1", "v2"])
        entries, files = self._accepted_action_sample_snapshot(builder)
        self.assertEqual(entries, original_entries)
        self.assertEqual(files, original_files)

    def _export_snapshot_for_action_collection(self, *, review_status="verified",
                                               review_state="confirmed",
                                               source_sha256=None):
        annotation = self.database.latest_annotation("clip")
        return ClipExportSnapshot(
            clip_id="clip",
            clip_revision=1,
            source_video_id="source",
            source_path=str(self.source_path),
            source_sha256=self.source_sha if source_sha256 is None else source_sha256,
            start_ms=0,
            end_ms=3000,
            annotation_revision_id=annotation["id"],
            annotation_revision=int(annotation["revision"]),
            final_tag="fuck_pussy",
            annotation={
                "main_tags": [{"code": "fuck_pussy", "attributes": []}],
                "sub_tags": [],
                "modifier_metadata": {},
                "origin": "user_created",
                "review_status": review_status,
                "created_at": annotation["created_at"],
            },
            annotation_dataset_id="dataset",
            taxonomy_version_id=self.taxonomy_version,
            review_state=review_state,
        )

    def test_action_collection_accepts_real_export_snapshot_and_is_idempotent(self):
        self.database.set_clip_workflow_status("clip", "approved")
        snapshot = self._export_snapshot_for_action_collection()
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )

        collected = collector.collect_clip("clip", snapshot=snapshot)
        self.assertEqual(collected["status"], "collected")
        self.assertEqual(collected["sample_count"], 3)
        self.assertEqual(collected["already_present_count"], 0)
        self.assertTrue(collected["persistence_verified"])

        persisted = self.database.connection.execute(
            """
            SELECT sample_id, version, frame_annotation_id, image_path, image_sha256
            FROM managed_action_samples ORDER BY frame_annotation_id
            """
        ).fetchall()
        self.assertEqual(len(persisted), 3)
        manifest_path = (
            self.root
            / "managed-datasets"
            / "action_group_classifier"
            / "v1"
            / "manifest.json"
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_samples = {
            sample["sample_id"]: sample for sample in manifest["samples"]
        }
        for row in persisted:
            sample = manifest_samples[row["sample_id"]]
            sample_root = manifest_path.parent / "samples" / row["sample_id"]
            image_path = self.root / "managed-datasets" / row["image_path"]
            self.assertTrue((sample_root / "sample.json").is_file())
            self.assertTrue(image_path.is_file())
            self.assertEqual(sha256_file(image_path), row["image_sha256"])
            self.assertEqual(
                json.loads((sample_root / "sample.json").read_text(encoding="utf-8")),
                sample,
            )

        repeated = collector.collect_clip("clip", snapshot=snapshot)
        self.assertEqual(repeated["status"], "already_collected")
        self.assertEqual(repeated["sample_count"], 0)
        self.assertEqual(repeated["already_present_count"], 3)
        self.assertTrue(repeated["persistence_verified"])
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM managed_action_samples"
            ).fetchone()[0],
            3,
        )

    def test_missing_persisted_crop_cannot_be_reported_as_already_collected(self):
        self.database.set_clip_workflow_status("clip", "approved")
        snapshot = self._export_snapshot_for_action_collection()
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )
        collector.collect_clip("clip", snapshot=snapshot)
        row = self.database.connection.execute(
            "SELECT image_path FROM managed_action_samples LIMIT 1"
        ).fetchone()
        missing_path = self.root / "managed-datasets" / row["image_path"]
        missing_path.unlink()

        with self.assertRaisesRegex(DatasetBuildError, "files are incomplete"):
            collector.collect_clip("clip", snapshot=snapshot)

    def test_ineligible_action_annotation_publishes_no_samples(self):
        mapped_tags = {
            tag
            for tags in ActionSampleCollectionService(
                self.database,
                self.media,
                self.root / "managed-datasets",
                self.quotas,
            )._candidates.values()
            for tag in tags
        }
        non_action_tag = next(
            code
            for code, definition in self.taxonomy.main_definitions.items()
            if definition.get("status") == "active" and code not in mapped_tags
        )
        self.database.create_annotation(
            "non-action-label",
            "clip",
            2,
            self.taxonomy_version,
            [{"code": non_action_tag, "attributes": []}],
            [],
            review_state="confirmed",
            origin="user_created",
            review_status="verified",
        )
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )

        result = collector.collect_clip("clip")

        self.assertEqual(result["status"], "ineligible")
        self.assertEqual(
            result["reason"], "main_tags_do_not_map_unambiguously"
        )
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM managed_action_samples"
            ).fetchone()[0],
            0,
        )
        self.assertEqual(collector.builder.list_versions(), [])

    def test_action_collection_rejects_snapshot_source_hash_mismatch(self):
        self.database.set_clip_workflow_status("clip", "approved")
        snapshot = self._export_snapshot_for_action_collection(
            source_sha256="0" * 64
        )
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )
        with self.assertRaisesRegex(ValueError, "differs from the export snapshot"):
            collector.collect_clip("clip", snapshot=snapshot)
        self.assertEqual(collector.builder.list_versions(), [])

    def test_action_collection_rejects_missing_or_invalid_snapshot_source_hash(self):
        self.database.set_clip_workflow_status("clip", "approved")
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )
        for invalid_hash in (None, "short"):
            snapshot = self._export_snapshot_for_action_collection(
                source_sha256=(
                    self.source_sha if invalid_hash is None else invalid_hash
                )
            )
            if invalid_hash is None:
                snapshot = replace(snapshot, source_sha256=None)
            with self.assertRaisesRegex(ValueError, "missing or invalid"):
                collector.collect_clip("clip", snapshot=snapshot)

    def test_action_collection_rejects_unverified_snapshot_review_state(self):
        self.database.set_clip_workflow_status("clip", "approved")
        snapshot = self._export_snapshot_for_action_collection(
            review_status="unverified",
            review_state="needs_review",
        )
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )
        result = collector.collect_clip("clip", snapshot=snapshot)
        self.assertEqual(result["status"], "waiting")
        self.assertEqual(result["reason"], "clip_annotation_not_human_verified")

    def test_collection_requires_three_distinct_verified_frames_and_is_idempotent(self):
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )
        waiting = collector.collect_clip("clip")
        self.assertEqual(waiting["status"], "collected")
        self.assertEqual(waiting["sample_count"], 3)
        self.assertEqual(waiting["action_class"], "action_group_intercourse")

        repeated = collector.collect_clip("clip")
        self.assertEqual(repeated["status"], "already_collected")
        builder = collector.builder
        report = builder.validate_all_versions()
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(builder.list_versions(), ["v1"])
        database_hash = sha256_file(self.database.db_path)
        read_only_connection = sqlite3.connect(
            self.database.db_path.resolve().as_uri() + "?mode=ro",
            uri=True,
        )
        read_only_connection.row_factory = sqlite3.Row
        try:
            audit = audit_managed_datasets(
                self.root / "managed-datasets",
                read_only_connection,
            )
        finally:
            read_only_connection.close()
        self.assertTrue(
            audit["tasks"]["action_group_classifier"]["versions"]["v1"]["valid"]
        )
        self.assertEqual(sha256_file(self.database.db_path), database_hash)
        samples = []
        for version in builder.list_versions():
            manifest = builder._read_manifest(
                builder._existing_version_root(version) / "manifest.json"
            )
            samples.extend(manifest["samples"])
        self.assertEqual(len(samples), 3)
        self.assertEqual(
            {
                sample["metadata"]["frame_annotation_id"] for sample in samples
            },
            {"frame-0", "frame-1", "frame-2"},
        )
        sample = samples[0]
        with self.assertRaisesRegex(
            ValueError, "complete three-crop publication group"
        ):
            builder.add_sample(
                "v1",
                "bypass-group-commit",
                {
                    "image": (
                        builder._existing_version_root("v1")
                        / "samples"
                        / sample["sample_id"]
                        / sample["files"]["image"]["path"]
                    )
                },
                sample["metadata"],
            )

    def test_failed_frame_decode_never_publishes_an_action_training_sample(self):
        class FailingMedia(SyntheticMedia):
            def extract_frame(
                self, _source_path, timestamp_ms, _output_path, *, source_metadata=None
            ):
                del source_metadata
                raise MediaError(
                    "synthetic decoder failure "
                    f"at requested timestamp {timestamp_ms} ms"
                )

        dataset_root = self.root / "managed-datasets"
        collector = ActionSampleCollectionService(
            self.database,
            FailingMedia(),
            dataset_root,
            self.quotas,
        )

        with self.assertRaisesRegex(MediaError, "synthetic decoder failure"):
            collector.collect_clip("clip")

        self.assertEqual(collector.builder.list_versions(), [])
        self.assertFalse(
            (dataset_root / "action_group_classifier").exists()
        )

    def test_collection_rejects_explicitly_proposed_or_rejected_clips(self):
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )
        for status in ("proposed", "rejected"):
            self.database.set_clip_workflow_status("clip", status)
            result = collector.collect_clip("clip")
            self.assertEqual(result["status"], "waiting")
            self.assertEqual(result["reason"], "clip_workflow_not_approved")
            self.assertEqual(collector.builder.list_versions(), [])

        self.database.set_clip_workflow_status("clip", "approved")
        result = collector.collect_clip("clip")
        self.assertEqual(result["status"], "collected")
        self.assertEqual(result["sample_count"], 3)

    def test_collection_requires_confirmed_human_clip_annotation(self):
        self.database.create_annotation(
            "unconfirmed-label",
            "clip",
            2,
            self.taxonomy_version,
            [{"code": "fuck_pussy", "attributes": []}],
            [],
            review_state="needs_review",
            origin="user_created",
            review_status="verified",
        )
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )

        result = collector.collect_clip("clip")

        self.assertEqual(result["status"], "waiting")
        self.assertEqual(result["reason"], "clip_annotation_not_human_verified")
        self.assertEqual(collector.builder.list_versions(), [])

    def test_duplicate_annotations_for_one_source_frame_count_once(self):
        self.database.connection.execute(
            """
            INSERT INTO frame_annotations(
                id, annotation_dataset_id, source_video_id, clip_id,
                timestamp_ms, frame_width, frame_height, class_id, class_code,
                bbox_json, origin, review_status, actor, frame_index,
                source_frame_sha256, timestamp_method
            ) SELECT 'frame-0-duplicate', annotation_dataset_id, source_video_id,
                     clip_id, timestamp_ms, frame_width, frame_height, class_id,
                     class_code, bbox_json, origin, review_status, actor, frame_index,
                     source_frame_sha256, timestamp_method
              FROM frame_annotations WHERE id = 'frame-0'
            """
        )
        self.database.connection.commit()
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )

        result = collector.collect_clip("clip")

        self.assertEqual(result["status"], "collected")
        self.assertEqual(result["sample_count"], 3)
        self.assertEqual(
            set(result["selected_frame_annotation_ids"]),
            {"frame-0", "frame-1", "frame-2"},
        )

    def test_near_duplicate_crops_are_not_selected_as_an_action_group(self):
        candidates = [
            {"frame_info": {"timestamp_ms": 0}, "perceptual_hash": 0},
            {"frame_info": {"timestamp_ms": 600}, "perceptual_hash": 1},
            {"frame_info": {"timestamp_ms": 1200}, "perceptual_hash": 255},
        ]

        self.assertIsNone(ActionSampleCollectionService._select_frame_group(candidates))

    def test_action_group_publication_rolls_back_all_crops_on_manifest_failure(self):
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )
        collector.builder.create_initial_version()
        manifest_path = collector.builder._existing_version_root("v1") / "manifest.json"
        original_manifest = manifest_path.read_bytes()

        with patch.object(
            collector.builder,
            "_write_manifest",
            side_effect=OSError("simulated group commit failure"),
        ):
            with self.assertRaisesRegex(OSError, "simulated group commit failure"):
                collector.collect_clip("clip")

        self.assertEqual(manifest_path.read_bytes(), original_manifest)
        samples_root = collector.builder._existing_version_root("v1") / "samples"
        self.assertEqual(list(samples_root.iterdir()), [])
        self.assertEqual(collector.builder.validate_version("v1")["sample_count"], 0)

    def test_incomplete_action_group_recovery_preserves_orphans_without_manifesting_them(self):
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )
        collector.collect_clip("clip")
        version_root = collector.builder._existing_version_root("v1")
        manifest_path = version_root / "manifest.json"
        manifest = collector.builder._read_manifest(manifest_path)
        sample_ids = [sample["sample_id"] for sample in manifest["samples"]]
        for sample_id in sample_ids[1:]:
            shutil.rmtree(version_root / "samples" / sample_id)
        manifest["samples"] = []
        manifest["sample_count"] = 0
        manifest["training_ready"] = False
        with (
            collector.builder._task_rotation_lock(),
            collector.builder._version_lock("v1"),
        ):
            collector.builder._write_manifest(version_root, manifest)

        result = collector.builder.recover_incomplete_samples("v1")

        self.assertEqual(result["recovered"], [])
        self.assertTrue(any("incomplete Action publication group" in error for error in result["errors"]))
        self.assertTrue((version_root / "samples" / sample_ids[0]).is_dir())
        self.assertEqual(
            collector.builder._read_manifest(manifest_path)["sample_count"],
            0,
        )

    def test_historical_samples_remain_valid_but_are_excluded_after_clip_revision(self):
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )
        collector.collect_clip("clip")
        original_samples = {}
        for version in collector.builder.list_versions():
            version_root = collector.builder._existing_version_root(version)
            manifest = collector.builder._read_manifest(version_root / "manifest.json")
            for sample in manifest["samples"]:
                original_samples[sample["sample_id"]] = sample["metadata"]

        self.database.revise_clip("clip", 1000, 3500)

        validation = collector.builder.validate_all_versions()
        self.assertTrue(validation["valid"], validation["errors"])
        for version in collector.builder.list_versions():
            version_root = collector.builder._existing_version_root(version)
            manifest = collector.builder._read_manifest(version_root / "manifest.json")
            for sample in manifest["samples"]:
                self.assertEqual(
                    sample["metadata"],
                    original_samples[sample["sample_id"]],
                )
        report = ActionCNNTrainingService(
            self.database,
            self.root / "managed-datasets",
            self.quotas,
            candidate_root=self.root / "candidates",
        ).validate_training_data()
        self.assertEqual(report["sample_count"], 0)
        self.assertEqual(report["stale_sample_count"], 3)

    def test_historical_samples_are_excluded_after_annotation_revision(self):
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )
        collector.collect_clip("clip")
        self.database.create_annotation(
            "revised-label",
            "clip",
            2,
            self.taxonomy_version,
            [{"code": "fuck_pussy", "attributes": []}],
            [],
            review_state="confirmed",
            origin="user_corrected",
            review_status="verified",
            supersedes_id="verified-label",
        )

        report = ActionCNNTrainingService(
            self.database,
            self.root / "managed-datasets",
            self.quotas,
            candidate_root=self.root / "candidates",
        ).validate_training_data()

        self.assertEqual(report["sample_count"], 0)
        self.assertEqual(report["stale_sample_count"], 3)

    def test_superseded_action_frame_is_excluded_from_training(self):
        collector = ActionSampleCollectionService(
            self.database,
            self.media,
            self.root / "managed-datasets",
            self.quotas,
        )
        collector.collect_clip("clip")
        self.database.connection.execute(
            """
            INSERT INTO frame_annotations(
                id, annotation_dataset_id, source_video_id, clip_id,
                timestamp_ms, frame_width, frame_height, class_id, class_code,
                bbox_json, origin, review_status, actor, frame_index,
                source_frame_sha256, timestamp_method, supersedes_id
            ) SELECT 'frame-0-corrected', annotation_dataset_id, source_video_id,
                     clip_id, timestamp_ms, frame_width, frame_height, class_id,
                     class_code, bbox_json, 'user_corrected', 'verified',
                     'reviewer', frame_index, source_frame_sha256,
                     timestamp_method, id
              FROM frame_annotations WHERE id = 'frame-0'
            """
        )
        self.database.connection.commit()

        report = ActionCNNTrainingService(
            self.database,
            self.root / "managed-datasets",
            self.quotas,
            candidate_root=self.root / "candidates",
        ).validate_training_data()

        self.assertEqual(report["sample_count"], 0)
        self.assertEqual(report["stale_sample_count"], 1)
        self.assertEqual(len(report["incomplete_groups"]), 1)

    def test_empty_managed_action_root_is_not_training_ready(self):
        service = ActionCNNTrainingService(
            self.database,
            self.root / "managed-datasets",
            self.quotas,
            candidate_root=self.root / "candidates",
        )
        report = service.validate_training_data()
        self.assertFalse(report["training_ready"])
        self.assertEqual(report["sample_count"], 0)
        self.assertEqual(set(report["missing_train_classes"]), set(ACTION_CLASSES))
        self.assertFalse((self.root / "candidates").exists())

    def test_all_nine_classes_in_both_splits_train_and_activate_a_candidate(self):
        dataset_root = self.root / "ready-datasets"
        self._seed_complete_action_dataset(dataset_root)
        candidate_root = self.root / "ai" / "models" / "candidates" / "action"
        service = ActionCNNTrainingService(
            self.database,
            dataset_root,
            {
                "action_group_classifier": {
                    "max_storage_bytes": 5 * 1024**3,
                    "max_samples": 100,
                    "warning_threshold": 0.8,
                    "minimum_free_bytes": 0,
                }
            },
            candidate_root=candidate_root,
        )

        report = service.validate_training_data()

        self.assertTrue(report["training_ready"], report["training_readiness_reasons"])
        self.assertEqual(report["sample_count"], 54)
        self.assertEqual(
            set(report["missing_train_classes"]),
            set(),
        )
        self.assertEqual(
            set(report["missing_validation_classes"]),
            set(),
        )
        self.assertEqual(report["source_split_count"], 2)

        baseline_checkpoint = self.root / MODEL_REGISTRY["action"].checkpoint
        baseline_class_map = self.root / MODEL_REGISTRY["action"].class_map
        baseline_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        baseline_checkpoint.write_bytes(b"shipped baseline")
        baseline_class_map.write_text(
            json.dumps(
                {name: index for name, index in ACTION_CLASSES.items()},
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        baseline_class_map_bytes = baseline_class_map.read_bytes()
        import torch
        from torch import nn

        class TinyActionModel(nn.Module):
            def __init__(self, class_count):
                super().__init__()
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
                self.classifier = nn.Linear(3, class_count)

            def forward(self, inputs):
                return self.classifier(self.pool(inputs).flatten(1))

        with patch(
            "ai.cnn.cnn_model.create_pytorch_model",
            side_effect=TinyActionModel,
        ):
            cancel_event = threading.Event()
            cancel_event.set()
            with self.assertRaises(InterruptedError):
                service.train_candidate(
                    epochs=1,
                    batch_size=8,
                    cancel_event=cancel_event,
                )
            self.assertEqual(list(candidate_root.iterdir()), [])
            candidate = service.train_candidate(epochs=1, batch_size=8)
        metadata_path = Path(candidate["path"]) / "candidate.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["class_map_version"], ACTION_CLASS_MAP_VERSION)
        self.assertEqual(len(metadata["sample_provenance"]), 54)
        self.assertEqual(baseline_checkpoint.read_bytes(), b"shipped baseline")

        with (
            patch("clip_labeler.action_training.application_root", return_value=self.root),
            patch("ai.model_registry.application_root", return_value=self.root),
        ):
            activation = ActionModelActivationService()
            state = activation.activate(candidate["candidate_id"])
            self.assertEqual(
                MODEL_REGISTRY["action"].resolved_checkpoint(),
                Path(candidate["path"]) / "checkpoint.pth",
            )
            original_metadata = metadata_path.read_bytes()
            metadata_path.write_bytes(original_metadata + b" ")
            with self.assertRaisesRegex(ValueError, "hashes differ"):
                MODEL_REGISTRY["action"].resolved_checkpoint()
            metadata_path.write_bytes(original_metadata)
            activation.deactivate()
            self.assertEqual(
                MODEL_REGISTRY["action"].resolved_checkpoint(),
                baseline_checkpoint,
            )
        self.assertEqual(state["class_map_version"], ACTION_CLASS_MAP_VERSION)
        self.assertEqual(baseline_checkpoint.read_bytes(), b"shipped baseline")
        self.assertEqual(baseline_class_map.read_bytes(), baseline_class_map_bytes)

    def test_cross_version_source_split_leakage_is_rejected(self):
        builder = ActionGroupClassifierDatasetBuilder(
            self.root / "split-fixture",
            DatasetQuota(5 * 1024**3, 10, 0.8, 0),
            database=self.database,
        )
        first_root = builder.create_initial_version()
        first_manifest = builder._read_manifest(first_root / "manifest.json")
        first_manifest["samples"] = [
            {
                "sample_id": "sample-v1",
                "metadata": {
                    "source_sha256": "a" * 64,
                    "split": "train",
                    "action_class": "action_group_intercourse",
                },
                "files": {"image": {"sha256": "1" * 64}},
            }
        ]
        first_manifest["sample_count"] = 1
        with builder._task_rotation_lock(), builder._version_lock("v1"):
            builder._write_manifest(first_root, first_manifest)

        second_root = builder.create_next_version(approved=True)
        second_manifest = builder._read_manifest(second_root / "manifest.json")
        second_manifest["samples"] = [
            {
                "sample_id": "sample-v2",
                "metadata": {
                    "source_sha256": "a" * 64,
                    "split": "validation",
                    "action_class": "action_group_intercourse",
                },
                "files": {"image": {"sha256": "2" * 64}},
            }
        ]
        second_manifest["sample_count"] = 1
        with builder._task_rotation_lock(), builder._version_lock("v2"):
            builder._write_manifest(second_root, second_manifest)

        with patch.object(
            builder,
            "validate_version",
            return_value={"valid": True},
        ):
            report = builder.validate_all_versions()
        self.assertFalse(report["valid"])
        self.assertTrue(
            any("Source video" in error for error in report["errors"])
        )

    def test_candidate_activation_is_atomic_and_resolves_only_the_action_checkpoint(self):
        candidate_id = uuid.uuid4().hex
        candidate_root = self.root / "ai" / "models" / "candidates" / "action" / candidate_id
        candidate_root.mkdir(parents=True)
        checkpoint = candidate_root / "checkpoint.pth"
        checkpoint.write_bytes(b"synthetic checkpoint bytes")
        class_map_path = candidate_root / "class_map.json"
        class_map = {name: index for name, index in ACTION_CLASSES.items()}
        class_map_path.write_text(
            json.dumps(class_map, sort_keys=True, indent=2), encoding="utf-8"
        )
        class_map_hash = sha256_file(class_map_path)
        checkpoint_hash = sha256_file(checkpoint)
        (candidate_root / "candidate.json").write_text(
            json.dumps(
                {
                    "format": "clip_labeler_action_cnn_candidate_v1",
                    "candidate_id": candidate_id,
                    "target_contract": ACTION_TARGET.contract(),
                    "class_map_file_sha256": class_map_hash,
                    "checkpoint_sha256": checkpoint_hash,
                    "validation": {
                        "status": "completed",
                        "all_classes_train_and_validation": True,
                        "metrics": {"validation_accuracy": 0.5},
                    },
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        baseline_checkpoint = self.root / "baseline.pth"
        baseline_checkpoint.write_bytes(b"existing active checkpoint")
        baseline_class_map = self.root / "baseline-class-map.json"
        baseline_class_map.write_bytes(b"existing active class map")
        activation_path = self.root / "ai" / "models" / "action_active.json"
        service = ActionModelActivationService(
            candidate_root=candidate_root.parent,
            activation_state_path=activation_path,
            baseline_checkpoint=baseline_checkpoint,
            baseline_class_map=baseline_class_map,
        )

        with patch("ai.model_registry.application_root", return_value=self.root):
            state = service.activate(candidate_id)
            resolved_checkpoint = MODEL_REGISTRY["action"].resolved_checkpoint()
            resolved_class_map = MODEL_REGISTRY["action"].resolved_class_map()

        self.assertEqual(state["candidate_id"], candidate_id)
        self.assertEqual(resolved_checkpoint, checkpoint)
        self.assertEqual(resolved_class_map, class_map_path)
        self.assertEqual(baseline_checkpoint.read_bytes(), b"existing active checkpoint")
        self.assertEqual(baseline_class_map.read_bytes(), b"existing active class map")
        self.assertEqual(service.activate(candidate_id), state)
        shipped_state = service.deactivate()
        self.assertEqual(shipped_state["active_model"], "shipped")
        self.assertIsNone(shipped_state["candidate_id"])
        self.assertEqual(shipped_state["history"][-1]["candidate_id"], candidate_id)
        with patch("ai.model_registry.application_root", return_value=self.root):
            action_spec = MODEL_REGISTRY["action"]
            if action_spec.class_map is None:
                self.fail("Action class map is not configured.")
            self.assertEqual(
                action_spec.resolved_checkpoint(),
                self.root / action_spec.checkpoint,
            )
            self.assertEqual(
                action_spec.resolved_class_map(),
                self.root / action_spec.class_map,
            )
        self.assertTrue(checkpoint.is_file())

    def test_candidate_artifact_tampering_is_rejected(self):
        candidate_id = uuid.uuid4().hex
        candidate_root = self.root / "candidates" / candidate_id
        candidate_root.mkdir(parents=True)
        checkpoint = candidate_root / "checkpoint.pth"
        checkpoint.write_bytes(b"valid")
        class_map_path = candidate_root / "class_map.json"
        class_map_path.write_text(
            json.dumps({name: index for name, index in ACTION_CLASSES.items()}),
            encoding="utf-8",
        )
        class_map_path.write_text(class_map_path.read_text() + " ", encoding="utf-8")
        metadata = {
            "format": "clip_labeler_action_cnn_candidate_v1",
            "candidate_id": candidate_id,
            "target_contract": ACTION_TARGET.contract(),
            "checkpoint_sha256": hashlib.sha256(b"valid").hexdigest(),
            "class_map_file_sha256": hashlib.sha256(
                class_map_path.read_bytes()
            ).hexdigest(),
            "validation": {
                "status": "completed",
                "all_classes_train_and_validation": True,
            },
        }
        service = ActionModelActivationService(
            candidate_root=candidate_root.parent,
            activation_state_path=self.root / "active.json",
            baseline_checkpoint=self.root / "baseline.pth",
            baseline_class_map=self.root / "baseline.json",
        )
        metadata["checkpoint_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hashes"):
            service._validate_candidate(candidate_root, metadata)


if __name__ == "__main__":
    unittest.main()
