import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from clip_labeler.support.model_registry import MODEL_REGISTRY
from clip_labeler.app import ClipLabelerWindow
from clip_labeler.db import DatasetDatabase
from clip_labeler.exports import (
    ClipExportSnapshot,
    ClipWebMExportService,
    TrainingDatasetService,
)
from clip_labeler.inference import ModelInferenceService
from clip_labeler.media import MediaError, MediaService, sha256_file
from clip_labeler.proposals import ProposalGenerationService
from clip_labeler.taxonomy import TaxonomyEngine
from clip_labeler.ui.taxonomy_widgets import AnnotationEditor
from clip_labeler.ui.video_workspace import ClipInspector
from clip_labeler.workflow import AnnotationService, ModelSuggestionService


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
VIDEO_A_NAME = (
    "Hot Teacher Fuckes Petite Intern - Macy Meadows, Lilly Hall - "
    "GirlfriendsFilms - Pornhub.com.mp4"
)
VIDEO_B_NAME = (
    "GIRLSWAY - Horny Gianna Dior and Candice dare Fuck their Taxi Driver "
    "Lilly Hall - Pornhub.com.mp4"
)


def sample_video(name):
    return REPOSITORY_ROOT / "samples" / name


class RealMediaIntegrationTests(unittest.TestCase):
    def setUp(self):
        try:
            self.media = MediaService()
        except MediaError as error:
            self.skipTest(f"FFmpeg/FFprobe are unavailable: {error}")
        self.video = sample_video(VIDEO_A_NAME)
        if not self.video.is_file():
            self.skipTest(f"Repository sample video is unavailable: {self.video.name}")
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temp_dir.name)

    def tearDown(self):
        if hasattr(self, "temp_dir"):
            self.temp_dir.cleanup()

    def test_sample_video_metadata_frame_decode_and_webm_clip_export(self):
        before_hash = sha256_file(self.video)
        metadata = self.media.probe_video(self.video)
        self.assertEqual(metadata["container"], "mov,mp4,m4a,3gp,3g2,mj2")
        self.assertEqual((metadata["width"], metadata["height"]), (1920, 1080))
        self.assertAlmostEqual(metadata["duration_ms"], 30016, delta=5)

        frame_path = self.output_dir / "decoded-frame.jpg"
        frame = self.media.extract_frame(self.video, 1120, frame_path)
        self.assertTrue(frame_path.is_file())
        self.assertEqual((frame["width"], frame["height"]), (1920, 1080))
        self.assertLessEqual(abs(frame["timestamp_ms"] - 1120), 40)
        self.assertNotEqual(frame["frame_sha256"], before_hash)

        output = self.output_dir / "normal-clip.webm"
        result = self.media.export_webm_clip(self.video, 1000, 3000, output)
        self.assertTrue(result["decoded"])
        self.assertEqual(result["container"], "webm")
        self.assertEqual(result["video_codec"], "vp9")
        self.assertEqual((result["width"], result["height"]), (1920, 1080))
        self.assertAlmostEqual(result["duration_seconds"], 2.0, delta=0.15)
        self.assertEqual(result["source_sha256"], before_hash)
        self.assertEqual(sha256_file(self.video), before_hash)

    def test_repository_image_is_opened_and_decoded(self):
        images = sorted((REPOSITORY_ROOT / "samples").rglob("*.jpg"))
        if not images:
            self.skipTest("Repository sample JPG is unavailable.")
        image_path = images[0]
        before_hash = sha256_file(image_path)
        metadata = self.media.probe_image(image_path)
        self.assertGreater(metadata["width"], 0)
        self.assertGreater(metadata["height"], 0)
        self.assertIn(metadata["format"], {"JPEG", "PNG", "WEBP"})
        self.assertEqual(sha256_file(image_path), before_hash)


class SyntheticBatchExportTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        repository_root = Path(__file__).resolve().parents[2]
        bundled_bin = repository_root / "ffmpeg-8.0-essentials_build" / "bin"
        ffmpeg = bundled_bin / "ffmpeg.exe"
        ffprobe = bundled_bin / "ffprobe.exe"
        if not ffmpeg.is_file():
            resolved = shutil.which("ffmpeg")
            ffmpeg = Path(resolved) if resolved else None
        if not ffprobe.is_file():
            resolved = shutil.which("ffprobe")
            ffprobe = Path(resolved) if resolved else None
        if ffmpeg is None or ffprobe is None or not ffmpeg.is_file() or not ffprobe.is_file():
            self.skipTest("FFmpeg/FFprobe are unavailable for synthetic WebM verification.")
        self.media = MediaService(ffmpeg_path=ffmpeg, ffprobe_path=ffprobe)
        self.source = self.temp_path / "synthetic_source.mkv"
        subprocess.run(
            [
                str(ffmpeg),
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x90:rate=10:duration=2",
                "-threads",
                "1",
                "-c:v",
                "ffv1",
                str(self.source),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.database = DatasetDatabase(self.temp_path / "synthetic.sqlite3")
        self.taxonomy = TaxonomyEngine()
        taxonomy = self.taxonomy
        taxonomy_version_id = f"{taxonomy.taxonomy_id}:v{taxonomy.taxonomy_version}"
        self.database.register_taxonomy_version(
            taxonomy_version_id,
            taxonomy.taxonomy_id,
            "v1",
            taxonomy.schema_version,
            taxonomy.taxonomy_snapshot(),
        )
        dataset_id = "synthetic-batch-export"
        self.database.create_annotation_dataset(
            dataset_id, "Synthetic batch export", taxonomy_version_id, status="active"
        )
        annotations = AnnotationService(self.database, taxonomy, self.media)
        imported = annotations.import_video(dataset_id, str(self.source))
        clip = annotations.create_clip(dataset_id, imported["id"], 0, 1000)
        self.clip_id = clip["id"]

    def tearDown(self):
        if hasattr(self, "database"):
            self.database.close()
        self.temp_dir.cleanup()

    def test_export_visual_boundaries_match_distinguishable_source_regions(self):
        import cv2

        regional_source = self.temp_path / "regional-source.mkv"
        self.media._run([
            self.media.ffmpeg_path,
            "-hide_banner",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:size=64x64:rate=10:duration=1",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:size=64x64:rate=10:duration=1",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0",
            "-pix_fmt",
            "rgb24",
            "-c:v",
            "ffv1",
            "-threads",
            "1",
            str(regional_source),
        ])

        red_output = self.temp_path / "red-region.webm"
        blue_output = self.temp_path / "blue-region.webm"
        self.media.export_webm_clip(regional_source, 0, 500, red_output)
        self.media.export_webm_clip(regional_source, 1000, 1500, blue_output)

        red_start = self.temp_path / "red-start.jpg"
        red_end = self.temp_path / "red-end.jpg"
        blue_start = self.temp_path / "blue-start.jpg"
        blue_end = self.temp_path / "blue-end.jpg"
        self.media.extract_frame(red_output, 100, red_start)
        self.media.extract_frame(red_output, 400, red_end)
        self.media.extract_frame(blue_output, 100, blue_start)
        self.media.extract_frame(blue_output, 400, blue_end)

        red_frames = [
            cv2.imread(str(red_start)),
            cv2.imread(str(red_end)),
        ]
        blue_frames = [
            cv2.imread(str(blue_start)),
            cv2.imread(str(blue_end)),
        ]
        for frame in red_frames:
            mean = frame.mean(axis=(0, 1))
            self.assertGreater(mean[2], mean[0] * 1.5)
        for frame in blue_frames:
            mean = frame.mean(axis=(0, 1))
            self.assertGreater(mean[0], mean[2] * 1.5)

    def test_export_interval_uses_source_region_and_rejects_excess_duration_mismatch(self):
        output = self.temp_path / "boundary-500ms.webm"
        result = self.media.export_webm_clip(
            self.source, 0, 500, output
        )
        self.assertAlmostEqual(result["duration_seconds"], 0.5, delta=0.2)

        output_frame = self.temp_path / "boundary-output.jpg"
        source_frame = self.temp_path / "boundary-source.jpg"
        self.media.extract_frame(self.source, 100, source_frame)
        self.media.extract_frame(output, 100, output_frame)
        self.assertTrue(output_frame.is_file())
        self.assertTrue(source_frame.is_file())

        mismatch_output = self.temp_path / "mismatch.webm"
        with patch.object(
            self.media,
            "probe_webm",
            return_value={
                "container": "webm",
                "duration_seconds": 1.0,
                "width": 160,
                "height": 90,
                "video_codec": "vp9",
                "audio_codecs": [],
            },
        ):
            with self.assertRaises(MediaError):
                self.media.export_webm_clip(
                    self.source, 0, 500, mismatch_output
                )
        self.assertFalse(mismatch_output.exists())

    def test_extract_frame_failures_are_distinguished_and_release_decoder(self):
        import cv2

        metadata = self.media.probe_video(self.source)

        class Capture:
            def __init__(self, *, reject_seek):
                self.reject_seek = reject_seek
                self.released = False

            def isOpened(self):
                return True

            def getBackendName(self):
                return "SYNTHETIC"

            def get(self, prop):
                return {
                    cv2.CAP_PROP_FRAME_WIDTH: 160,
                    cv2.CAP_PROP_FRAME_HEIGHT: 90,
                    cv2.CAP_PROP_FPS: 10,
                    cv2.CAP_PROP_FRAME_COUNT: 20,
                    cv2.CAP_PROP_POS_MSEC: 2000,
                    cv2.CAP_PROP_POS_FRAMES: 20,
                }.get(prop, 0)

            def set(self, _prop, _value):
                return not self.reject_seek

            def read(self):
                return False, None

            def release(self):
                self.released = True

        for reject_seek, expected_stage in ((True, "seek"), (False, "read")):
            with self.subTest(failure_stage=expected_stage):
                capture = Capture(reject_seek=reject_seek)
                output = self.temp_path / f"{expected_stage}-failure.jpg"
                with patch("cv2.VideoCapture", return_value=capture):
                    with self.assertRaises(MediaError) as raised:
                        self.media.extract_frame(
                            self.source,
                            100,
                            output,
                            source_metadata=metadata,
                        )

                diagnostic = json.loads(str(raised.exception).split(": ", 1)[1])
                self.assertEqual(diagnostic["failure_stage"], expected_stage)
                self.assertEqual(diagnostic["decoder_backend"], "SYNTHETIC")
                self.assertEqual(diagnostic["requested_timestamp_ms"], 100)
                self.assertEqual(diagnostic["metadata"]["frame_count"], 20)
                self.assertEqual(diagnostic["retries"], 0)
                self.assertFalse(diagnostic["end_of_file"])
                if expected_stage == "read":
                    self.assertTrue(diagnostic["eof_suspected"])
                self.assertFalse(output.exists())
                self.assertTrue(capture.released)

    def test_only_and_ignore_modifiers_export_content_tag_without_unannotated(self):
        taxonomy = TaxonomyEngine()
        annotations = AnnotationService(self.database, taxonomy, self.media)
        exporter = ClipWebMExportService(self.database, self.media)

        for modifier in ("only", "ignore"):
            with self.subTest(modifier=modifier):
                clip = self.database.get_clip(self.clip_id)
                annotation = annotations.save_annotation(
                    self.clip_id,
                    [{"code": "fuck_pussy", "attributes": [], "modifier": modifier}],
                    [],
                    actor="integration-user",
                )
                snapshot = exporter.capture_export_snapshot(self.clip_id)
                self.assertEqual(snapshot.final_tag, "fuck_pussy")
                self.assertEqual(snapshot.annotation["main_tags"][0]["modifier"], modifier)

                destination = self.temp_path / f"{modifier}-clip.webm"
                result = exporter._export_snapshot(snapshot, destination)
                sidecar = json.loads(
                    Path(result["manifest_path"]).read_text(encoding="utf-8")
                )
                self.assertEqual(result["final_tag"], "fuck_pussy")
                self.assertEqual(sidecar["final_tag"], "fuck_pussy")
                self.assertEqual(
                    sidecar["annotation"]["main_tags"][0]["modifier"],
                    modifier,
                )
                self.assertNotIn("unannotated", Path(result["path"]).stem)
                self.assertEqual(sidecar["clip_revision"], clip["clip_revision"])
                self.assertEqual(sidecar["annotation_revision"], annotation["revision"])

    def test_capture_snapshot_is_not_changed_by_later_clip_revision(self):
        exporter = ClipWebMExportService(self.database, self.media)
        snapshot = exporter.capture_export_snapshot(self.clip_id)

        AnnotationService(
            self.database, TaxonomyEngine(), self.media
        ).revise_clip(self.clip_id, 250, 750)

        destination = self.temp_path / "captured-revision.webm"
        result = exporter._export_snapshot(snapshot, destination)
        sidecar = json.loads(
            Path(result["manifest_path"]).read_text(encoding="utf-8")
        )
        self.assertEqual(sidecar["clip_revision"], snapshot.clip_revision)
        self.assertEqual(sidecar["start_ms"], snapshot.start_ms)
        self.assertEqual(sidecar["end_ms"], snapshot.end_ms)

    def test_export_snapshot_annotation_data_is_nested_immutable(self):
        exporter = ClipWebMExportService(self.database, self.media)
        AnnotationService(
            self.database, TaxonomyEngine(), self.media
        ).save_annotation(
            self.clip_id,
            [{"code": "fuck_pussy", "attributes": []}],
            [],
            actor="integration-user",
        )
        snapshot = exporter.capture_export_snapshot(self.clip_id)
        if snapshot.annotation is not None:
            with self.assertRaises(TypeError):
                snapshot.annotation["main_tags"][0]["code"] = "changed"
            with self.assertRaises(TypeError):
                snapshot.annotation["main_tags"].append(
                    {"code": "slap_ass", "attributes": []}
                )
            self.assertEqual(
                snapshot.annotation["main_tags"][0]["code"],
                "fuck_pussy",
            )

    def test_export_many_uses_one_snapshot_and_later_export_uses_new_revisions(self):
        annotations = AnnotationService(
            self.database, TaxonomyEngine(), self.media
        )
        original_annotation = annotations.save_annotation(
            self.clip_id,
            [{"code": "fuck_pussy", "attributes": []}],
            [],
            actor="integration-user",
        )
        exporter = ClipWebMExportService(self.database, self.media)
        original_capture = exporter.capture_export_snapshot
        mutation_done = {"value": False}

        def capture_then_mutate(clip_id):
            snapshot = original_capture(clip_id)
            if not mutation_done["value"]:
                mutation_done["value"] = True
                annotations.revise_clip(clip_id, 250, 750)
                annotations.save_annotation(
                    clip_id,
                    [{"code": "lick_pussy", "attributes": ["female_"]}],
                    [{"code": "bedroom"}],
                    actor="integration-user",
                )
            return snapshot

        exporter.capture_export_snapshot = capture_then_mutate
        batch_root = self.temp_path / "snapshot-batch"
        batch = exporter.export_many([self.clip_id], batch_root)
        item = batch["results"][0]
        sidecar = json.loads(
            Path(item["manifest_path"]).read_text(encoding="utf-8")
        )

        self.assertEqual(sidecar["clip_revision"], 1)
        self.assertEqual((sidecar["start_ms"], sidecar["end_ms"]), (0, 1000))
        self.assertEqual(sidecar["annotation_revision"], original_annotation["revision"])
        self.assertEqual(sidecar["final_tag"], "fuck_pussy")
        self.assertEqual(item["clip_revision"], 1)
        self.assertEqual(item["annotation_revision"], original_annotation["revision"])

        batch_manifest = json.loads(
            Path(batch["manifest_path"]).read_text(encoding="utf-8")
        )
        manifest_item = batch_manifest["results"][0]
        self.assertEqual(manifest_item["clip_revision"], 1)
        self.assertEqual(
            manifest_item["annotation_revision"],
            original_annotation["revision"],
        )

        db_export = self.database.connection.execute(
            "SELECT metadata_json FROM video_exports WHERE clip_id = ?",
            (self.clip_id,),
        ).fetchone()
        db_manifest = json.loads(db_export["metadata_json"])
        self.assertEqual(db_manifest["clip_revision"], 1)
        self.assertEqual(
            db_manifest["annotation_revision"],
            original_annotation["revision"],
        )

        exporter.capture_export_snapshot = original_capture
        later = exporter.export(
            self.clip_id,
            self.temp_path / "later-revision.webm",
        )
        later_sidecar = json.loads(
            Path(later["manifest_path"]).read_text(encoding="utf-8")
        )
        self.assertGreaterEqual(later_sidecar["clip_revision"], 2)
        self.assertGreaterEqual(later_sidecar["annotation_revision"], 2)
        self.assertEqual(later_sidecar["final_tag"], "female_lick_pussy-bedroom")

    def test_invalid_legacy_subtag_only_is_not_silently_removed(self):
        invalid = {
            "main_tags_json": json.dumps(
                [{"code": "fuck_pussy", "attributes": []}]
            ),
            "sub_tags_json": json.dumps(
                [{"code": "bedroom", "only": True}]
            ),
        }
        with self.assertRaisesRegex(ValueError, "Invalid legacy persisted Sub Tag modifier"):
            ClipWebMExportService._final_tag_from_annotation(invalid)

    def test_export_returns_distinct_already_collected_status(self):
        exporter = ClipWebMExportService(
            self.database,
            self.media,
            action_collection_callback=lambda snapshot: {
                "status": "already_collected",
                "reason": "verified_evidence_group_already_collected",
                "sample_count": 0,
                "already_present_count": 3,
                "persistence_verified": True,
            },
        )
        result = exporter.export(
            self.clip_id,
            self.temp_path / "already-collected.webm",
        )
        self.assertEqual(
            result["collection"]["status"],
            "already_collected",
        )
        self.assertTrue(Path(result["path"]).is_file())

    def test_export_without_collection_callback_does_not_claim_collection(self):
        exporter = ClipWebMExportService(self.database, self.media)
        result = exporter.export(
            self.clip_id,
            self.temp_path / "no-collection-callback.webm",
        )

        self.assertEqual(
            result["collection"]["status"],
            "not_attempted",
        )
        sidecar = json.loads(
            Path(result["manifest_path"]).read_text(encoding="utf-8")
        )
        self.assertIn("annotation", sidecar)
        self.assertNotIn("frame_annotations", sidecar)
        self.assertNotIn("bbox_xyxy", json.dumps(sidecar))

    def test_video_export_succeeds_when_action_collection_fails(self):
        def fail_collection(_snapshot):
            raise RuntimeError("synthetic collection failure")

        exporter = ClipWebMExportService(
            self.database,
            self.media,
            action_collection_callback=fail_collection,
        )

        result = exporter.export_many(
            [self.clip_id], self.temp_path / "collection-failure"
        )

        self.assertEqual(result["success_count"], 1)
        self.assertEqual(result["failure_count"], 0)
        item = result["results"][0]
        self.assertTrue(Path(item["path"]).is_file())
        self.assertEqual(item["collection"]["status"], "failed")
        self.assertIn("synthetic collection failure", item["collection"]["reason"])
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM managed_action_samples"
            ).fetchone()[0],
            0,
        )

    def test_collection_success_requires_explicit_persistence_verification(self):
        exporter = ClipWebMExportService(
            self.database,
            self.media,
            action_collection_callback=lambda _snapshot: {
                "status": "collected",
                "sample_count": 3,
            },
        )

        result = exporter.export(
            self.clip_id,
            self.temp_path / "unverified-collection.webm",
        )

        self.assertTrue(Path(result["path"]).is_file())
        self.assertEqual(result["collection"]["status"], "failed")
        self.assertIn(
            "did not verify its database record",
            result["collection"]["reason"],
        )

    def test_collection_success_requires_a_nonzero_persisted_sample_count(self):
        exporter = ClipWebMExportService(
            self.database,
            self.media,
            action_collection_callback=lambda _snapshot: {
                "status": "collected",
                "sample_count": 0,
                "already_present_count": 0,
                "persistence_verified": True,
            },
        )

        result = exporter.export(
            self.clip_id,
            self.temp_path / "empty-success-collection.webm",
        )

        self.assertTrue(Path(result["path"]).is_file())
        self.assertEqual(result["collection"]["status"], "failed")
        self.assertIn(
            "success without a persisted sample",
            result["collection"]["reason"],
        )

    def test_full_export_sidecar_remains_video_level_provenance_artifact(self):
        exporter = ClipWebMExportService(
            self.database,
            self.media,
            action_collection_callback=lambda snapshot: {
                "status": "waiting",
                "reason": "fewer_than_three_new_verified_action_frames",
                "sample_count": 0,
            },
        )
        result = exporter.export(
            self.clip_id,
            self.temp_path / "full-provenance.webm",
        )

        sidecar = json.loads(
            Path(result["manifest_path"]).read_text(encoding="utf-8")
        )
        self.assertEqual(sidecar["clip_id"], self.clip_id)
        self.assertEqual(sidecar["start_ms"], 0)
        self.assertEqual(sidecar["end_ms"], 1000)
        self.assertIn("taxonomy_version_id", sidecar)
        self.assertIn("source_sha256", sidecar)
        self.assertIn("annotation", sidecar)
        self.assertEqual(result["collection"]["status"], "waiting")

    def test_per_model_collection_summary_keeps_results_independent(self):
        summary, details = ClipLabelerWindow._format_export_collection_results(
            [{
                "clip_id": "clip-1",
                "final_tag": "female_lick_pussy-bedroom",
                "collection": {
                    "status": "collected",
                    "sample_count": 3,
                    "already_present_count": 0,
                    "persistence_verified": True,
                },
            }],
            export_success_count=1,
            export_failure_count=0,
            manifest_path="batch-manifest.json",
        )

        self.assertIn("YOLO\nCollection not attempted", summary)
        self.assertIn("CNN Action\nSamples added: 3", summary)
        self.assertIn("Samples already present: 0", summary)
        self.assertIn("Corruption State", summary)
        self.assertIn("person/face/crop association is not implemented", summary)
        self.assertIn('"status": "collected"', details)

    def test_collection_summary_omits_sample_counts_when_not_attempted(self):
        summary, _details = ClipLabelerWindow._format_export_collection_results(
            [{"clip_id": "clip-1", "collection": {"status": "not_attempted"}}],
            export_success_count=1,
            export_failure_count=0,
            manifest_path=None,
        )

        self.assertIn(
            "Collection not attempted; sample counts are unavailable.",
            summary,
        )
        self.assertNotIn("Samples added:", summary)
        self.assertIn("YOLO\nCollection not attempted", summary)

    def test_batch_export_writes_playable_webm_and_sidecars_only_under_feeds(self):
        output_root = self.temp_path / "selected-output"
        managed_root = self.temp_path / "central-managed-datasets"
        action_manifest = (
            managed_root / "action_group_classifier" / "v1" / "manifest.json"
        )
        action_manifest.parent.mkdir(parents=True)
        action_manifest.write_text('{"sentinel": "unchanged"}', encoding="utf-8")
        managed_manifest_before = action_manifest.read_bytes()
        exporter = ClipWebMExportService(self.database, self.media)

        first = exporter.export_many([self.clip_id], output_root)
        first_manifest = Path(first["manifest_path"])
        first_manifest_before = first_manifest.read_bytes()
        first_video = Path(first["results"][0]["path"])
        self.assertEqual(first["directory"], str(output_root / "feeds"))
        self.assertEqual(first_video.parent, output_root / "feeds")
        self.assertTrue(first_video.with_suffix(".webm.json").is_file())
        self.assertTrue(first_manifest.is_file())
        self.assertEqual({path.name for path in output_root.iterdir()}, {"feeds"})
        self.assertFalse(any(
            path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            for path in (output_root / "feeds").iterdir()
        ))
        self.assertEqual(
            json.loads(first_manifest.read_text(encoding="utf-8"))["export_type"],
            "multi_clip_webm_batch",
        )
        self.assertEqual(action_manifest.read_bytes(), managed_manifest_before)

        metadata = self.media.probe_webm(first_video)
        self.assertEqual(metadata["container"], "webm")
        self.assertIn(metadata["video_codec"], {"vp8", "vp9", "av1"})
        self.media._run(
            [
                self.media.ffmpeg_path,
                "-hide_banner",
                "-v",
                "error",
                "-i",
                str(first_video),
                "-map",
                "0:v:0",
                "-f",
                "null",
                "-",
            ]
        )

        second = exporter.export_many([self.clip_id], output_root)
        second_video = Path(second["results"][0]["path"])
        self.assertEqual(second_video.stem, f"{first_video.stem.rsplit('_', 1)[0]}_2")
        self.assertNotEqual(first_video, second_video)
        self.assertEqual(first_manifest.read_bytes(), first_manifest_before)
        self.assertNotEqual(first_manifest, Path(second["manifest_path"]))

    @staticmethod
    def _snapshot(clip_id: str, final_tag: str) -> ClipExportSnapshot:
        return ClipExportSnapshot(
            clip_id=clip_id,
            clip_revision=1,
            source_video_id="source",
            source_path="source.mp4",
            source_sha256="a" * 64,
            start_ms=0,
            end_ms=1000,
            annotation_revision_id=None,
            annotation_revision=None,
            final_tag=final_tag,
            annotation=None,
            annotation_dataset_id="dataset",
            taxonomy_version_id="taxonomy:v1",
            review_state="draft",
        )

    def _exporter(self, snapshots: dict[str, ClipExportSnapshot]):
        exporter = ClipWebMExportService(None, None)
        exporter.capture_export_snapshot = lambda clip_id: snapshots[clip_id]

        def fake_export(snapshot, destination):
            destination.write_bytes(snapshot.clip_id.encode("utf-8"))
            sidecar = destination.with_suffix(destination.suffix + ".json")
            sidecar.write_text("{}", encoding="utf-8")
            return {
                "path": str(destination),
                "manifest_path": str(sidecar),
                "sha256": snapshot.clip_id,
                "final_tag": snapshot.final_tag,
                "collection": {"status": "not_attempted"},
            }

        exporter._export_snapshot = fake_export
        return exporter

    def test_same_classification_uses_first_second_and_third_sequence(self):
        final_tag = "female_lick_pussy-bedroom"
        exporter = self._exporter({
            str(index): self._snapshot(str(index), final_tag)
            for index in range(1, 4)
        })

        result = exporter.export_many(["1", "2", "3"], self.temp_path)

        self.assertEqual(
            [Path(item["path"]).name for item in result["results"]],
            [
                "female_lick_pussy-bedroom_1.webm",
                "female_lick_pussy-bedroom_2.webm",
                "female_lick_pussy-bedroom_3.webm",
            ],
        )

    def test_different_classifications_have_independent_sequences(self):
        exporter = self._exporter({
            "a1": self._snapshot("a1", "female_lick_pussy-bedroom"),
            "b1": self._snapshot("b1", "fuck_pussy-living_room"),
            "a2": self._snapshot("a2", "female_lick_pussy-bedroom"),
            "b2": self._snapshot("b2", "fuck_pussy-living_room"),
        })

        result = exporter.export_many(["a1", "b1", "a2", "b2"], self.temp_path)

        self.assertEqual(
            [Path(item["path"]).name for item in result["results"]],
            [
                "female_lick_pussy-bedroom_1.webm",
                "fuck_pussy-living_room_1.webm",
                "female_lick_pussy-bedroom_2.webm",
                "fuck_pussy-living_room_2.webm",
            ],
        )

    def test_existing_video_or_sidecar_collision_is_skipped_without_overwrite(self):
        feeds = self.temp_path / "feeds"
        feeds.mkdir()
        existing_video = feeds / "female_lick_pussy-bedroom_1.webm"
        existing_video.write_bytes(b"preserve-video")
        existing_sidecar = feeds / "female_lick_pussy-bedroom_2.webm.json"
        existing_sidecar.write_text("preserve-sidecar", encoding="utf-8")
        exporter = self._exporter({
            "same": self._snapshot("same", "female_lick_pussy-bedroom"),
        })

        first = exporter.export_many(["same"], self.temp_path)
        second = exporter.export_many(["same"], self.temp_path)

        self.assertEqual(
            Path(first["results"][0]["path"]).name,
            "female_lick_pussy-bedroom_3.webm",
        )
        self.assertEqual(
            Path(second["results"][0]["path"]).name,
            "female_lick_pussy-bedroom_4.webm",
        )
        self.assertEqual(existing_video.read_bytes(), b"preserve-video")
        self.assertEqual(
            existing_sidecar.read_text(encoding="utf-8"),
            "preserve-sidecar",
        )

    def test_final_tag_serialization_keeps_not_and_omits_only_ignore_modifiers(self):
        annotation = {
            "main_tags_json": json.dumps([
                {"code": "fuck_pussy", "attributes": [], "modifier": "not"},
                {"code": "lick_pussy", "attributes": ["female_"], "modifier": "only"},
            ]),
            "sub_tags_json": json.dumps([{"code": "bedroom", "only": False}]),
        }

        final_tag = ClipWebMExportService._final_tag_from_annotation(annotation)

        self.assertEqual(
            final_tag,
            "not_fuck_pussy,female_lick_pussy-bedroom",
        )

    def test_sidecar_publication_failure_removes_new_video_and_preserves_unrelated_file(self):
        output_root = self.temp_path / "sidecar-publish-failure"
        feeds = output_root / "feeds"
        feeds.mkdir(parents=True)
        unrelated = feeds / "keep.txt"
        unrelated.write_text("unchanged", encoding="utf-8")

        from clip_labeler.runtime_paths import publish_temporary_file as real_publish

        def fail_sidecar(source, destination):
            if Path(destination).suffix == ".json":
                raise OSError("synthetic sidecar publication failure")
            return real_publish(source, destination)

        exporter = ClipWebMExportService(self.database, self.media)
        with patch(
            "clip_labeler.exports.publish_temporary_file",
            side_effect=fail_sidecar,
        ):
            with self.assertRaises(OSError):
                exporter.export(
                    self.clip_id,
                    output_root / "feeds" / "sidecar-failure.webm",
                )

        self.assertFalse(
            (feeds / "sidecar-failure.webm").exists()
        )
        self.assertFalse(
            (feeds / "sidecar-failure.webm.json").exists()
        )
        self.assertEqual(unrelated.read_text(encoding="utf-8"), "unchanged")
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM video_exports"
            ).fetchone()[0],
            0,
        )

    def test_database_record_failure_removes_new_video_and_sidecar(self):
        output_root = self.temp_path / "database-record-failure"
        feeds = output_root / "feeds"
        feeds.mkdir(parents=True)
        unrelated = feeds / "keep.txt"
        unrelated.write_text("unchanged", encoding="utf-8")

        exporter = ClipWebMExportService(self.database, self.media)

        @contextmanager
        def failing_transaction():
            raise RuntimeError("synthetic database export-record failure")
            yield

        with patch.object(
            self.database,
            "transaction",
            side_effect=failing_transaction,
        ):
            with self.assertRaises(RuntimeError):
                exporter.export(
                    self.clip_id,
                    output_root / "feeds" / "database-failure.webm",
                )

        self.assertFalse(
            (feeds / "database-failure.webm").exists()
        )
        self.assertFalse(
            (feeds / "database-failure.webm.json").exists()
        )
        self.assertEqual(unrelated.read_text(encoding="utf-8"), "unchanged")
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM video_exports"
            ).fetchone()[0],
            0,
        )

    def test_source_mutation_during_export_leaves_no_final_pair(self):
        exporter = ClipWebMExportService(self.database, self.media)
        original_bytes = self.source.read_bytes()
        real_export = self.media.export_webm_clip

        def mutate_during_export(source, start_ms, end_ms, output):
            result = real_export(source, start_ms, end_ms, output)
            self.source.write_bytes(b"synthetic-mutated-source")
            return result

        try:
            with patch.object(
                self.media,
                "export_webm_clip",
                side_effect=mutate_during_export,
            ):
                with self.assertRaisesRegex(ValueError, "changed during export"):
                    exporter.export(
                        self.clip_id,
                        self.temp_path / "mutated-source.webm",
                    )
        finally:
            self.source.write_bytes(original_bytes)

        self.assertFalse(
            (self.temp_path / "mutated-source.webm").exists()
        )
        self.assertFalse(
            (self.temp_path / "mutated-source.webm.json").exists()
        )
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM video_exports"
            ).fetchone()[0],
            0,
        )

    def test_batch_export_failure_leaves_no_partial_clip_file(self):
        output_root = self.temp_path / "failed-export"
        exporter = ClipWebMExportService(self.database, self.media)
        with patch.object(
            self.media,
            "export_webm_clip",
            side_effect=RuntimeError("synthetic encoder failure"),
        ):
            result = exporter.export_many([self.clip_id], output_root)

        feeds_dir = output_root / "feeds"
        self.assertEqual(result["failure_count"], 1)
        self.assertTrue(Path(result["manifest_path"]).is_file())
        self.assertEqual(list(feeds_dir.glob("*.webm")), [])
        self.assertEqual(list(feeds_dir.glob("*.webm.json")), [])


class RealFeedbackAndDatasetIntegrationTests(unittest.TestCase):
    def setUp(self):
        try:
            self.media = MediaService()
        except MediaError as error:
            self.skipTest(f"FFmpeg/FFprobe are unavailable: {error}")
        self.video_a = sample_video(VIDEO_A_NAME)
        self.video_b = sample_video(VIDEO_B_NAME)
        if not self.video_a.is_file() or not self.video_b.is_file():
            self.skipTest("Both repository sample videos are required.")
        self.source_hashes_before = {
            str(path): sha256_file(path) for path in (self.video_a, self.video_b)
        }
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        self.database = DatasetDatabase(self.temp_path / "integration.sqlite3")
        self.taxonomy = TaxonomyEngine()
        self.taxonomy_version_id = (
            f"{self.taxonomy.taxonomy_id}:v{self.taxonomy.taxonomy_version}"
        )
        self.database.register_taxonomy_version(
            self.taxonomy_version_id,
            self.taxonomy.taxonomy_id,
            "v1",
            self.taxonomy.schema_version,
            self.taxonomy.taxonomy_snapshot(),
        )
        self.annotation_dataset_id = "sample-annotations"
        self.database.create_annotation_dataset(
            self.annotation_dataset_id,
            "Temporary real-media integration",
            self.taxonomy_version_id,
            status="active",
        )
        self.annotations = AnnotationService(self.database, self.taxonomy, self.media)
        self.suggestions = ModelSuggestionService(self.database)
        self.training = TrainingDatasetService(self.database, self.taxonomy, self.media)

    def tearDown(self):
        if hasattr(self, "database"):
            self.database.close()
        if hasattr(self, "temp_dir"):
            self.temp_dir.cleanup()

    def test_batch_webm_export_writes_manifest_and_tracks_partial_failures(self):
        imported = self.annotations.import_video(
            self.annotation_dataset_id, str(self.video_a)
        )
        clip = self.annotations.create_clip(
            self.annotation_dataset_id, imported["id"], 1000, 3000
        )
        self.annotations.save_annotation(
            clip["id"],
            [{"code": "lick_pussy", "attributes": ["female_"]}],
            [{"code": "bedroom"}],
            actor="integration-user",
        )

        batch_root = self.temp_path / "batch_exports"
        progress_updates = []
        result = ClipWebMExportService(self.database, self.media).export_many(
            [clip["id"], "missing-clip"],
            batch_root,
            progress_callback=progress_updates.append,
        )

        self.assertEqual(result["success_count"], 1)
        self.assertEqual(result["failure_count"], 1)
        self.assertEqual(
            [progress["completed"] for progress in progress_updates],
            [1, 2],
        )
        self.assertEqual(progress_updates[-1]["success_count"], 1)
        self.assertEqual(progress_updates[-1]["failure_count"], 1)
        manifest_path = Path(result["manifest_path"])
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["export_type"], "multi_clip_webm_batch")
        self.assertEqual(manifest["success_count"], 1)
        self.assertEqual(manifest["failure_count"], 1)
        self.assertEqual(manifest["failures"][0]["clip_id"], "missing-clip")
        self.assertTrue(Path(result["results"][0]["path"]).is_file())

    def test_save_annotation_reuses_existing_revision_for_unchanged_label(self):
        imported = self.annotations.import_video(
            self.annotation_dataset_id, str(self.video_a)
        )
        clip = self.annotations.create_clip(
            self.annotation_dataset_id, imported["id"], 1000, 3000
        )
        annotation = self.annotations.save_annotation(
            clip["id"],
            [{"code": "lick_pussy", "attributes": ["female_"]}],
            [{"code": "bedroom"}],
            actor="integration-user",
        )

        unchanged = self.annotations.save_annotation(
            clip["id"],
            [{"code": "lick_pussy", "attributes": ["female_"]}],
            [{"code": "bedroom"}],
            actor="integration-user",
        )

        self.assertEqual(unchanged["id"], annotation["id"])
        self.assertEqual(unchanged["revision"], annotation["revision"])
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM clip_annotations WHERE clip_id = ?",
                (clip["id"],),
            ).fetchone()[0],
            1,
        )

    def test_explicit_review_of_unchanged_label_creates_superseding_revision(self):
        imported = self.annotations.import_video(
            self.annotation_dataset_id, str(self.video_a)
        )
        clip = self.annotations.create_clip(
            self.annotation_dataset_id, imported["id"], 1000, 3000
        )
        original = self.annotations.save_annotation(
            clip["id"],
            [{"code": "fuck_pussy", "attributes": ["orgasm"]}],
            [{"code": "bedroom"}],
            actor="integration-user",
        )

        reviewed = self.annotations.review_annotation(
            original["id"], "reviewed", actor="integration-reviewer"
        )

        self.assertNotEqual(reviewed["id"], original["id"])
        self.assertEqual(reviewed["revision"], original["revision"] + 1)
        self.assertEqual(reviewed["supersedes_id"], original["id"])
        self.assertEqual(reviewed["review_status"], "reviewed")
        self.assertEqual(reviewed["origin"], "user_created")
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM clip_annotations WHERE clip_id = ?",
                (clip["id"],),
            ).fetchone()[0],
            2,
        )

    def test_reviewing_historical_annotation_is_rejected(self):
        imported = self.annotations.import_video(
            self.annotation_dataset_id, str(self.video_a)
        )
        clip = self.annotations.create_clip(
            self.annotation_dataset_id, imported["id"], 1000, 3000
        )
        original = self.annotations.save_annotation(
            clip["id"],
            [{"code": "fuck_pussy", "attributes": ["orgasm"]}],
            [{"code": "bedroom"}],
            actor="integration-user",
        )
        latest = self.annotations.save_annotation(
            clip["id"],
            [{"code": "lick_pussy", "attributes": ["female_"]}],
            [{"code": "slut"}],
            actor="integration-user",
        )

        with self.assertRaisesRegex(ValueError, "Only the latest"):
            self.annotations.review_annotation(
                original["id"], "reviewed", actor="integration-reviewer"
            )

        self.assertEqual(self.database.latest_annotation(clip["id"])["id"], latest["id"])
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM clip_annotations WHERE clip_id = ?",
                (clip["id"],),
            ).fetchone()[0],
            2,
        )

    def test_batch_webm_export_uses_selected_directory_feeds_folder(self):
        imported = self.annotations.import_video(
            self.annotation_dataset_id, str(self.video_a)
        )
        clip = self.annotations.create_clip(
            self.annotation_dataset_id, imported["id"], 1000, 3000
        )
        self.annotations.save_annotation(
            clip["id"],
            [{"code": "lick_pussy", "attributes": ["female_"]}],
            [{"code": "bedroom"}],
            actor="integration-user",
        )

        result = ClipWebMExportService(self.database, self.media).export_many(
            [clip["id"]],
            self.temp_path / "selected-output",
        )

        self.assertEqual(Path(result["directory"]).name, "feeds")
        self.assertTrue(Path(result["directory"]).is_dir())
        self.assertTrue(Path(result["manifest_path"]).is_file())
        self.assertEqual(len(result["results"]), 1)
        self.assertTrue(Path(result["results"][0]["path"]).is_file())
        self.assertTrue(Path(result["results"][0]["path"]).parent.name == "feeds")

    def test_separate_annotation_feedback_webm_and_model_specific_export(self):
        imported_a = self.annotations.import_video(
            self.annotation_dataset_id, str(self.video_a)
        )
        imported_b = self.annotations.import_video(
            self.annotation_dataset_id, str(self.video_b)
        )
        clip_a = self.annotations.create_clip(
            self.annotation_dataset_id, imported_a["id"], 1000, 3000
        )
        clip_b = self.annotations.create_clip(
            self.annotation_dataset_id, imported_b["id"], 1000, 3000
        )
        original_annotation = self.annotations.save_annotation(
            clip_a["id"],
            [{"code": "fuck_pussy", "attributes": ["orgasm"]}],
            [{"code": "bedroom"}],
            actor="integration-user",
        )
        reviewed_annotation = self.annotations.review_annotation(
            original_annotation["id"], "reviewed", actor="integration-reviewer"
        )
        self.assertEqual(reviewed_annotation["origin"], "user_created")
        self.assertEqual(reviewed_annotation["supersedes_id"], original_annotation["id"])
        correction = self.annotations.save_annotation(
            clip_a["id"],
            [{"code": "lick_pussy", "attributes": ["female_"]}],
            [{"code": "bedroom"}],
            actor="integration-user",
        )
        self.assertEqual(correction["origin"], "user_corrected")
        self.assertEqual(correction["supersedes_id"], reviewed_annotation["id"])
        self.annotations.review_annotation(
            correction["id"], "verified", actor="integration-verifier"
        )
        self.annotations.save_annotation(
            clip_b["id"],
            [{"code": "lick_pussy", "attributes": []}],
            [],
            actor="integration-user",
        )
        annotation_before_export = self.database.latest_annotation(clip_a["id"])

        normal_path = self.temp_path / "normal-clip.webm"
        normal_result = ClipWebMExportService(
            self.database, self.media
        ).export(clip_a["id"], normal_path)
        self.assertTrue(normal_path.is_file())
        self.assertTrue(Path(normal_result["manifest_path"]).is_file())
        self.assertEqual(normal_result["media"]["container"], "webm")
        self.assertEqual(self.database.list_training_datasets(), [])
        no_attribute_result = ClipWebMExportService(
            self.database, self.media
        ).export(
            clip_b["id"],
            self.temp_path / "normal-clip-no-attributes.webm",
        )
        no_attribute_manifest = json.loads(
            Path(no_attribute_result["manifest_path"]).read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(
            no_attribute_manifest["annotation"]["main_tags"],
            [{"code": "lick_pussy", "attributes": []}],
        )

        suggestion_ids = []
        for imported, video_path, clip in (
            (imported_a, self.video_a, clip_a),
            (imported_b, self.video_b, clip_b),
        ):
            frame = self.media.extract_frame(
                video_path,
                1200,
                self.temp_path / f"source-{imported['id']}.jpg",
            )
            suggestion = self.suggestions.record_suggestion(
                annotation_dataset_id=self.annotation_dataset_id,
                source_video_id=imported["id"],
                clip_id=clip["id"],
                model_id="yolo",
                task="detection",
                checkpoint_ref="ai/models/best.pt (synthetic review fixture)",
                checkpoint_sha256=None,
                model_version=MODEL_REGISTRY["yolo"].checkpoint_version or "registry",
                class_id=0,
                predicted_label="person",
                confidence=0.9,
                timestamp_ms=frame["timestamp_ms"],
                frame_width=frame["width"],
                frame_height=frame["height"],
                bbox_xyxy=[
                    10,
                    10,
                    float(frame["width"] - 10),
                    float(frame["height"] - 10),
                ],
                crop_metadata={
                    "frame_sha256": frame["frame_sha256"],
                    "frame_index": frame["frame_index"],
                    "source_file_sha256": imported["metadata"]["sha256"],
                },
                inference_mode="synthetic_fixture",
            )
            suggestion_ids.append(suggestion["id"])
            decision = self.suggestions.decide(
                suggestion["id"], "accepted", actor="integration-reviewer"
            )
            frame_annotation = self.suggestions.review_frame_annotation(
                decision["frame_annotation_id"],
                "verified",
                actor="integration-verifier",
            )
            self.assertEqual(frame_annotation["origin"], "ai_accepted_by_user")
            self.assertEqual(frame_annotation["review_status"], "verified")

        dimensions = imported_a["metadata"]
        for decision, predicted_class, corrected_label in (
            ("rejected", 1, None),
            ("corrected", 0, "face"),
        ):
            extra = self.suggestions.record_suggestion(
                annotation_dataset_id=self.annotation_dataset_id,
                source_video_id=imported_a["id"],
                clip_id=clip_a["id"],
                model_id="yolo",
                task="detection",
                checkpoint_ref="ai/models/best.pt (synthetic review fixture)",
                model_version=MODEL_REGISTRY["yolo"].checkpoint_version or "registry",
                class_id=predicted_class,
                predicted_label={0: "person", 1: "face"}[predicted_class],
                confidence=0.6,
                timestamp_ms=1500 if decision == "rejected" else 1700,
                frame_width=dimensions["width"],
                frame_height=dimensions["height"],
                bbox_xyxy=[20, 20, 100, 100],
                inference_mode="synthetic_fixture",
            )
            if decision == "rejected":
                accepted = self.suggestions.decide(
                    extra["id"], "accepted", actor="integration-reviewer"
                )
                self.assertIsNotNone(accepted["frame_annotation_id"])
            extra_decision = self.suggestions.decide(
                extra["id"],
                decision,
                actor="integration-reviewer",
                corrected_label=corrected_label,
                corrected_bbox_xyxy=(
                    [30, 30, 110, 110] if decision == "corrected" else None
                ),
            )
            if decision == "corrected":
                corrected_annotation = self.suggestions.review_frame_annotation(
                    extra_decision["frame_annotation_id"],
                    "reviewed",
                    actor="integration-reviewer",
                )
                self.assertEqual(corrected_annotation["origin"], "user_corrected")

        report = self.suggestions.feedback_report(self.annotation_dataset_id)
        self.assertIsNone(report["correctness_metrics"])
        self.assertEqual(sum(group["accepted"] for group in report["groups"]), 2)
        self.assertEqual(sum(group["rejected"] for group in report["groups"]), 1)
        self.assertEqual(sum(group["corrected"] for group in report["groups"]), 1)
        self.assertIn("not model accuracy", report["interpretation"])

        yolo_dataset = self.training.create_dataset(
            "training-yolo-sample",
            "Temporary YOLO dataset",
            "yolo_detection_v1",
            self.annotation_dataset_id,
            training_config={"epochs": 25, "split_ratio": 0.5},
        )
        action_dataset = self.training.create_dataset(
            "training-action-sample",
            "Temporary Action Dataset",
            "action_group_frame_v1",
            self.annotation_dataset_id,
        )
        invalid_target = self.database.create_training_dataset(
            "training-invalid-target",
            "Invalid target map",
            "yolo",
            self.annotation_dataset_id,
            self.taxonomy_version_id,
            {
                "target_id": "yolo_detection_v1",
                "target_version": "1",
                "labels": ["fuck_pussy"],
            },
        )
        self.assertEqual(json.loads(yolo_dataset["training_config_json"])["epochs"], 25)
        with self.assertRaisesRegex(ValueError, "label map differs"):
            self.training.export(
                invalid_target["id"], self.temp_path / "invalid-target-export"
            )
        self.assertFalse((self.temp_path / "invalid-target-export").exists())
        export_path = self.temp_path / "yolo-export"
        result = self.training.export(
            yolo_dataset["id"], export_path, split_ratio=0.5
        )
        self.assertEqual(result["example_count"], 2)
        self.assertEqual(result["source_count"], 2)
        self.assertEqual(set(result["split_counts"]), {"train", "validation"})
        self.assertEqual(sum(result["split_counts"].values()), 2)
        manifest = json.loads((export_path / "manifest.json").read_text(encoding="utf-8"))
        self.assertFalse(manifest["training_performed"])
        self.assertEqual(len(manifest["target"]["labels"]), 32)
        self.assertEqual(
            {example["source_sha256"] for example in manifest["examples"]},
            {value for value in self.source_hashes_before.values()},
        )
        for example in manifest["examples"]:
            image = export_path / example["image_path"]
            label = export_path / example["label_path"]
            self.assertTrue(image.is_file())
            self.assertTrue(label.is_file())
            self.assertEqual(example["labels"][0]["class_code"], "person")
            self.assertIn(
                example["split"],
                {"train", "validation"},
            )
        self.assertEqual(
            self.database.latest_annotation(clip_a["id"]),
            annotation_before_export,
        )
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM training_examples"
            ).fetchone()[0],
            2,
        )
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM video_exports"
            ).fetchone()[0],
            2,
        )
        self.assertEqual(self.database.get_training_dataset(yolo_dataset["id"])["status"], "ready")
        self.assertEqual(self.database.get_training_dataset(action_dataset["id"])["status"], "draft")

        with self.assertRaisesRegex(ValueError, "No frame annotations"):
            self.training.export(
                yolo_dataset["id"],
                self.temp_path / "unverified-export",
                eligibility={
                    "origins": ["user_created", "user_corrected", "ai_accepted_by_user"],
                    "review_statuses": ["unverified"],
                },
                split_ratio=0.5,
            )
        self.assertFalse((self.temp_path / "unverified-export").exists())

        with self.assertRaisesRegex(ValueError, "crop.*provenance"):
            self.suggestions.record_suggestion(
                annotation_dataset_id=self.annotation_dataset_id,
                source_video_id=imported_a["id"],
                clip_id=clip_a["id"],
                model_id="action",
                task="action_group",
                checkpoint_ref="ai/models/action_classifier.pth",
                model_version="registry",
                class_id=0,
                predicted_label="action_group_cumshot",
                confidence=0.7,
                timestamp_ms=1200,
                frame_width=1920,
                frame_height=1080,
            )
        with self.assertRaisesRegex(ValueError, "class id mapping"):
            self.suggestions.record_suggestion(
                annotation_dataset_id=self.annotation_dataset_id,
                source_video_id=imported_a["id"],
                clip_id=clip_a["id"],
                model_id="yolo",
                task="detection",
                checkpoint_ref="ai/models/best.pt",
                model_version="registry",
                class_id=0,
                predicted_label="fuck_pussy",
                confidence=0.7,
                timestamp_ms=1200,
                frame_width=1920,
                frame_height=1080,
                bbox_xyxy=[10, 10, 20, 20],
            )
        with self.assertRaisesRegex(
            ValueError, "No exporter is implemented for action_group_frame_v1"
        ):
            self.training.export(
                action_dataset["id"], self.temp_path / "action-export"
            )
        self.assertFalse((self.temp_path / "action-export").exists())
        self.assertEqual(len(self.database.list_training_datasets()), 3)
        stored_suggestions = self.suggestions.list_suggestions(self.annotation_dataset_id)
        self.assertEqual(len(stored_suggestions), 4)
        self.assertTrue(
            set(suggestion_ids).issubset({row["id"] for row in stored_suggestions})
        )
        self.annotations.revise_clip(clip_a["id"], 2200, 3000, actor="integration-user")
        stale_export = self.temp_path / "stale-boundary-export"
        with self.assertRaisesRegex(ValueError, "latest Clip revision"):
            self.training.export(yolo_dataset["id"], stale_export, split_ratio=0.5)
        self.assertFalse(stale_export.exists())
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM training_dataset_versions"
            ).fetchone()[0],
            1,
        )

        self.database.close()
        self.database = DatasetDatabase(self.temp_path / "integration.sqlite3")
        self.assertEqual(self.database.get_clip(clip_a["id"])["source_video_id"], imported_a["id"])
        self.assertEqual(self.database.get_clip(clip_a["id"])["clip_revision"], 2)
        self.assertEqual(len(self.database.list_annotations(clip_a["id"])), 4)
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM model_suggestion_decisions"
            ).fetchone()[0],
            5,
        )
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM training_dataset_versions"
            ).fetchone()[0],
            1,
        )
        self.assertEqual(
            self.database.connection.execute(
                "SELECT COUNT(*) FROM dataset_exports"
            ).fetchone()[0],
            1,
        )
        self.assertEqual(
            self.database.get_training_dataset(yolo_dataset["id"])["status"], "ready"
        )

        for source_path, expected_hash in self.source_hashes_before.items():
            self.assertEqual(sha256_file(source_path), expected_hash)


class OffscreenApplicationSmokeTests(unittest.TestCase):
    def test_real_qt_window_builds_closes_and_keeps_database_temporary(self):
        application = QApplication.instance() or QApplication(["clip-labeler-test"])
        with tempfile.TemporaryDirectory() as temporary:
            database_path = Path(temporary) / "app.sqlite3"
            window = ClipLabelerWindow(
                database_path=database_path,
                settings_path=Path(temporary) / "settings.ini",
            )
            window.show()
            application.processEvents()
            self.assertTrue(window.isVisible())
            self.assertEqual(window.annotation_dataset_combo.count(), 1)
            window.developer_mode_checkbox.setChecked(True)
            window._show_page("developer")
            self.assertEqual(window.target_combo.count(), 1)
            self.assertEqual(
                window.target_combo.itemData(0),
                "yolo_detection_v1",
            )
            window.close()
            application.processEvents()
            self.assertIsNone(window.database._connection)
            self.assertTrue(database_path.is_file())


class RealCheckpointInferenceTests(unittest.TestCase):
    def test_available_yolo_checkpoint_runs_on_sample_and_records_review_suggestions(self):
        checkpoint = MODEL_REGISTRY["yolo"].resolved_checkpoint()
        video = sample_video(VIDEO_A_NAME)
        if not checkpoint.is_file():
            self.skipTest(f"YOLO checkpoint is unavailable: {checkpoint}")
        if not video.is_file():
            self.skipTest(f"Repository sample video is unavailable: {video.name}")
        try:
            import cv2  # noqa: F401
            import ultralytics  # noqa: F401
        except ImportError as error:
            self.skipTest(f"Real YOLO inference dependencies are unavailable: {error}")
        try:
            media = MediaService()
        except MediaError as error:
            self.skipTest(f"FFmpeg/FFprobe are unavailable: {error}")

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            taxonomy = TaxonomyEngine()
            taxonomy_version = f"{taxonomy.taxonomy_id}:v{taxonomy.taxonomy_version}"
            with DatasetDatabase(path / "inference.sqlite3") as database:
                database.register_taxonomy_version(
                    taxonomy_version,
                    taxonomy.taxonomy_id,
                    "v1",
                    taxonomy.schema_version,
                    taxonomy.taxonomy_snapshot(),
                )
                database.create_annotation_dataset(
                    "inference-annotations", "Temporary real inference",
                    taxonomy_version, status="active",
                )
                annotation_service = AnnotationService(database, taxonomy, media)
                source = annotation_service.import_video(
                    "inference-annotations", str(video)
                )
                clip = annotation_service.create_clip(
                    "inference-annotations", source["id"], 1000, 3000
                )
                service = ModelInferenceService(database, media)
                result = service.suggest_clip(clip["id"])
                self.assertIsNotNone(service.pipeline)
                self.assertIsNotNone(service.pipeline.yolo_model)
                self.assertFalse(result["main_tags_modified"])
                self.assertGreater(result["detection_count"], 0)
                stored = ModelSuggestionService(database).list_suggestions(
                    "inference-annotations"
                )
                yolo = [row for row in stored if row["model_id"] == "yolo"]
                action = [row for row in stored if row["model_id"] == "action"]
                self.assertEqual(len(yolo), result["detection_count"])
                self.assertEqual(len(yolo), sum(
                    row["task"] == "detection" for row in stored
                ))
                for suggestion in yolo:
                    self.assertEqual(suggestion["inference_mode"], "verified_contract")
                    self.assertEqual(len(suggestion["checkpoint_sha256"]), 64)
                    self.assertTrue(suggestion["class_map_ref"])
                    self.assertEqual(len(suggestion["class_map_sha256"]), 64)
                    self.assertEqual(suggestion["current_status"], "pending")
                for suggestion in action:
                    self.assertEqual(suggestion["task"], "action_group")
                    self.assertEqual(
                        suggestion["inference_mode"], "experimental_unvalidated"
                    )
                    self.assertNotEqual(suggestion["predicted_label"], "")
                self.assertEqual(
                    database.latest_annotation(clip["id"]), None
                )

                proposal_service = ProposalGenerationService(
                    database,
                    media=media,
                    taxonomy=taxonomy,
                    pipeline=service.pipeline,
                )
                proposal_result = proposal_service.generate_for_source(
                    source["id"],
                    maximum_duration_seconds=14,
                    sample_interval_seconds=1.0,
                    minimum_confidence=0.25,
                )
                self.assertEqual(proposal_result["status"], "completed")
                self.assertGreater(proposal_result["sampled_frame_count"], 0)
                generated_clips = [
                    item
                    for item in database.list_clips("inference-annotations")
                    if item.get("proposal_provenance_json")
                ]
                self.assertEqual(
                    len(generated_clips), proposal_result["candidate_count"]
                )
                for generated in generated_clips:
                    self.assertEqual(generated["workflow_status"], "proposed")
                    self.assertLessEqual(
                        generated["end_ms"] - generated["start_ms"], 14_000
                    )
                    self.assertIsNone(database.latest_annotation(generated["id"]))
                    details = database.get_clip_proposal_provenance(generated["id"])
                    self.assertEqual(
                        details["provenance"]["checkpoint_sha256"],
                        proposal_result["checkpoint_sha256"],
                    )
                    self.assertEqual(
                        details["provenance"]["class_mapping"]["proposal_class_id"], 7
                    )
                proposal_details = []
                for generated in generated_clips:
                    details = database.get_clip_proposal_provenance(generated["id"])
                    provenance = details["provenance"]
                    proposal_details.append(
                        {
                            "clip_id": generated["id"],
                            "start_ms": generated["start_ms"],
                            "end_ms": generated["end_ms"],
                            "workflow_status": generated["workflow_status"],
                            "annotation_exists": (
                                database.latest_annotation(generated["id"]) is not None
                            ),
                            "mean_confidence": provenance["mean_confidence"],
                            "detection_evidence": [
                                {
                                    "timestamp_ms": item["timestamp_ms"],
                                    "frame_index": item["frame_index"],
                                    "class_id": item["class_id"],
                                    "class_name": item["class_name"],
                                    "confidence": item["confidence"],
                                }
                                for item in provenance["detection_evidence"]
                            ],
                        }
                    )
                print(
                    "REAL_YOLO_PROPOSALS "
                    f"count={proposal_result['candidate_count']} "
                    f"sampled_frames={proposal_result['sampled_frame_count']} "
                    f"inference_seconds={proposal_result['inference_seconds']} "
                    f"elapsed_seconds={proposal_result['elapsed_seconds']} "
                    f"checkpoint={proposal_result['checkpoint_ref']} "
                    f"sha256={proposal_result['checkpoint_sha256']} "
                    f"sampling={proposal_result['sampling_configuration']}"
                )
                print(
                    "REAL_YOLO_SOURCE "
                    + json.dumps(
                        {
                            "path": str(video.resolve()),
                            "sha256": source["metadata"]["sha256"],
                            "duration_ms": source["metadata"]["duration_ms"],
                            "width": source["metadata"]["width"],
                            "height": source["metadata"]["height"],
                            "frame_rate": source["metadata"]["frame_rate"],
                            "database_path": str(path / "inference.sqlite3"),
                        },
                        sort_keys=True,
                    )
                )
                print(
                    "REAL_YOLO_PROPOSAL_DETAILS "
                    + json.dumps(proposal_details, sort_keys=True)
                )


if __name__ == "__main__":
    unittest.main()
