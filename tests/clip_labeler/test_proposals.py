import hashlib
import os
import shutil
import subprocess
import sys
import threading
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication

from clip_labeler.support.model_registry import YOLO_CLASSES
from clip_labeler.db import DatasetDatabase
from clip_labeler.media import MediaService
from clip_labeler.proposals import ProposalGenerationService
from clip_labeler import proposal_process as proposal_process_module
from clip_labeler.proposal_process import run_isolated_proposal_generation
from clip_labeler.taxonomy import TaxonomyEngine
from clip_labeler.ui.workers import FunctionWorker


class _FakeModel:
    class_names = [YOLO_CLASSES[index] for index in range(len(YOLO_CLASSES))]


class _FakePipeline:
    def __init__(self, checkpoint: Path, frames: list[dict]):
        self.paths = {"yolo": str(checkpoint)}
        self.confidence_threshold = 0.25
        self.yolo_model = _FakeModel()
        self._model_errors = {}
        self.frames = frames
        self.kwargs = None
        self.cancel_during_analysis = False

    @staticmethod
    def _path(path):
        return str(path)

    def action_video_frame_results(
        self,
        video_path,
        sample_positions=None,
        *,
        sample_interval_seconds=None,
        refinement_window_seconds=None,
        refinement_interval_seconds=None,
        include_action_classifier=True,
        cancel_check=None,
        progress_callback=None,
    ):
        self.kwargs = {
            "video_path": video_path,
            "sample_positions": sample_positions,
            "sample_interval_seconds": sample_interval_seconds,
            "refinement_window_seconds": refinement_window_seconds,
            "refinement_interval_seconds": refinement_interval_seconds,
            "include_action_classifier": include_action_classifier,
        }
        if progress_callback:
            progress_callback(50)
        if self.cancel_during_analysis:
            return {"status": "cancelled", "frames": [], "sampled_frame_count": 0}
        return {
            "status": "suggestions_unclassified",
            "frames": self.frames,
            "sampled_frame_count": len(self.frames),
        }


def _action_frame(timestamp: float, confidence: float, frame_index: int):
    detection = {
        "label": "action_event",
        "class_id": 7,
        "confidence": confidence,
        "bbox": [10.0, 20.0, 80.0, 90.0],
        "detection_id": f"detection-{frame_index}",
        "source_identity": f"source:frame:{frame_index}",
        "model_provenance": {
            "model": "yolo",
            "checkpoint": "best.pt",
            "confidence_threshold": 0.25,
        },
    }
    return {
        "frame_index": frame_index,
        "timestamp_seconds": timestamp,
        "detections": [detection],
    }


class ProposalGenerationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)
        self.db = DatasetDatabase(self.directory / "proposals.sqlite3")
        self.taxonomy = TaxonomyEngine()
        taxonomy_id = f"{self.taxonomy.taxonomy_id}:v{self.taxonomy.taxonomy_version}"
        self.db.register_taxonomy_version(
            taxonomy_id,
            self.taxonomy.taxonomy_id,
            "v1",
            self.taxonomy.schema_version,
            self.taxonomy.taxonomy_snapshot(),
        )
        self.db.create_annotation_dataset(
            "annotations",
            "Proposal test",
            taxonomy_id,
            status="active",
        )
        self.source_path = self.directory / "source.mp4"
        self.source_path.write_bytes(b"isolated test source video")
        self.source_hash = hashlib.sha256(self.source_path.read_bytes()).hexdigest()
        self.db.create_source_video(
            "source",
            "annotations",
            str(self.source_path),
            metadata={"sha256": self.source_hash, "duration_ms": 45_000},
        )
        self.checkpoint = self.directory / "best.pt"
        self.checkpoint.write_bytes(b"fake checkpoint fixture")
        self.frames = [
            _action_frame(1.0, 0.8, 10),
            _action_frame(2.0, 0.7, 20),
            _action_frame(4.0, 0.9, 40),
            _action_frame(10.0, 0.8, 100),
            _action_frame(11.0, 0.9, 110),
            _action_frame(15.0, 0.3, 150),
        ]
        self.frames.extend(
            _action_frame(float(time), 0.75, time * 10)
            for time in range(20, 40)
        )
        self.pipeline = _FakePipeline(self.checkpoint, self.frames)
        self.service = ProposalGenerationService(
            self.db,
            media=MediaService(),
            taxonomy=self.taxonomy,
            pipeline=self.pipeline,
        )

    def tearDown(self):
        self.db.close()
        self.temp_dir.cleanup()

    def test_grouping_handles_gaps_distinct_intervals_and_long_candidates(self):
        result = self.service.generate_for_source(
            "source",
            maximum_duration_seconds=8,
            sample_interval_seconds=1.0,
            minimum_confidence=0.5,
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["candidate_count"], 5)
        self.assertEqual(len(result["created_clip_ids"]), 5)
        self.assertEqual(self.pipeline.confidence_threshold, 0.5)
        self.assertFalse(self.pipeline.kwargs["include_action_classifier"])
        self.assertEqual(self.pipeline.kwargs["sample_interval_seconds"], 1.0)
        self.assertEqual(len(self.pipeline.kwargs["sample_positions"]), 45)

        clips = self.db.list_clips("annotations")
        self.assertEqual(len(clips), 5)
        self.assertTrue(all(clip["workflow_status"] == "proposed" for clip in clips))
        self.assertTrue(all(clip["end_ms"] - clip["start_ms"] <= 8000 for clip in clips))
        self.assertTrue(all(self.db.latest_annotation(clip["id"]) is None for clip in clips))

        long_candidates = []
        for clip in clips:
            details = self.db.get_clip_proposal_provenance(clip["id"])
            provenance = details["provenance"]
            self.assertEqual(details["generation_status"], "completed")
            self.assertEqual(provenance["generation_status"], "completed")
            self.assertEqual(provenance["source_sha256"], self.source_hash)
            self.assertEqual(provenance["class_mapping"]["proposal_class_id"], 7)
            self.assertEqual(provenance["class_mapping"]["proposal_class_name"], "action_event")
            self.assertEqual(provenance["estimated_boundaries"]["semantic_boundary_precision"],
                             "not established")
            self.assertGreaterEqual(details["start_uncertainty_ms"], 0)
            self.assertEqual(provenance["model_id"], "yolo")
            self.assertTrue(
                all(
                    item["confidence"] >= 0.5
                    and item["class_name"] == "action_event"
                    and item["timestamp_ms"] >= 0
                    for item in provenance["detection_evidence"]
                )
            )
            if details["parent_candidate_id"]:
                long_candidates.append(details)
        self.assertEqual(len(long_candidates), 3)
        self.assertEqual(
            len({item["parent_candidate_id"] for item in long_candidates}), 1
        )

    def test_duplicate_run_is_blocked_and_explicit_regeneration_preserves_review(self):
        first = self.service.generate_for_source("source")
        first_clip_id = first["created_clip_ids"][0]
        self.db.set_clip_workflow_status(first_clip_id, "approved")

        duplicate = self.service.generate_for_source("source")
        self.assertEqual(duplicate["status"], "duplicate")
        self.assertEqual(duplicate["existing_status"], "completed")
        self.assertEqual(self.db.get_clip_workflow_state(first_clip_id)["status"], "approved")

        regenerated = self.service.generate_for_source(
            "source", allow_regeneration=True
        )
        self.assertEqual(regenerated["status"], "completed")
        self.assertNotEqual(regenerated["generation_id"], first["generation_id"])
        self.assertEqual(
            self.db.get_clip_workflow_state(first_clip_id)["status"], "approved"
        )
        self.assertEqual(len(self.db.list_clips("annotations")), 8)

    def test_cancellation_during_sampling_persists_no_partial_proposals(self):
        self.pipeline.cancel_during_analysis = True
        result = self.service.generate_for_source("source")
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["candidate_count"], 0)
        self.assertEqual(self.db.list_clips("annotations"), [])
        status = self.db.connection.execute(
            "SELECT status FROM proposal_generation_runs WHERE id = ?",
            (result["generation_id"],),
        ).fetchone()["status"]
        self.assertEqual(status, "cancelled")

    def test_checkpoint_failure_records_failed_generation(self):
        self.pipeline.yolo_model = None
        self.pipeline._model_errors = {"yolo": "checkpoint fixture failed to load"}
        with self.assertRaisesRegex(RuntimeError, "fixture failed to load"):
            self.service.generate_for_source("source")
        status = self.db.connection.execute(
            "SELECT status, error_message FROM proposal_generation_runs"
        ).fetchone()
        self.assertEqual(status["status"], "failed")
        self.assertIn("fixture failed to load", status["error_message"])
        self.assertEqual(self.db.list_clips("annotations"), [])

    def test_changed_source_is_rejected_before_inference(self):
        self.source_path.write_bytes(b"changed source")
        with self.assertRaisesRegex(ValueError, "changed after import"):
            self.service.generate_for_source("source")
        self.assertIsNone(self.pipeline.kwargs)


class ProposalProcessIsolationTests(unittest.TestCase):
    def test_subprocess_cancellation_is_propagated_without_generation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            database_path = directory / "isolated.sqlite3"
            database = DatasetDatabase(database_path)
            try:
                request = {
                    "database_path": str(database_path),
                    "config_path": str(
                        Path(__file__).resolve().parents[2] / "clip_labeler" / "inference.yaml"
                    ),
                    "source_video_id": "missing-source",
                    "maximum_duration_seconds": 14,
                    "sample_interval_seconds": 1.0,
                    "minimum_confidence": 0.25,
                    "allow_regeneration": False,
                    "generation_id": "isolated-cancel-test",
                }
                with patch.dict(
                    os.environ,
                    {"LOCALAPPDATA": str(directory / "local-app-data")},
                ):
                    result = run_isolated_proposal_generation(
                        request,
                        cancel_check=lambda: True,
                        progress_callback=lambda _progress: None,
                    )
                self.assertEqual(result["status"], "cancelled")
                generation_count = database.connection.execute(
                    "SELECT COUNT(*) FROM proposal_generation_runs"
                ).fetchone()[0]
                self.assertEqual(generation_count, 0)
            finally:
                database.close()

    def test_subprocess_failure_is_reported_without_touching_user_data(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            database_path = directory / "isolated.sqlite3"
            database = DatasetDatabase(database_path)
            try:
                request = {
                    "database_path": str(database_path),
                    "config_path": str(
                        Path(__file__).resolve().parents[2] / "clip_labeler" / "inference.yaml"
                    ),
                    "source_video_id": "missing-source",
                    "maximum_duration_seconds": 14,
                    "sample_interval_seconds": 1.0,
                    "minimum_confidence": 0.25,
                    "allow_regeneration": False,
                    "generation_id": "isolated-process-test",
                }
                with patch.dict(
                    os.environ,
                    {"LOCALAPPDATA": str(directory / "local-app-data")},
                ):
                    with self.assertRaisesRegex(RuntimeError, "Unknown Source Video"):
                        run_isolated_proposal_generation(
                            request,
                            cancel_check=threading.Event().is_set,
                            progress_callback=lambda _progress: None,
                        )
                generation_count = database.connection.execute(
                    "SELECT COUNT(*) FROM proposal_generation_runs"
                ).fetchone()[0]
                self.assertEqual(generation_count, 0)
            finally:
                database.close()


_FAKE_PROPOSAL_CHILD = r"""
import json
import os
import sys
import time

events_path, cancel_path, scenario = sys.argv[1:]

def emit(event):
    with open(events_path, "a", encoding="utf-8", newline="\n") as events:
        events.write(json.dumps(event) + "\n")
        events.flush()

if scenario == "cancel_before":
    while not os.path.exists(cancel_path):
        time.sleep(0.01)
    emit({"type": "completed", "payload": {"status": "cancelled"}})
elif scenario == "slow_cancel":
    emit({"type": "progress", "payload": {"percent": 35, "message": "Frame decoded"}})
    while not os.path.exists(cancel_path):
        time.sleep(0.01)
    time.sleep(0.1)
    emit({"type": "completed", "payload": {"status": "cancelled"}})
elif scenario == "ignore_cancel":
    emit({"type": "progress", "payload": {"percent": 35, "message": "Frame decoded"}})
    while True:
        time.sleep(0.1)
elif scenario == "progress_then_nonzero":
    emit({"type": "progress", "payload": {"percent": 35, "message": "Frame decoded"}})
    os._exit(23)
elif scenario == "progress_then_no_terminal":
    emit({"type": "progress", "payload": {"percent": 35, "message": "Frame decoded"}})
elif scenario == "partial_terminal":
    with open(events_path, "a", encoding="utf-8", newline="\n") as events:
        events.write('{"type":"completed"')
        events.flush()
elif scenario == "completed":
    emit({"type": "progress", "payload": {"percent": 100, "message": "Done"}})
    emit({"type": "completed", "payload": {"status": "completed", "candidate_count": 0}})
"""


class ProposalProcessFailureTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _run_fake_child(
        self,
        scenario,
        *,
        cancel_check=lambda: False,
        progress_callback=None,
    ):
        processes = []
        temporary_directories = []
        real_popen = subprocess.Popen

        @contextmanager
        def isolated_temporary_directory(_operation):
            directory = Path(tempfile.mkdtemp(dir=self.directory))
            temporary_directories.append(directory)
            try:
                yield directory
            finally:
                self.assertTrue(
                    all(process.poll() is not None for process in processes),
                    "Temporary artifacts were removed before the child was reaped.",
                )
                shutil.rmtree(directory)

        def launch_fake_child(command, **kwargs):
            _request_path, events_path, cancel_path = command[-3:]
            process = real_popen(
                [
                    sys.executable,
                    "-u",
                    "-c",
                    _FAKE_PROPOSAL_CHILD,
                    str(events_path),
                    str(cancel_path),
                    scenario,
                ],
                **kwargs,
            )
            processes.append(process)
            return process

        progress = []
        callback = progress_callback or progress.append
        with patch.object(
            proposal_process_module,
            "temporary_directory",
            isolated_temporary_directory,
        ), patch.object(
            proposal_process_module.subprocess,
            "Popen",
            side_effect=launch_fake_child,
        ):
            result = run_isolated_proposal_generation(
                {
                    "source_video_id": "synthetic-source",
                    "generation_id": f"synthetic-{scenario}",
                },
                cancel_check=cancel_check,
                progress_callback=callback,
            )
        self.assertTrue(all(not path.exists() for path in temporary_directories))
        return result, progress, processes

    def test_nonzero_child_exit_after_progress_is_reported_and_reaped(self):
        progress = []
        with self.assertRaisesRegex(RuntimeError, "exited abnormally"):
            self._run_fake_child(
                "progress_then_nonzero",
                progress_callback=progress.append,
            )
        self.assertEqual(progress[0]["percent"], 35)

    def test_zero_exit_without_terminal_event_is_explicit_failure(self):
        with self.assertRaisesRegex(RuntimeError, "without a valid terminal result"):
            self._run_fake_child("progress_then_no_terminal")

    def test_partial_event_at_end_of_stream_is_not_a_success(self):
        with self.assertRaisesRegex(RuntimeError, "without a valid terminal result"):
            self._run_fake_child("partial_terminal")

    def test_cancellation_before_processing_is_reported_as_cancelled(self):
        result, progress, processes = self._run_fake_child(
            "cancel_before", cancel_check=lambda: True
        )
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(progress, [])
        self.assertIsNotNone(processes[0].poll())

    def test_cancellation_after_progress_waits_for_slow_operation(self):
        cancellation_requested = threading.Event()
        progress = []
        result, _, processes = self._run_fake_child(
            "slow_cancel",
            cancel_check=cancellation_requested.is_set,
            progress_callback=lambda value: (
                progress.append(value),
                cancellation_requested.set(),
            ),
        )
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(progress[0]["percent"], 35)
        self.assertIsNotNone(processes[0].poll())

    def test_unresponsive_child_is_terminated_and_reaped(self):
        cancellation_requested = threading.Event()
        with patch.object(proposal_process_module, "CANCEL_GRACE_SECONDS", 0.1), patch.object(
            proposal_process_module, "TERMINATE_GRACE_SECONDS", 0.1
        ):
            with self.assertRaisesRegex(RuntimeError, "was terminated"):
                self._run_fake_child(
                    "ignore_cancel",
                    cancel_check=cancellation_requested.is_set,
                    progress_callback=lambda _value: cancellation_requested.set(),
                )

    def test_termination_escalates_to_kill_if_terminate_does_not_reap(self):
        class ResistantProcess:
            pid = 12345

            def __init__(self):
                self.returncode = None
                self.actions = []

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                self.actions.append(("wait", timeout))
                if timeout is not None:
                    raise subprocess.TimeoutExpired("synthetic-child", timeout)
                self.returncode = -9
                return self.returncode

            def terminate(self):
                self.actions.append(("terminate", None))

            def kill(self):
                self.actions.append(("kill", None))
                self.returncode = -9

        process = ResistantProcess()
        with tempfile.TemporaryDirectory() as temporary_directory:
            cancel_path = Path(temporary_directory) / "cancel"
            outcome = proposal_process_module._cancel_and_reap_process(
                process,
                cancel_path,
                logger=proposal_process_module.logging.getLogger(
                    "clip_labeler.test_proposal_process"
                ),
                generation_id="kill-escalation",
            )
        self.assertEqual(outcome, "killed")
        self.assertEqual(
            [action for action, _ in process.actions],
            ["wait", "terminate", "wait", "kill", "wait"],
        )

    def test_valid_completion_is_returned_once_after_progress(self):
        result, progress, processes = self._run_fake_child("completed")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(progress[-1]["percent"], 100)
        self.assertIsNotNone(processes[0].poll())


class WorkerSignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def _run_worker(self, worker, pool):
        results = []
        failures = []
        progress = []
        worker.signals.completed.connect(results.append)
        worker.signals.failed.connect(failures.append)
        worker.signals.progress.connect(progress.append)
        pool.start(worker)
        self.assertTrue(pool.waitForDone(10_000))
        self.application.processEvents()
        return results, failures, progress

    def test_worker_reports_progress_and_completion(self):
        pool = QThreadPool()
        worker = FunctionWorker(
            lambda *, progress_callback: (
                progress_callback({"percent": 50}),
                "finished",
            )[-1],
            with_progress=True,
        )
        results, failures, progress = self._run_worker(worker, pool)
        self.assertEqual(results, ["finished"])
        self.assertEqual(failures, [])
        self.assertEqual(progress, [{"percent": 50}])

    def test_worker_reports_failure_without_success_shaped_fallback(self):
        pool = QThreadPool()

        def fail():
            raise ValueError("fixture failure")

        results, failures, _ = self._run_worker(FunctionWorker(fail), pool)
        self.assertEqual(results, [])
        self.assertEqual(failures[0][1], "ValueError: fixture failure")


if __name__ == "__main__":
    unittest.main()
