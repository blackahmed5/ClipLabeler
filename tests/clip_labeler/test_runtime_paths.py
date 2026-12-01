import os
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from clip_labeler.support.model_registry import MODEL_REGISTRY
from clip_labeler.support.pipeline import Pipeline
from clip_labeler.db import DatasetDatabase
from clip_labeler.runtime_paths import (
    REPOSITORY_ROOT,
    canonical_database_path,
    cleanup_abandoned_temporary_directories,
    cleanup_temporary_directory,
    create_temporary_directory,
    discover_sample_videos,
    default_dataset_storage_root,
    log_directory,
    publish_temporary_directory,
    publish_temporary_file,
    resolve_database_path,
    samples_root,
    settings_directory,
    temporary_directory,
    temporary_root,
    user_state_directory,
    model_root,
)


class RuntimePathTests(unittest.TestCase):
    def test_default_persistent_paths_resolve_to_project_root(self):
        with tempfile.TemporaryDirectory() as directory:
            isolated_appdata = Path(directory) / "appdata"
            with patch.dict(
                os.environ,
                {
                    "CLIP_LABELER_HOME": str(Path(directory) / "user-state"),
                    "LOCALAPPDATA": str(isolated_appdata),
                    "XDG_DATA_HOME": str(Path(directory) / "xdg"),
                },
                clear=False,
            ):
                self.assertEqual(user_state_directory(), REPOSITORY_ROOT.resolve())
                self.assertEqual(
                    resolve_database_path(),
                    REPOSITORY_ROOT / "data" / "clip_labeler.sqlite3",
                )
                self.assertEqual(settings_directory(), REPOSITORY_ROOT / "config")
                self.assertEqual(log_directory(), REPOSITORY_ROOT / "logs")
                self.assertEqual(samples_root(), REPOSITORY_ROOT / "samples")
                self.assertNotIn(str(isolated_appdata), str(resolve_database_path()))
        self.assertEqual(resolve_database_path(), canonical_database_path())

    def test_database_and_model_paths_do_not_depend_on_current_directory(self):
        with tempfile.TemporaryDirectory() as working_directory:
            original_cwd = Path.cwd()
            try:
                os.chdir(working_directory)
                with patch.dict(os.environ, {"CLIP_LABELER_HOME": working_directory}):
                    self.assertEqual(
                        resolve_database_path(),
                        canonical_database_path(),
                    )
                for model_id in ("yolo", "asset", "action"):
                    spec = MODEL_REGISTRY[model_id]
                    self.assertEqual(
                        spec.resolved_checkpoint().parent,
                        model_root() / model_id / "checkpoints",
                    )
                    class_map = spec.resolved_class_map()
                    if class_map is not None:
                        self.assertEqual(
                            class_map.parent, model_root() / model_id / "class_maps"
                        )
            finally:
                os.chdir(original_cwd)

    def test_model_and_dataset_roots_are_project_local_not_user_state(self):
        project_models = (REPOSITORY_ROOT / "models").resolve()
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(
                os.environ,
                {
                    "CLIP_LABELER_HOME": str(Path(directory) / "user-state"),
                    "LOCALAPPDATA": str(Path(directory) / "app-data"),
                    "XDG_DATA_HOME": str(Path(directory) / "xdg"),
                },
                clear=False,
            ):
                self.assertEqual(model_root(), project_models)
                self.assertEqual(
                    MODEL_REGISTRY["yolo"].resolved_checkpoint(),
                    project_models / "yolo" / "checkpoints" / "best.pt",
                )
                self.assertEqual(
                    default_dataset_storage_root(),
                    project_models / "datasets",
                )

    def test_sample_discovery_lists_supported_project_videos_only(self):
        with tempfile.TemporaryDirectory() as directory:
            isolated_project = Path(directory) / "project"
            isolated_samples = isolated_project / "samples"
            isolated_samples.mkdir(parents=True)
            (isolated_samples / "clip.mp4").write_bytes(b"fixture")
            (isolated_samples / "notes.txt").write_text("not a video", encoding="utf-8")
            (isolated_samples / "nested").mkdir()
            (isolated_samples / "nested" / "clip.MKV").write_bytes(b"fixture")

            with patch("clip_labeler.runtime_paths.REPOSITORY_ROOT", isolated_project):
                self.assertEqual(
                    discover_sample_videos(),
                    (
                        (isolated_samples / "nested" / "clip.MKV").resolve(),
                        (isolated_samples / "clip.mp4").resolve(),
                    ),
                )
                with self.assertRaisesRegex(FileNotFoundError, "samples directory"):
                    discover_sample_videos(isolated_project / "missing")

    def test_missing_project_model_does_not_fall_back_to_appdata(self):
        with tempfile.TemporaryDirectory() as directory:
            isolated_project = Path(directory) / "project"
            isolated_appdata = Path(directory) / "appdata"
            old_checkpoint = (
                isolated_appdata
                / "ClipLabeler"
                / "models"
                / "yolo"
                / "checkpoints"
                / "best.pt"
            )
            old_checkpoint.parent.mkdir(parents=True)
            old_checkpoint.write_bytes(b"old external checkpoint sentinel")

            with (
                patch("clip_labeler.runtime_paths.REPOSITORY_ROOT", isolated_project),
                patch.dict(
                    os.environ,
                    {
                        "LOCALAPPDATA": str(isolated_appdata),
                        "CLIP_LABELER_HOME": str(isolated_appdata / "ClipLabeler"),
                    },
                    clear=False,
                ),
            ):
                pipeline = Pipeline(tag_manager=None, config={"ai": {}})
                self.assertEqual(
                    Path(pipeline._path(pipeline.paths["yolo"])),
                    isolated_project / "models" / "yolo" / "checkpoints" / "best.pt",
                )
                self.assertNotEqual(
                    Path(pipeline._path(pipeline.paths["yolo"])),
                    old_checkpoint,
                )
                self.assertIsNone(pipeline.yolo_model)
                self.assertIn("could not be loaded", pipeline._model_errors["yolo"])

    def test_inference_config_resolves_model_paths_under_clip_labeler_model_root(self):
        config_path = Path(__file__).resolve().parents[2] / "clip_labeler" / "inference.yaml"
        configuration = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"CLIP_LABELER_HOME": directory}):
                pipeline = Pipeline(tag_manager=None, config=configuration)
                for model_id in ("yolo", "asset", "action"):
                    self.assertEqual(
                        Path(pipeline._path(pipeline.paths[model_id])),
                        MODEL_REGISTRY[model_id].resolved_checkpoint(),
                    )
                for model_id in ("asset", "action"):
                    self.assertEqual(
                        Path(pipeline._path(pipeline.class_map_paths[model_id])),
                        MODEL_REGISTRY[model_id].resolved_class_map(),
                    )

    def test_explicit_database_injection_preserves_production_default(self):
        with tempfile.TemporaryDirectory() as directory:
            isolated = Path(directory) / "injected.sqlite3"
            self.assertEqual(resolve_database_path(isolated), isolated.resolve())
            self.assertEqual(resolve_database_path(), canonical_database_path())

    def test_test_database_fixture_must_use_an_explicit_temporary_path(self):
        with tempfile.TemporaryDirectory() as directory:
            test_path = Path(directory) / "isolated.sqlite3"
            database = DatasetDatabase(test_path)
            try:
                self.assertEqual(database.db_path, test_path.resolve())
                self.assertNotEqual(database.db_path, canonical_database_path())
                self.assertEqual(database.db_path.parent, Path(directory).resolve())
            finally:
                database.close()

    def test_temporary_directories_are_package_local_and_cleaned(self):
        with temporary_directory("unit-test frames") as directory:
            self.assertEqual(directory.parent, temporary_root())
            self.assertTrue((directory / ".clip-labeler-temp-owner.json").is_file())
            (directory / "frame.jpg").write_bytes(b"fixture")
        self.assertFalse(directory.exists())

    def test_temporary_directory_cleanup_rejects_unmanaged_locations(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "outside Clip Labeler temp"):
                cleanup_temporary_directory(directory)

    def test_abandoned_cleanup_does_not_remove_active_worker_directories(self):
        directory = create_temporary_directory("active-worker")
        try:
            self.assertEqual(
                cleanup_abandoned_temporary_directories(minimum_age_seconds=0),
                [],
            )
            self.assertTrue(directory.is_dir())
        finally:
            cleanup_temporary_directory(directory)

    @unittest.skipUnless(os.name == "nt", "Windows process handles are required.")
    def test_abandoned_cleanup_removes_old_directories_only_for_dead_processes(self):
        directory = create_temporary_directory("dead-worker")
        owner_file = directory / ".clip-labeler-temp-owner.json"
        owner_file.write_text(
            json.dumps(
                {
                    "pid": 2_147_483_647,
                    "created_at": time.time() - 10_000,
                    "operation": "dead-worker",
                }
            ),
            encoding="utf-8",
        )
        removed = cleanup_abandoned_temporary_directories(minimum_age_seconds=0)
        self.assertIn(directory, removed)
        self.assertFalse(directory.exists())

    def test_temporary_export_artifacts_publish_without_owner_markers(self):
        with tempfile.TemporaryDirectory() as output_directory:
            with temporary_directory("unit-test-export") as directory:
                staged_file = directory / "result.json"
                staged_file.write_text("{}", encoding="utf-8")
                output_file = publish_temporary_file(
                    staged_file, Path(output_directory) / "result.json"
                )
                self.assertEqual(output_file.read_text(encoding="utf-8"), "{}")
                self.assertTrue(directory.exists())

            stage = create_temporary_directory("unit-test-dataset")
            (stage / "manifest.json").write_text("{}", encoding="utf-8")
            output_dataset = publish_temporary_directory(
                stage, Path(output_directory) / "dataset"
            )
            self.assertTrue((output_dataset / "manifest.json").is_file())
            self.assertFalse(
                (output_dataset / ".clip-labeler-temp-owner.json").exists()
            )
            self.assertFalse(stage.exists())

    def test_database_workers_reopen_the_injected_database(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "worker.sqlite3"
            ui_database = DatasetDatabase(database_path)
            worker_database = None
            try:
                worker_database = DatasetDatabase(ui_database.db_path)
                self.assertEqual(worker_database.db_path, ui_database.db_path)
                self.assertNotEqual(worker_database.db_path, canonical_database_path())
            finally:
                if worker_database is not None:
                    worker_database.close()
                ui_database.close()


if __name__ == "__main__":
    unittest.main()
