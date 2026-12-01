import tempfile
import unittest
from pathlib import Path

from clip_labeler.runtime_paths import (
    REPOSITORY_ROOT,
    default_dataset_storage_root,
    resolve_dataset_storage_root,
    resolve_dataset_task_root,
    validate_dataset_storage_root,
)


class DatasetStorageRootTests(unittest.TestCase):
    def test_default_dataset_root_resolves_below_project_model_root(self):
        root = default_dataset_storage_root()
        self.assertEqual(root.name, "datasets")
        self.assertEqual(root, REPOSITORY_ROOT / "models" / "datasets")
        self.assertNotIn("GirlPacker", str(root))
        self.assertNotIn("\\ai\\datasets", str(root).lower())

    def test_dataset_storage_root_validates_and_creates_missing_directories(self):
        with tempfile.TemporaryDirectory() as temporary:
            candidate = Path(temporary) / "custom" / "datasets"
            metadata = validate_dataset_storage_root(candidate, create_if_missing=True)
            self.assertEqual(metadata["root"], candidate.resolve())
            self.assertTrue(metadata["writable"])
            self.assertGreater(metadata["free_bytes"], 0)

    def test_dataset_task_root_uses_model_task_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task_root = resolve_dataset_task_root(
                "yolo_action_event",
                dataset_root=root,
                version="v2",
                create_if_missing=True,
            )
            self.assertEqual(task_root, root / "yolo_action_event" / "v2")
            self.assertTrue(task_root.is_dir())
            self.assertEqual(
                resolve_dataset_storage_root(root),
                root.resolve(),
            )

    def test_unknown_dataset_tasks_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "Unknown dataset task"):
                resolve_dataset_task_root("other_task", dataset_root=Path(temporary))


if __name__ == "__main__":
    unittest.main()
