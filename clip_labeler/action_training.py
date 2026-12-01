from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from .support.model_registry import (
    ACTION_CLASS_MAP_VERSION,
    ACTION_CLASSES,
    MODEL_REGISTRY,
    validate_class_map,
)
from .runtime_paths import model_root

from .action_eligibility import ActionSampleRecord, assess_current_action_samples
from .dataset_builder import ActionGroupClassifierDatasetBuilder, DatasetQuota
from .legacy_action_dataset import (
    LegacyActionDatasetAdapter,
    LegacyActionDatasetReport,
    LegacyActionSample,
)
from .media import sha256_file
from .model_targets import ACTION_TARGET


_CANDIDATE_ID = re.compile(r"^[0-9a-f]{32}$")
_CANDIDATE_FORMAT = "clip_labeler_action_cnn_candidate_v1"
_ACTIVE_FORMAT = "clip_labeler_action_cnn_active_v1"
_PREPROCESSING = "Resize(256), CenterCrop(224), ToTensor, ImageNet mean/std"


def _resolve_without_symlinks(value: str | Path) -> Path:
    path = Path(value).expanduser()
    absolute = path if path.is_absolute() else Path.cwd() / path
    for parent in (absolute, *absolute.parents):
        if parent.is_symlink():
            raise ActionTrainingError(f"Action artifact path must not use a symbolic link: {parent}")
    return absolute.resolve()


class ActionTrainingError(ValueError):
    pass


class ActionCNNTrainingService:
    """Trains candidates from one explicitly selected, validated Action source."""

    def __init__(
        self,
        database: Any,
        dataset_root: str | Path,
        quotas: dict[str, dict[str, Any]],
        *,
        candidate_root: str | Path | None = None,
    ):
        self.database = database
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self.builder = ActionGroupClassifierDatasetBuilder(
            self.dataset_root,
            DatasetQuota.from_mapping(quotas["action_group_classifier"]),
            database=database,
        )
        self.candidate_root = _resolve_without_symlinks(
            candidate_root
            if candidate_root is not None
            else model_root() / "action" / "candidates"
        )

    def validate_training_data(
        self, *, data_source: str = "managed"
    ) -> dict[str, Any]:
        if data_source == "legacy":
            return self._validate_legacy_training_data()
        if data_source != "managed":
            raise ActionTrainingError(
                f"Unsupported Action training data source: {data_source!r}"
            )
        dataset_report = self.builder.validate_all_versions()
        if not dataset_report["valid"]:
            raise ActionTrainingError(
                "Managed Action manifests are invalid: "
                + "; ".join(dataset_report["errors"])
            )
        active_samples, stale_sample_count, incomplete_groups = self._current_samples()
        class_counts = {
            label: {"train": 0, "validation": 0}
            for label in ACTION_CLASSES
        }
        source_splits = {}
        unsupported_splits = set()
        for sample in active_samples:
            metadata = sample["metadata"]
            action_class = metadata["action_class"]
            split = metadata["split"]
            if split not in ("train", "validation"):
                unsupported_splits.add(split)
                continue
            class_counts[action_class][split] += 1
            source_splits.setdefault(metadata["source_sha256"], split)

        missing_train = [
            label for label, counts in class_counts.items() if not counts["train"]
        ]
        missing_validation = [
            label for label, counts in class_counts.items() if not counts["validation"]
        ]
        reasons = []
        if len(source_splits) < 2 or set(source_splits.values()) != {"train", "validation"}:
            reasons.append(
                "At least two source videos must populate separate train and validation splits."
            )
        if missing_train:
            reasons.append("Classes missing from training: " + ", ".join(missing_train))
        if missing_validation:
            reasons.append(
                "Classes missing from validation: " + ", ".join(missing_validation)
            )
        if unsupported_splits:
            reasons.append(
                "Unsupported Action training splits: "
                + ", ".join(sorted(unsupported_splits))
            )
        ready = (
            bool(active_samples)
            and len(source_splits) >= 2
            and set(source_splits.values()) == {"train", "validation"}
            and not missing_train
            and not missing_validation
            and not unsupported_splits
        )
        return {
            "valid": dataset_report["valid"],
            "training_ready": ready,
            "sample_count": len(active_samples),
            "class_counts": class_counts,
            "source_split_count": len(source_splits),
            "dataset_versions": dataset_report["versions"],
            "missing_train_classes": missing_train,
            "missing_validation_classes": missing_validation,
            "stale_sample_count": stale_sample_count,
            "incomplete_groups": incomplete_groups,
            "training_readiness_reasons": reasons,
            "data_source": "managed",
            "source_video_provenance_available": True,
        }

    def _inspect_legacy_dataset(self) -> LegacyActionDatasetReport:
        return LegacyActionDatasetAdapter(
            self.dataset_root / "action_classifier_data"
        ).inspect()

    def _validate_legacy_training_data(self) -> dict[str, Any]:
        legacy_report = self._inspect_legacy_dataset()
        class_counts = {
            label: {
                "train": legacy_report.class_counts["train"][label],
                "validation": legacy_report.class_counts["val"][label],
            }
            for label in ACTION_CLASSES
        }
        missing_train = [
            label for label, counts in class_counts.items() if not counts["train"]
        ]
        missing_validation = [
            label
            for label, counts in class_counts.items()
            if not counts["validation"]
        ]
        reasons = [
            issue.message
            for issue in legacy_report.issues
            if issue.severity == "error"
        ]
        if missing_train:
            reasons.append(
                "Classes missing from legacy training split: "
                + ", ".join(missing_train)
            )
        if missing_validation:
            reasons.append(
                "Classes missing from legacy validation split: "
                + ", ".join(missing_validation)
            )
        if legacy_report.validation_leakage_groups:
            reasons.append(
                "Exact image duplicates across train and validation must be resolved "
                "before this dataset can be used for training."
            )
        return {
            "valid": (
                legacy_report.root_status == "ready"
                and legacy_report.class_map_status == "valid"
                and not any(
                    issue.severity == "error" for issue in legacy_report.issues
                )
            ),
            "training_ready": legacy_report.training_ready,
            "sample_count": legacy_report.usable_count,
            "class_counts": class_counts,
            "source_split_count": None,
            "dataset_versions": [],
            "missing_train_classes": missing_train,
            "missing_validation_classes": missing_validation,
            "stale_sample_count": 0,
            "incomplete_groups": [],
            "training_readiness_reasons": list(dict.fromkeys(reasons)),
            "data_source": "legacy",
            "source_video_provenance_available": False,
            "dataset_fingerprint": legacy_report.fingerprint,
            "legacy_report": legacy_report,
        }

    def train_candidate(
        self,
        *,
        data_source: str = "managed",
        epochs: int = 25,
        batch_size: int = 8,
        learning_rate: float = 0.0001,
        cancel_event: Any | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        for value, name in ((epochs, "epochs"), (batch_size, "batch_size")):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or learning_rate <= 0
        ):
            raise ValueError("learning_rate must be a positive number.")

        report = self.validate_training_data(data_source=data_source)
        if not report["training_ready"]:
            raise ActionTrainingError(
                "Action training is blocked: "
                + "; ".join(report["training_readiness_reasons"])
            )
        if data_source == "legacy":
            legacy_report = report["legacy_report"]
            samples = list(legacy_report.usable_samples)
            source_manifest_hashes = {}
            dataset_fingerprint = legacy_report.fingerprint
            sample_snapshot = {
                sample.relative_path: sample.sha256 for sample in samples
            }
        else:
            samples, _, _ = self._current_samples()
            source_manifest_hashes = self._manifest_hashes()
            dataset_fingerprint = None
            sample_snapshot = {
                sample["sample_id"]: sample["image_sha256"] for sample in samples
            }
        self.candidate_root.mkdir(parents=True, exist_ok=True)
        if self.candidate_root.is_symlink():
            raise ActionTrainingError("Action candidate directory must not be a symbolic link.")
        candidate_id = uuid.uuid4().hex
        destination = self.candidate_root / candidate_id
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite Action candidate: {destination}")

        import torch
        from torch import nn, optim
        from torch.utils.data import DataLoader
        from torchvision import transforms

        from .support.cnn.cnn_model import create_pytorch_model

        with tempfile.TemporaryDirectory(prefix="girlpacker-action-training-") as temp_name:
            temp_root = Path(temp_name)
            train_root, validation_root = self._training_image_roots(
                data_source, temp_root, samples
            )
            image_transform = transforms.Compose(
                [
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        [0.485, 0.456, 0.406],
                        [0.229, 0.224, 0.225],
                    ),
                ]
            )
            train_data, validation_data = self._load_imagefolder_datasets(
                train_root, validation_root, image_transform
            )
            expected_map = {
                name: index for name, index in ACTION_CLASSES.items()
            }
            if train_data.class_to_idx != expected_map or validation_data.class_to_idx != expected_map:
                raise ActionTrainingError(
                    "Staged Action class ordering differs from the shipped class map."
                )
            if not train_data or not validation_data:
                raise ActionTrainingError("Training and validation samples are both required.")

            torch.manual_seed(202603)
            device = torch.device("cpu")
            model = create_pytorch_model(len(ACTION_CLASSES)).to(device)
            for parameter in model.parameters():
                parameter.requires_grad = True
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.AdamW(model.parameters(), lr=float(learning_rate))
            train_loader = DataLoader(
                train_data, batch_size=batch_size, shuffle=True, num_workers=0
            )
            validation_loader = DataLoader(
                validation_data, batch_size=batch_size, shuffle=False, num_workers=0
            )
            epoch_metrics = []
            for epoch in range(epochs):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Action candidate training was cancelled.")
                train_loss, train_correct = self._run_epoch(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    device,
                    training=True,
                )
                (
                    validation_loss,
                    validation_correct,
                    confusion,
                    calibration,
                ) = self._validate_epoch(
                    model,
                    validation_loader,
                    criterion,
                    device,
                    len(ACTION_CLASSES),
                )
                metrics = {
                    "epoch": epoch + 1,
                    "train_loss": train_loss / len(train_data),
                    "train_accuracy": train_correct / len(train_data),
                    "validation_loss": validation_loss / len(validation_data),
                    "validation_accuracy": validation_correct / len(validation_data),
                    "confusion_matrix": confusion,
                    "calibration": calibration,
                }
                epoch_metrics.append(metrics)
                if progress_callback is not None:
                    progress_callback(metrics)

            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Action candidate training was cancelled.")
            model.eval()
            latest_report = self.validate_training_data(data_source=data_source)
            if data_source == "legacy":
                latest_legacy_report = latest_report["legacy_report"]
                latest_snapshot = {
                    sample.relative_path: sample.sha256
                    for sample in latest_legacy_report.usable_samples
                }
                source_changed = (
                    latest_legacy_report.fingerprint != dataset_fingerprint
                    or latest_snapshot != sample_snapshot
                )
            else:
                latest_samples, _, _ = self._current_samples()
                latest_snapshot = {
                    sample["sample_id"]: sample["image_sha256"]
                    for sample in latest_samples
                }
                source_changed = (
                    latest_snapshot != sample_snapshot
                    or self._manifest_hashes() != source_manifest_hashes
                )
            if not latest_report["training_ready"] or source_changed:
                raise ActionTrainingError(
                    "Action training data changed during training; the candidate was not published."
                )
            final_metrics = epoch_metrics[-1]
            candidate_stage = Path(
                tempfile.mkdtemp(prefix=f".{candidate_id}.", dir=self.candidate_root)
            )
            try:
                checkpoint_path = candidate_stage / "checkpoint.pth"
                torch.save(model.cpu().state_dict(), checkpoint_path)
                class_map = {name: index for name, index in ACTION_CLASSES.items()}
                class_map_path = candidate_stage / "class_map.json"
                class_map_path.write_text(
                    json.dumps(class_map, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                validation_summary = self._validation_summary(
                    final_metrics["confusion_matrix"]
                )
                metadata = {
                    "format": _CANDIDATE_FORMAT,
                    "candidate_id": candidate_id,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "target_contract": ACTION_TARGET.contract(),
                    "input_contract": (
                        (
                            "Read-only legacy ImageFolder images, with labels from the "
                            "canonical class folders and the existing train/val split; "
                            "source-video provenance is unavailable."
                        )
                        if data_source == "legacy"
                        else (
                            "Three verified, non-near-duplicate action_event crops spanning "
                            "at least 1000 ms per reviewed Clip; each crop is a separate frame input."
                        )
                    ),
                    "preprocessing": _PREPROCESSING,
                    "class_map": class_map,
                    "class_map_version": ACTION_CLASS_MAP_VERSION,
                    "class_map_contract_sha256": self.builder.class_map_sha256(),
                    "class_map_file_sha256": sha256_file(class_map_path),
                    "dataset_source": data_source,
                    "dataset_root": str(
                        self.dataset_root / "action_classifier_data"
                        if data_source == "legacy"
                        else self.dataset_root
                    ),
                    "dataset_versions": source_manifest_hashes,
                    "dataset_fingerprint": dataset_fingerprint,
                    "sample_count": len(samples),
                    "sample_provenance": [
                        (
                            {
                                "sample_id": sample.relative_path,
                                "dataset_version": "legacy_imagefolder",
                                "image_sha256": sample.sha256,
                                "metadata": {
                                    "class_map_version": ACTION_CLASS_MAP_VERSION,
                                    "action_class": sample.class_name,
                                    "class_id": sample.class_id,
                                    "split": sample.split,
                                    "relative_path": sample.relative_path,
                                    "source_video_provenance": "unavailable",
                                },
                            }
                            if data_source == "legacy"
                            else {
                                "sample_id": sample["sample_id"],
                                "dataset_version": sample["dataset_version"],
                                "image_sha256": sample["image_sha256"],
                                "metadata": sample["metadata"],
                            }
                        )
                        for sample in samples
                    ],
                    "source_group_count": report["source_split_count"],
                    "source_video_provenance_available": (
                        data_source != "legacy"
                    ),
                    "training": {
                        "epochs": epochs,
                        "batch_size": batch_size,
                        "learning_rate": float(learning_rate),
                        "seed": 202603,
                        "device": str(device),
                        "torch_version": torch.__version__,
                    },
                    "validation": {
                        "status": "completed",
                        "all_classes_train_and_validation": True,
                        "metrics": final_metrics,
                        "per_class": validation_summary,
                        "calibration": final_metrics["calibration"],
                        "note": (
                            "Metrics describe this held-out source-video split; "
                            "no accuracy threshold or calibration claim is implied."
                        ),
                    },
                    "epochs": epoch_metrics,
                    "checkpoint_sha256": sha256_file(checkpoint_path),
                }
                metadata_path = candidate_stage / "candidate.json"
                metadata_path.write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                self._validate_candidate_files(candidate_stage, metadata)
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Action candidate training was cancelled.")
                os.replace(candidate_stage, destination)
            except Exception:
                if candidate_stage.exists():
                    shutil.rmtree(candidate_stage)
                raise

        return {
            "candidate_id": candidate_id,
            "path": str(destination),
            "sample_count": len(samples),
            "metrics": final_metrics,
            "validation": validation_summary,
        }

    def _current_samples(self) -> tuple[list[dict[str, Any]], int, list[str]]:
        records = []
        for version in self.builder.list_versions():
            root = self.builder._existing_version_root(version)
            manifest = self.builder._read_manifest(root / "manifest.json")
            records.extend(
                ActionSampleRecord(version, root, sample)
                for sample in manifest.get("samples", [])
            )
        report = assess_current_action_samples(self.database, records)
        return (
            list(report.usable_samples),
            report.stale_sample_count,
            list(report.incomplete_groups),
        )

    def _manifest_hashes(self) -> dict[str, str]:
        result = {}
        for version in self.builder.list_versions():
            manifest = self.builder._existing_version_root(version) / "manifest.json"
            result[version] = sha256_file(manifest)
        return result

    def _training_image_roots(
        self,
        data_source: str,
        staging_root: Path,
        samples: list[dict[str, Any]] | list[LegacyActionSample],
    ) -> tuple[Path, Path]:
        if data_source == "legacy":
            legacy_root = self.dataset_root / "action_classifier_data"
            return legacy_root / "train", legacy_root / "val"
        if data_source == "managed":
            return self._stage_image_folders(staging_root, samples)
        raise ActionTrainingError(
            f"Unsupported Action training data source: {data_source!r}"
        )

    @staticmethod
    def _load_imagefolder_datasets(train_root, validation_root, image_transform):
        from torchvision import datasets

        return (
            datasets.ImageFolder(str(train_root), image_transform),
            datasets.ImageFolder(str(validation_root), image_transform),
        )

    @staticmethod
    def _stage_image_folders(
        root: Path,
        samples: list[dict[str, Any]],
    ) -> tuple[Path, Path]:
        train_root = root / "train"
        validation_root = root / "validation"
        for split_root in (train_root, validation_root):
            for label in ACTION_CLASSES:
                (split_root / label).mkdir(parents=True, exist_ok=True)
        for sample in samples:
            split_root = train_root if sample["split"] == "train" else validation_root
            destination = split_root / sample["action_class"] / f"{sample['sample_id']}.jpg"
            if destination.exists():
                raise ActionTrainingError(
                    f"Duplicate sample id in training staging: {sample['sample_id']}"
                )
            shutil.copy2(sample["image_path"], destination)
            if sha256_file(destination) != sample["image_sha256"]:
                raise ActionTrainingError(
                    f"Staged image hash differs from its manifest: {sample['sample_id']}"
                )
            with Image.open(destination) as image:
                image.verify()
        return train_root, validation_root

    @staticmethod
    def _run_epoch(model, loader, criterion, optimizer, device, *, training):
        import torch

        model.train(training)
        total_loss = 0.0
        total_correct = 0
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                if training:
                    loss.backward()
                    optimizer.step()
            total_loss += float(loss.item()) * inputs.size(0)
            total_correct += int((outputs.argmax(dim=1) == labels).sum().item())
        return total_loss, total_correct

    @staticmethod
    def _validate_epoch(model, loader, criterion, device, class_count):
        import torch

        model.eval()
        total_loss = 0.0
        total_correct = 0
        confusion = [[0 for _ in range(class_count)] for _ in range(class_count)]
        calibration_bins = [
            {"count": 0, "confidence_sum": 0.0, "correct_count": 0}
            for _ in range(10)
        ]
        brier_sum = 0.0
        sample_count = 0
        with torch.no_grad():
            for inputs, labels in loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                predictions = outputs.argmax(dim=1)
                probabilities = torch.softmax(outputs, dim=1)
                loss = criterion(outputs, labels)
                total_loss += float(loss.item()) * inputs.size(0)
                total_correct += int((predictions == labels).sum().item())
                one_hot = torch.nn.functional.one_hot(
                    labels, num_classes=class_count
                ).to(dtype=probabilities.dtype)
                brier_sum += float(
                    ((probabilities - one_hot) ** 2).sum(dim=1).sum().item()
                )
                sample_count += int(labels.size(0))
                for expected, predicted in zip(labels.tolist(), predictions.tolist()):
                    confusion[int(expected)][int(predicted)] += 1
                confidences = probabilities.max(dim=1).values.tolist()
                for expected, predicted, confidence in zip(
                    labels.tolist(), predictions.tolist(), confidences
                ):
                    bin_index = min(9, int(float(confidence) * 10))
                    calibration_bins[bin_index]["count"] += 1
                    calibration_bins[bin_index]["confidence_sum"] += float(confidence)
                    calibration_bins[bin_index]["correct_count"] += int(
                        expected == predicted
                    )
        expected_calibration_error = 0.0
        for item in calibration_bins:
            count = item["count"]
            if count:
                mean_confidence = item["confidence_sum"] / count
                accuracy = item["correct_count"] / count
                expected_calibration_error += (
                    count / sample_count
                ) * abs(mean_confidence - accuracy)
        calibration = {
            "expected_calibration_error_10_bins": expected_calibration_error,
            "multiclass_brier_score": brier_sum / sample_count if sample_count else None,
            "bin_count": 10,
        }
        return total_loss, total_correct, confusion, calibration

    @staticmethod
    def _validation_summary(confusion: list[list[int]]) -> dict[str, Any]:
        summary = {}
        for label, index in ACTION_CLASSES.items():
            support = sum(confusion[index])
            true_positive = confusion[index][index]
            predicted_count = sum(row[index] for row in confusion)
            summary[label] = {
                "support": support,
                "recall": true_positive / support if support else None,
                "precision": (
                    true_positive / predicted_count if predicted_count else None
                ),
            }
        return summary

    @staticmethod
    def _validate_candidate_files(candidate_root: Path, metadata: dict[str, Any]) -> None:
        checkpoint = candidate_root / "checkpoint.pth"
        class_map_path = candidate_root / "class_map.json"
        if (
            candidate_root.is_symlink()
            or not checkpoint.is_file()
            or checkpoint.is_symlink()
            or checkpoint.stat().st_size == 0
            or not class_map_path.is_file()
            or class_map_path.is_symlink()
        ):
            raise ActionTrainingError("Action candidate artifacts are incomplete.")
        class_map = json.loads(class_map_path.read_text(encoding="utf-8"))
        checked = validate_class_map(class_map, ACTION_CLASSES)
        if not checked["valid"]:
            raise ActionTrainingError(
                "Candidate class map is invalid: " + "; ".join(checked["errors"])
            )
        if (
            sha256_file(checkpoint) != metadata.get("checkpoint_sha256")
            or sha256_file(class_map_path) != metadata.get("class_map_file_sha256")
        ):
            raise ActionTrainingError("Action candidate artifact hashes do not match metadata.")


class ActionModelActivationService:
    """Atomically selects a validated candidate without replacing its source files."""

    def __init__(
        self,
        *,
        candidate_root: str | Path | None = None,
        activation_state_path: str | Path | None = None,
        baseline_checkpoint: str | Path | None = None,
        baseline_class_map: str | Path | None = None,
    ):
        self.candidate_root = _resolve_without_symlinks(
            candidate_root
            if candidate_root is not None
            else model_root() / "action" / "candidates"
        )
        self.activation_state_path = _resolve_without_symlinks(
            activation_state_path
            if activation_state_path is not None
            else model_root() / "action" / "action_active.json"
        )
        self.baseline_checkpoint = _resolve_without_symlinks(
            baseline_checkpoint
            if baseline_checkpoint is not None
            else MODEL_REGISTRY["action"].resolved_checkpoint()
        )
        class_map_path = (
            baseline_class_map
            if baseline_class_map is not None
            else (
                root / MODEL_REGISTRY["action"].class_map
                if MODEL_REGISTRY["action"].class_map
                else None
            )
        )
        if class_map_path is None:
            raise ActionTrainingError("The shipped Action class map is not configured.")
        self.baseline_class_map = _resolve_without_symlinks(class_map_path)

    def list_candidates(self) -> list[dict[str, Any]]:
        if not self.candidate_root.exists():
            return []
        if self.candidate_root.is_symlink():
            raise ActionTrainingError("Action candidate directory must not be a symbolic link.")
        candidates = []
        for path in sorted(self.candidate_root.iterdir()):
            if path.is_symlink() or not path.is_dir() or not _CANDIDATE_ID.fullmatch(path.name):
                continue
            metadata_path = path / "candidate.json"
            if not metadata_path.is_file() or metadata_path.is_symlink():
                continue
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self._validate_candidate(path, metadata)
            candidates.append(metadata)
        return candidates

    def active_state(self) -> dict[str, Any] | None:
        return self._read_activation_state()

    def activate(self, candidate_id: str) -> dict[str, Any]:
        if not isinstance(candidate_id, str) or not _CANDIDATE_ID.fullmatch(candidate_id):
            raise ValueError("Invalid Action candidate id.")
        candidate_root = self.candidate_root / candidate_id
        if candidate_root.is_symlink() or not candidate_root.is_dir():
            raise FileNotFoundError(f"Action candidate does not exist: {candidate_id}")
        metadata_path = candidate_root / "candidate.json"
        if not metadata_path.is_file() or metadata_path.is_symlink():
            raise FileNotFoundError(f"Action candidate does not exist: {candidate_id}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self._validate_candidate(candidate_root, metadata)
        if metadata["validation"].get("status") != "completed" or not metadata[
            "validation"
        ].get("all_classes_train_and_validation"):
            raise ActionTrainingError(
                "Only candidates with complete source-level validation can be activated."
            )

        previous = self._read_activation_state()
        if previous and previous["candidate_id"] == candidate_id:
            return previous
        history = list(previous.get("history", [])) if previous else []
        if previous:
            history.append(
                {
                    "candidate_id": previous["candidate_id"],
                    "candidate_metadata_sha256": previous.get(
                        "candidate_metadata_sha256"
                    ),
                    "checkpoint_sha256": previous["checkpoint_sha256"],
                    "class_map_file_sha256": previous["class_map_file_sha256"],
                    "deactivated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        else:
            history.append(
                {
                    "candidate_id": None,
                    "checkpoint_path": str(self.baseline_checkpoint),
                    "checkpoint_sha256": (
                        sha256_file(self.baseline_checkpoint)
                        if self.baseline_checkpoint.is_file()
                        else None
                    ),
                    "class_map_path": str(self.baseline_class_map),
                    "class_map_file_sha256": (
                        sha256_file(self.baseline_class_map)
                        if self.baseline_class_map.is_file()
                        else None
                    ),
                    "deactivated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        state = {
            "format": _ACTIVE_FORMAT,
            "active_model": "candidate",
            "candidate_id": candidate_id,
            "class_map_version": ACTION_CLASS_MAP_VERSION,
            "candidate_metadata_sha256": sha256_file(metadata_path),
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "class_map_file_sha256": metadata["class_map_file_sha256"],
            "activated_at": datetime.now(timezone.utc).isoformat(),
            "history": history,
        }
        self.activation_state_path.parent.mkdir(parents=True, exist_ok=True)
        if self.activation_state_path.is_symlink():
            raise ActionTrainingError("Action activation state must not be a symbolic link.")
        temporary = self.activation_state_path.with_name(
            f".{self.activation_state_path.name}.{uuid.uuid4().hex}.pending"
        )
        try:
            temporary.write_text(
                json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(temporary, self.activation_state_path)
        finally:
            temporary.unlink(missing_ok=True)
        return state

    def deactivate(self) -> dict[str, Any]:
        previous = self._read_activation_state()
        if previous is None:
            return {
                "format": _ACTIVE_FORMAT,
                "active_model": "shipped",
                "candidate_id": None,
                "history": [],
            }
        if previous["active_model"] == "shipped":
            return previous
        history = list(previous.get("history", []))
        history.append(
            {
                "candidate_id": previous["candidate_id"],
                "candidate_metadata_sha256": previous.get(
                    "candidate_metadata_sha256"
                ),
                "checkpoint_sha256": previous["checkpoint_sha256"],
                "class_map_file_sha256": previous["class_map_file_sha256"],
                "deactivated_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        state = {
            "format": _ACTIVE_FORMAT,
            "active_model": "shipped",
            "candidate_id": None,
            "checkpoint_sha256": (
                sha256_file(self.baseline_checkpoint)
                if self.baseline_checkpoint.is_file()
                else None
            ),
            "class_map_file_sha256": (
                sha256_file(self.baseline_class_map)
                if self.baseline_class_map.is_file()
                else None
            ),
            "activated_at": datetime.now(timezone.utc).isoformat(),
            "history": history,
        }
        self._write_activation_state(state)
        return state

    def _write_activation_state(self, state: dict[str, Any]) -> None:
        self.activation_state_path.parent.mkdir(parents=True, exist_ok=True)
        if self.activation_state_path.is_symlink():
            raise ActionTrainingError("Action activation state must not be a symbolic link.")
        temporary = self.activation_state_path.with_name(
            f".{self.activation_state_path.name}.{uuid.uuid4().hex}.pending"
        )
        try:
            temporary.write_text(
                json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(temporary, self.activation_state_path)
        finally:
            temporary.unlink(missing_ok=True)

    def _read_activation_state(self) -> dict[str, Any] | None:
        if not self.activation_state_path.exists():
            return None
        if self.activation_state_path.is_symlink():
            raise ActionTrainingError("Action activation state must not be a symbolic link.")
        state = json.loads(self.activation_state_path.read_text(encoding="utf-8"))
        if (
            not isinstance(state, dict)
            or state.get("format") != _ACTIVE_FORMAT
        ):
            raise ActionTrainingError("Action activation state is malformed.")
        if state.get("active_model") == "shipped" and state.get("candidate_id") is None:
            return state
        if (
            state.get("active_model") != "candidate"
            or not isinstance(state.get("candidate_id"), str)
            or not _CANDIDATE_ID.fullmatch(state["candidate_id"])
        ):
            raise ActionTrainingError("Action activation state is malformed.")
        active_root = self.candidate_root / state["candidate_id"]
        active_metadata = json.loads(
            (active_root / "candidate.json").read_text(encoding="utf-8")
        )
        self._validate_candidate(active_root, active_metadata)
        if (
            active_metadata["checkpoint_sha256"] != state.get("checkpoint_sha256")
            or active_metadata["class_map_file_sha256"]
            != state.get("class_map_file_sha256")
            or state.get("class_map_version", ACTION_CLASS_MAP_VERSION)
            != ACTION_CLASS_MAP_VERSION
            or (
                state.get("candidate_metadata_sha256") is not None
                and sha256_file(active_root / "candidate.json")
                != state["candidate_metadata_sha256"]
            )
        ):
            raise ActionTrainingError("Active Action candidate hash differs from its state.")
        return state

    @staticmethod
    def _validate_candidate(candidate_root: Path, metadata: dict[str, Any]) -> None:
        if (
            metadata.get("format") != _CANDIDATE_FORMAT
            or metadata.get("candidate_id") != candidate_root.name
            or metadata.get("target_contract") != ACTION_TARGET.contract()
            or metadata.get("class_map_version", ACTION_CLASS_MAP_VERSION)
            != ACTION_CLASS_MAP_VERSION
        ):
            raise ActionTrainingError("Action candidate metadata is incompatible.")
        if "sample_provenance" in metadata:
            samples = metadata["sample_provenance"]
            if (
                not isinstance(samples, list)
                or metadata.get("sample_count") != len(samples)
                or not samples
                or any(
                    not isinstance(sample, dict)
                    or not isinstance(sample.get("sample_id"), str)
                    or not isinstance(sample.get("dataset_version"), str)
                    or not isinstance(sample.get("metadata"), dict)
                    or sample["metadata"].get("class_map_version", ACTION_CLASS_MAP_VERSION)
                    != ACTION_CLASS_MAP_VERSION
                    for sample in samples
                )
                or len({sample["sample_id"] for sample in samples}) != len(samples)
            ):
                raise ActionTrainingError(
                    "Action candidate sample provenance is incomplete or incompatible."
                )
        ActionCNNTrainingService._validate_candidate_files(candidate_root, metadata)
