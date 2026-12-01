from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image

from .support.model_registry import ACTION_CLASS_MAP_VERSION, ACTION_CLASSES, YOLO_CLASSES

from .model_targets import ACTION_TARGET, YOLO_TARGET
from .runtime_paths import (
    DATASET_TASKS,
    create_temporary_directory,
    publish_temporary_directory,
    resolve_dataset_storage_root,
    validate_dataset_storage_root,
)


_SHA256 = re.compile(r"[0-9a-f]{64}")
_SAMPLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SPLITS = {"train", "validation", "test"}
_ACTION_GROUP_SHARED_FIELDS = (
    "sample_group_id",
    "sample_group_frame_ids",
    "source_video_id",
    "source_sha256",
    "annotation_dataset_id",
    "clip_id",
    "clip_revision",
    "clip_start_ms",
    "clip_end_ms",
    "split",
    "annotation_id",
    "annotation_revision",
    "annotation_review_status",
    "annotation_origin",
    "taxonomy_version_id",
    "main_tags",
    "action_class",
    "class_map",
    "class_map_version",
    "class_map_sha256",
    "frame_annotation_ids",
    "frame_evidence",
)
_LOCAL_FILE_LOCKS: dict[str, threading.Lock] = {}
_LOCAL_FILE_LOCKS_GUARD = threading.Lock()
_YOLO_VERSION_APPROVAL = object()


class DatasetBuildError(ValueError):
    pass


class DatasetQuotaExceeded(DatasetBuildError):
    def __init__(
        self, task: str, version: str, reasons: list[str], next_version: str
    ):
        self.task = task
        self.version = version
        self.reasons = reasons
        self.next_version = next_version
        super().__init__(
            f"{task}/{version} reached its configured limit ({'; '.join(reasons)}). "
            f"Approve creation of {next_version} before continuing."
        )


class DatasetVersionApprovalRequired(DatasetBuildError):
    pass


class DatasetRotationRecoveryRequired(DatasetBuildError):
    pass


class DatasetRotationQuotaExceeded(DatasetBuildError):
    pass


class InsufficientDatasetSpace(DatasetBuildError):
    pass


@dataclass(frozen=True)
class DatasetQuota:
    max_storage_bytes: int = 5 * 1024**3
    max_samples: int = 10000
    warning_threshold: float = 0.8
    minimum_free_bytes: int = 1024**3

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_storage_bytes, bool)
            or not isinstance(self.max_storage_bytes, int)
            or isinstance(self.max_samples, bool)
            or not isinstance(self.max_samples, int)
            or self.max_storage_bytes <= 0
            or self.max_samples <= 0
        ):
            raise ValueError("Dataset storage and sample limits must be positive.")
        if (
            isinstance(self.warning_threshold, bool)
            or not isinstance(self.warning_threshold, (int, float))
            or not 0 < self.warning_threshold < 1
        ):
            raise ValueError("Dataset warning_threshold must be between 0 and 1.")
        if (
            isinstance(self.minimum_free_bytes, bool)
            or not isinstance(self.minimum_free_bytes, int)
            or self.minimum_free_bytes < 0
        ):
            raise ValueError("Dataset minimum_free_bytes cannot be negative.")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "DatasetQuota":
        return cls(
            max_storage_bytes=value["max_storage_bytes"],
            max_samples=value["max_samples"],
            warning_threshold=value["warning_threshold"],
            minimum_free_bytes=value["minimum_free_bytes"],
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_size(value: bytes | str | Path) -> int:
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Dataset input file does not exist: {path}")
        return path.stat().st_size
    raise TypeError("Dataset files must be bytes or paths to existing files.")


def _copy_input(value: bytes | str | Path, destination: Path) -> None:
    if isinstance(value, bytes):
        destination.write_bytes(value)
    else:
        shutil.copy2(Path(value).expanduser(), destination)


@contextmanager
def _cross_process_file_lock(lock_path: Path):
    key = os.path.normcase(str(lock_path.resolve()))
    with _LOCAL_FILE_LOCKS_GUARD:
        local_lock = _LOCAL_FILE_LOCKS.setdefault(key, threading.Lock())
    with local_lock:
        with lock_path.open("a+b") as lock_file:
            if os.name == "nt":
                import msvcrt

                if lock_file.seek(0, os.SEEK_END) == 0:
                    lock_file.write(b"\0")
                    lock_file.flush()
                while True:
                    lock_file.seek(0)
                    try:
                        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        time.sleep(0.05)
                try:
                    yield
                finally:
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


class TaskDatasetBuilder:
    task_name = ""
    target = None
    manifest_native_training = False

    def __init__(
        self,
        dataset_root: str | Path,
        quota: DatasetQuota,
        *,
        database: Any | None = None,
    ):
        if self.task_name not in DATASET_TASKS:
            raise TypeError("TaskDatasetBuilder must be constructed through a task builder.")
        self.dataset_root = resolve_dataset_storage_root(dataset_root)
        self.task_root = self.dataset_root / self.task_name
        self.quota = quota
        self.database = database
        self._lock_state = threading.local()

    def list_versions(self) -> list[str]:
        if not self.task_root.exists():
            return []
        if self.task_root.is_symlink():
            raise DatasetBuildError(
                f"Dataset task directory must not be a symbolic link: {self.task_root}"
            )
        versions = []
        for path in self.task_root.iterdir():
            if path.is_symlink() and re.fullmatch(r"v[1-9][0-9]*", path.name):
                raise DatasetBuildError(
                    f"Dataset version directory must not be a symbolic link: {path}"
                )
            if path.is_dir() and re.fullmatch(r"v[1-9][0-9]*", path.name):
                versions.append(path.name)
        return sorted(versions, key=lambda value: int(value[1:]))

    def create_initial_version(self) -> Path:
        with self._task_rotation_lock():
            with self._version_lock("v1"):
                if self.list_versions():
                    raise DatasetBuildError(
                        f"{self.task_name} already has a version; create the next version explicitly."
                    )
                return self._create_version_locked("v1")

    def create_next_version(self, *, approved: bool = False) -> Path:
        with self._task_rotation_lock():
            versions = self.list_versions()
            if not versions:
                raise DatasetBuildError("Create the initial v1 dataset version first.")
            next_version = f"v{max(int(value[1:]) for value in versions) + 1}"
            if not approved:
                raise DatasetVersionApprovalRequired(
                    f"Explicit approval is required to create {self.task_name}/{next_version}."
                )
            if self.task_name == "action_group_classifier":
                active = self._collecting_action_versions()
                if len(active) != 1:
                    raise DatasetRotationRecoveryRequired(
                        "Action dataset must have exactly one collecting version before rotation."
                    )
                return self._rotate_action_version_locked(active[0], next_version)
            with self._version_lock(next_version):
                return self._create_version_locked(
                    next_version, approval_token=_YOLO_VERSION_APPROVAL
                )

    def _create_version(self, version: str) -> Path:
        with self._task_rotation_lock():
            with self._version_lock(version):
                if self.task_name == "action_group_classifier" and self.list_versions():
                    raise DatasetBuildError(
                        "Action versions after v1 must be created by the rotation transaction."
                    )
                return self._create_version_locked(version)

    def _create_version_locked(
        self, version: str, *, approval_token: object | None = None
    ) -> Path:
        self._assert_mutation_locks(version)
        if not re.fullmatch(r"v[1-9][0-9]*", version):
            raise ValueError("Dataset version must use a name such as 'v1' or 'v2'.")
        if self.task_name == "yolo_action_event":
            versions = self.list_versions()
            if not versions and version != "v1":
                raise DatasetBuildError(
                    "The initial YOLO dataset version must be v1."
                )
            if versions and (
                approval_token is not _YOLO_VERSION_APPROVAL
                or version != self._next_version_name()
            ):
                raise DatasetVersionApprovalRequired(
                    f"Explicit approval is required to create "
                    f"{self.task_name}/{self._next_version_name()}."
                )
        root_info = validate_dataset_storage_root(
            self.dataset_root, create_if_missing=True
        )
        if root_info["free_bytes"] < self.quota.minimum_free_bytes:
            raise InsufficientDatasetSpace(
                f"Only {root_info['free_bytes']} bytes are free at {self.dataset_root}; "
                f"{self.quota.minimum_free_bytes} bytes must remain available."
            )
        self.task_root.mkdir(parents=True, exist_ok=True)
        if self.task_root.is_symlink():
            raise DatasetBuildError(
                f"Dataset task directory must not be a symbolic link: {self.task_root}"
            )
        target = self.task_root / version
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite dataset version: {target}")
        if self.task_name == "action_group_classifier":
            versions = self.list_versions()
            if versions or version != "v1":
                raise DatasetBuildError(
                    "Action versions after v1 must be created by the rotation transaction."
                )
        target.mkdir()
        manifest = self._empty_manifest(version)
        try:
            projected_size = self._projected_storage_size(target, manifest, 0)
            free_bytes = shutil.disk_usage(self.dataset_root).free
            if free_bytes - projected_size < self.quota.minimum_free_bytes:
                raise InsufficientDatasetSpace(
                    "Creating the dataset version would violate its minimum-free-space quota."
                )
            if projected_size > self.quota.max_storage_bytes:
                raise DatasetBuildError(
                    "The initial dataset manifest exceeds the configured storage limit."
                )
            self._write_initial_manifest_locked(target, manifest, version)
            actual_size = self._tree_size(target)
            if actual_size > self.quota.max_storage_bytes:
                raise DatasetBuildError(
                    "The initial dataset version exceeds the configured storage limit."
                )
        except Exception:
            if target.exists():
                for path in target.iterdir():
                    if path.is_dir() and not path.is_symlink():
                        shutil.rmtree(path)
                    elif path.is_file() and not path.is_symlink():
                        path.unlink()
                target.rmdir()
            raise
        return target

    def _existing_version_root(self, version: str) -> Path:
        if not isinstance(version, str) or not re.fullmatch(r"v[1-9][0-9]*", version):
            raise ValueError("Dataset version must use a name such as 'v1' or 'v2'.")
        version_root = self.task_root / version
        if version_root.is_symlink() or not version_root.is_dir():
            raise FileNotFoundError(f"Dataset version does not exist: {version_root}")
        return version_root

    def version_state(self, version: str) -> str:
        root = self._existing_version_root(version)
        return self._read_version_state(root)

    def _read_version_state(self, version_root: Path) -> str:
        manifest_path = version_root / "manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            return "missing_manifest"
        manifest = self._read_manifest(manifest_path)
        state = manifest.get("state")
        if state in {"collecting", "finalized"}:
            return state
        if state == "validated" and self.task_name != "action_group_classifier":
            return state
        if self.task_name == "action_group_classifier":
            return "legacy_unknown" if state is None else "invalid_state"
        if state is None:
            return "unmanaged"
        return "invalid_state"

    def _ensure_version_writable(self, version_root: Path, operation: str) -> None:
        if not version_root.exists() or version_root.is_symlink() or not version_root.is_dir():
            raise DatasetBuildError(
                f"Dataset version is missing or unsafe during {operation}: {version_root}"
            )
        manifest_path = version_root / "manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise DatasetBuildError(
                f"Dataset version manifest is missing or unsafe during {operation}: {manifest_path}"
            )
        state = self._read_manifest(manifest_path).get("state")
        if state == "collecting":
            return
        if self.task_name != "action_group_classifier" and state is None:
            return
        if state == "finalized":
            raise DatasetBuildError(
                f"Dataset version {version_root.name} is finalized and cannot be mutated during {operation}."
            )
        if self.task_name == "action_group_classifier" and state is None:
            raise DatasetBuildError(
                f"Dataset version {version_root.name} has no explicit lifecycle state "
                f"and is read-only during {operation}."
            )
        if state == "validated":
            raise DatasetBuildError(
                f"Validated dataset version {version_root.name} is immutable during {operation}."
            )
        raise DatasetBuildError(
            f"Dataset version {version_root.name} has an unsupported lifecycle state "
            f"({state!r}) during {operation}."
        )

    def _assert_mutation_locks(self, version: str) -> None:
        if not getattr(self._lock_state, "task_locked", False):
            raise DatasetBuildError(
                "Managed dataset mutation requires the task lock."
            )
        if version not in getattr(self._lock_state, "versions_locked", set()):
            raise DatasetBuildError(
                f"Managed dataset mutation requires the {version} version lock."
            )

    def _assert_task_lock(self) -> None:
        if not getattr(self._lock_state, "task_locked", False):
            raise DatasetBuildError("Action rotation requires the task lock.")

    def _collecting_action_versions(self) -> list[str]:
        if self.task_name != "action_group_classifier":
            return []
        collecting = []
        for version in self.list_versions():
            state = self._read_version_state(self._existing_version_root(version))
            if state == "collecting":
                collecting.append(version)
            elif state in {"missing_manifest", "invalid_state"}:
                raise DatasetRotationRecoveryRequired(
                    f"Action version {version} has an invalid or incomplete lifecycle manifest."
                )
        return collecting

    def _rotation_journal_path(self) -> Path:
        if self.task_name != "action_group_classifier":
            raise DatasetBuildError("Rotation journals are only valid for Action datasets.")
        return self.task_root / ".action-rotation.json"

    def _rotation_stage_path(self, transaction_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", transaction_id):
            raise DatasetBuildError("Action rotation journal has an invalid transaction id.")
        return self.task_root / f".action-rotation-{transaction_id}.stage"

    @staticmethod
    def _write_json_atomically(path: Path, payload: Mapping[str, Any]) -> None:
        encoded = json.dumps(
            payload, ensure_ascii=False, indent=2, sort_keys=True
        ).encode("utf-8")
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.pending")
        try:
            with temporary.open("xb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _write_rotation_journal(self, journal: Mapping[str, Any]) -> None:
        self._assert_task_lock()
        path = self._rotation_journal_path()
        if path.is_symlink():
            raise DatasetRotationRecoveryRequired(
                f"Action rotation journal must not be a symbolic link: {path}"
            )
        self.task_root.mkdir(parents=True, exist_ok=True)
        self._write_json_atomically(path, journal)

    def _read_rotation_journal(self) -> dict[str, Any] | None:
        path = self._rotation_journal_path()
        if not path.exists():
            return None
        if path.is_symlink() or not path.is_file():
            raise DatasetRotationRecoveryRequired(
                f"Action rotation journal is unsafe: {path}"
            )
        try:
            journal = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetRotationRecoveryRequired(
                f"Could not read Action rotation journal {path}: {exc}"
            ) from exc
        required = {
            "schema_version", "transaction_id", "old_version", "new_version",
            "stage_name", "phase", "prepared_manifest_sha256",
        }
        if (
            not isinstance(journal, dict)
            or not required.issubset(journal)
            or journal.get("schema_version") != 1
            or journal.get("phase") not in {
                "preparing", "prepared", "committing", "old_finalized",
                "published", "quota_blocked",
            }
        ):
            raise DatasetRotationRecoveryRequired(
                f"Action rotation journal has an unsupported structure: {path}"
            )
        transaction_id = journal.get("transaction_id")
        old_version = journal.get("old_version")
        new_version = journal.get("new_version")
        if (
            not isinstance(transaction_id, str)
            or not re.fullmatch(r"[0-9a-f]{32}", transaction_id)
            or not isinstance(old_version, str)
            or not re.fullmatch(r"v[1-9][0-9]*", old_version)
            or not isinstance(new_version, str)
            or not re.fullmatch(r"v[1-9][0-9]*", new_version)
            or journal.get("stage_name") != self._rotation_stage_path(transaction_id).name
        ):
            raise DatasetRotationRecoveryRequired(
                "Action rotation journal contains an unsafe version or staging path."
            )
        return journal

    def _verify_rotation_version(
        self, root: Path, version: str, transaction_id: str, expected_hash: str | None
    ) -> dict[str, Any]:
        if root.is_symlink() or not root.is_dir():
            raise DatasetRotationRecoveryRequired(
                f"Prepared Action version is missing or unsafe: {root}"
            )
        entries = list(root.iterdir())
        if len(entries) != 1 or entries[0].name != "manifest.json":
            raise DatasetRotationRecoveryRequired(
                f"Prepared Action version has unexpected files: {root}"
            )
        manifest_path = root / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise DatasetRotationRecoveryRequired(
                f"Prepared Action manifest is missing or unsafe: {manifest_path}"
            )
        manifest = self._read_manifest(manifest_path)
        if (
            manifest.get("task") != self.task_name
            or manifest.get("version") != version
            or manifest.get("state") != "collecting"
            or manifest.get("rotation_transaction_id") != transaction_id
            or manifest.get("samples") != []
            or manifest.get("sample_count") != 0
        ):
            raise DatasetRotationRecoveryRequired(
                f"Prepared Action manifest does not match transaction {transaction_id}."
            )
        digest = _sha256_file(manifest_path)
        if expected_hash is not None and digest != expected_hash:
            raise DatasetRotationRecoveryRequired(
                f"Prepared Action manifest hash differs for transaction {transaction_id}."
            )
        validation = self._validate_manifest_data(root, manifest)
        if not validation["valid"]:
            raise DatasetRotationRecoveryRequired(
                "Prepared Action version failed validation: "
                + "; ".join(validation["errors"])
            )
        return manifest

    def _rotate_action_version_locked(
        self, old_version: str, new_version: str
    ) -> Path:
        self._assert_task_lock()
        if self.task_name != "action_group_classifier":
            raise DatasetBuildError("Only Action datasets support automatic rotation.")
        versions = self.list_versions()
        if new_version in versions or (self.task_root / new_version).exists():
            raise DatasetRotationRecoveryRequired(
                f"Action rotation destination already exists: {self.task_root / new_version}"
            )
        collecting = self._collecting_action_versions()
        if collecting != [old_version]:
            raise DatasetRotationRecoveryRequired(
                "Action rotation requires exactly one verified collecting version."
            )
        transaction_id = uuid.uuid4().hex
        stage = self._rotation_stage_path(transaction_id)
        journal_path = self._rotation_journal_path()
        journal: dict[str, Any] = {
            "schema_version": 1,
            "transaction_id": transaction_id,
            "old_version": old_version,
            "new_version": new_version,
            "stage_name": stage.name,
            "phase": "preparing",
            "prepared_manifest_sha256": None,
        }
        with ExitStack() as stack:
            for version in sorted(
                (old_version, new_version), key=lambda value: int(value[1:])
            ):
                stack.enter_context(self._version_lock(version))
            self._write_rotation_journal(journal)
            try:
                stage.mkdir()
                manifest = self._empty_manifest(new_version)
                manifest["rotation_transaction_id"] = transaction_id
                self._check_rotation_version_quota(stage, manifest, new_version)
                self._write_initial_manifest_locked(stage, manifest, new_version)
                self._check_rotation_version_quota(
                    stage, manifest, new_version
                )
                prepared_hash = _sha256_file(stage / "manifest.json")
                self._verify_rotation_version(stage, new_version, transaction_id, prepared_hash)
                journal["prepared_manifest_sha256"] = prepared_hash
                journal["phase"] = "prepared"
                self._write_rotation_journal(journal)
                journal["phase"] = "committing"
                self._write_rotation_journal(journal)

                self._finalize_action_version_locked(old_version, transaction_id)
                journal["phase"] = "old_finalized"
                self._write_rotation_journal(journal)

                destination = self.task_root / new_version
                if destination.exists():
                    raise DatasetRotationRecoveryRequired(
                        f"Action rotation destination appeared during commit: {destination}"
                    )
                self._check_rotation_version_quota(
                    stage,
                    self._read_manifest(stage / "manifest.json"),
                    new_version,
                )
                finalized_manifest = self._read_manifest(
                    self._existing_version_root(old_version) / "manifest.json"
                )
                self._check_rotation_version_quota(
                    self._existing_version_root(old_version),
                    finalized_manifest,
                    old_version,
                )
                os.rename(stage, destination)
                self._verify_rotation_version(
                    destination, new_version, transaction_id, prepared_hash
                )
                self._check_rotation_version_quota(
                    destination,
                    self._read_manifest(destination / "manifest.json"),
                    new_version,
                )
                journal["phase"] = "published"
                self._write_rotation_journal(journal)
                self._assert_single_collecting_action_version(new_version)
                self._finish_rotation_journal(journal_path)
                return destination
            except (DatasetRotationQuotaExceeded, InsufficientDatasetSpace):
                journal["phase"] = "quota_blocked"
                self._write_rotation_journal(journal)
                raise
            except Exception:
                try:
                    self._recover_action_rotation_locked()
                except DatasetRotationRecoveryRequired:
                    raise
                raise

    def _finalize_action_version_locked(
        self, version: str, transaction_id: str
    ) -> None:
        self._assert_mutation_locks(version)
        journal = self._read_rotation_journal()
        if (
            journal is None
            or journal.get("transaction_id") != transaction_id
            or journal.get("phase") not in {"committing", "old_finalized", "published"}
            or journal.get("old_version") != version
        ):
            raise DatasetBuildError(
                "Action finalization requires an authorized rotation transaction."
            )
        root = self._existing_version_root(version)
        manifest_path = root / "manifest.json"
        manifest = self._read_manifest(manifest_path)
        if manifest.get("state") == "finalized":
            return
        if manifest.get("state") != "collecting":
            raise DatasetRotationRecoveryRequired(
                f"Action version {version} cannot be finalized from state "
                f"{manifest.get('state')!r}."
            )
        manifest["state"] = "finalized"
        manifest["finalized_at"] = datetime.now(timezone.utc).isoformat()
        manifest["finalization_reason"] = "automatic quota rotation"
        manifest["rotation_transaction_id"] = transaction_id
        self._check_rotation_version_quota(root, manifest, version)
        self._write_manifest_file(
            root, manifest, rotation_transaction_id=transaction_id
        )
        self._check_rotation_version_quota(
            root, self._read_manifest(manifest_path), version
        )

    def _check_rotation_version_quota(
        self, root: Path, manifest: Mapping[str, Any], version: str
    ) -> None:
        projected_size = self._projected_storage_size(root, manifest, 0)
        if projected_size > self.quota.max_storage_bytes:
            raise DatasetRotationQuotaExceeded(
                f"Action version {version} would use {projected_size} bytes, "
                f"exceeding the configured {self.quota.max_storage_bytes}-byte limit."
            )
        current_size = self._tree_size(root)
        required_bytes = max(0, projected_size - current_size)
        free_bytes = shutil.disk_usage(self.dataset_root).free
        if free_bytes - required_bytes < self.quota.minimum_free_bytes:
            raise InsufficientDatasetSpace(
                "Action rotation would violate the configured minimum-free-space quota."
            )

    def _assert_single_collecting_action_version(self, expected: str) -> None:
        collecting = self._collecting_action_versions()
        if collecting != [expected]:
            raise DatasetRotationRecoveryRequired(
                "Action rotation did not produce exactly one collecting version."
            )

    def _finish_rotation_journal(self, journal_path: Path) -> None:
        if journal_path.is_symlink():
            raise DatasetRotationRecoveryRequired(
                f"Action rotation journal is unsafe: {journal_path}"
            )
        journal_path.unlink(missing_ok=True)

    def _recover_action_rotation_locked(self) -> None:
        self._assert_task_lock()
        journal = self._read_rotation_journal()
        if journal is None:
            versions = self.list_versions()
            if not versions:
                return
            collecting = self._collecting_action_versions()
            if len(collecting) > 1:
                raise DatasetRotationRecoveryRequired(
                    "Action dataset has multiple collecting versions without a rotation journal."
                )
            return

        old_version = journal["old_version"]
        new_version = journal["new_version"]
        transaction_id = journal["transaction_id"]
        stage = self._rotation_stage_path(transaction_id)
        destination = self.task_root / new_version
        journal_path = self._rotation_journal_path()
        with ExitStack() as stack:
            for version in sorted(
                (old_version, new_version), key=lambda value: int(value[1:])
            ):
                stack.enter_context(self._version_lock(version))
            old_root = self._existing_version_root(old_version)
            old_state = self._read_version_state(old_root)
            if old_state not in {"collecting", "finalized"}:
                raise DatasetRotationRecoveryRequired(
                    f"Action rotation cannot recover old version {old_version} "
                    f"from state {old_state!r}."
                )

            quota_blocked = journal["phase"] == "quota_blocked"
            if (
                old_state == "collecting"
                and not destination.exists()
                and not quota_blocked
            ):
                if stage.exists():
                    if stage.is_symlink() or not stage.is_dir():
                        raise DatasetRotationRecoveryRequired(
                            f"Action rotation staging path is unsafe: {stage}"
                        )
                    if journal["phase"] == "preparing":
                        shutil.rmtree(stage)
                    else:
                        self._verify_rotation_version(
                            stage,
                            new_version,
                            transaction_id,
                            journal.get("prepared_manifest_sha256"),
                        )
                        shutil.rmtree(stage)
                elif journal["phase"] != "preparing":
                    raise DatasetRotationRecoveryRequired(
                        "Prepared Action rotation staging data is missing."
                    )
                self._assert_single_collecting_action_version(old_version)
                self._finish_rotation_journal(journal_path)
                return

            if (
                quota_blocked
                and old_state == "collecting"
                and not destination.exists()
            ):
                if stage.exists():
                    if stage.is_symlink() or not stage.is_dir():
                        raise DatasetRotationRecoveryRequired(
                            f"Action rotation staging path is unsafe: {stage}"
                        )
                else:
                    stage.mkdir()
                entries = list(stage.iterdir())
                if not entries:
                    manifest = self._empty_manifest(new_version)
                    manifest["rotation_transaction_id"] = transaction_id
                    self._check_rotation_version_quota(
                        stage, manifest, new_version
                    )
                    self._write_initial_manifest_locked(
                        stage, manifest, new_version
                    )
                    self._check_rotation_version_quota(
                        stage, manifest, new_version
                    )
                    journal["prepared_manifest_sha256"] = _sha256_file(
                        stage / "manifest.json"
                    )
                    self._write_rotation_journal(journal)
                elif len(entries) == 1 and entries[0].name == "manifest.json":
                    manifest = self._verify_rotation_version(
                        stage,
                        new_version,
                        transaction_id,
                        journal.get("prepared_manifest_sha256"),
                    )
                    self._check_rotation_version_quota(stage, manifest, new_version)
                    journal["prepared_manifest_sha256"] = _sha256_file(
                        stage / "manifest.json"
                    )
                    self._write_rotation_journal(journal)
                else:
                    raise DatasetRotationRecoveryRequired(
                        f"Quota-blocked Action staging data is unverifiable: {stage}"
                    )

            if destination.exists():
                if destination.is_symlink() or not destination.is_dir():
                    raise DatasetRotationRecoveryRequired(
                        f"Action rotation destination is unsafe: {destination}"
                    )
                published_manifest = self._verify_rotation_version(
                    destination,
                    new_version,
                    transaction_id,
                    journal.get("prepared_manifest_sha256"),
                )
                self._check_rotation_version_quota(
                    destination, published_manifest, new_version
                )
            else:
                if not stage.exists():
                    raise DatasetRotationRecoveryRequired(
                        "Action rotation lost its prepared version after finalization."
                    )
                staged_manifest = self._verify_rotation_version(
                    stage,
                    new_version,
                    transaction_id,
                    journal.get("prepared_manifest_sha256"),
                )
                self._check_rotation_version_quota(
                    stage, staged_manifest, new_version
                )

            try:
                if old_state == "collecting":
                    journal["phase"] = "committing"
                    self._write_rotation_journal(journal)
                    self._finalize_action_version_locked(old_version, transaction_id)
                old_manifest = self._read_manifest(
                    self._existing_version_root(old_version) / "manifest.json"
                )
                self._check_rotation_version_quota(
                    self._existing_version_root(old_version),
                    old_manifest,
                    old_version,
                )
                if not destination.exists():
                    self._check_rotation_version_quota(
                        stage,
                        self._read_manifest(stage / "manifest.json"),
                        new_version,
                    )
                    os.rename(stage, destination)
                published_manifest = self._verify_rotation_version(
                    destination,
                    new_version,
                    transaction_id,
                    journal.get("prepared_manifest_sha256"),
                )
                self._check_rotation_version_quota(
                    destination, published_manifest, new_version
                )
                self._assert_single_collecting_action_version(new_version)
                self._finish_rotation_journal(journal_path)
                return "collecting"
            except (DatasetRotationQuotaExceeded, InsufficientDatasetSpace):
                journal["phase"] = "quota_blocked"
                self._write_rotation_journal(journal)
                raise

    def _empty_manifest(self, version: str) -> dict[str, Any]:
        manifest = {
            "manifest_schema_version": 1,
            "task": self.task_name,
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_schema_version": 1,
            "target_contract": self.target.contract(),
            "class_map": {str(index): label for index, label in enumerate(self.target.labels)},
            "sample_count": 0,
            "storage_size_bytes": 0,
            "validation_status": "not_validated",
            "training_ready": False,
            "training_contract_exported": self.manifest_native_training,
            "manifest_location": "manifest.json",
            "samples": [],
        }
        if self.task_name == "action_group_classifier":
            manifest["state"] = "collecting"
        return manifest

    def add_sample_automatically(
        self,
        sample_id: str,
        files: Mapping[str, bytes | str | Path],
        metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Append a sample; Action rotates on quota while other tasks require approval."""
        self._validate_metadata(metadata, files)
        if "image" not in files:
            raise DatasetBuildError("Automatic versioning requires an image sample.")
        image_digest = self._input_sha256(files["image"])
        with self._task_rotation_lock():
            versions = self.list_versions()
            if not versions:
                version = "v1"
                self._create_version(version)
                versions = [version]
            else:
                version = versions[-1]

            while True:
                duplicate = self._find_existing_sample(
                    versions, sample_id, image_digest, metadata
                )
                if duplicate is not None:
                    return duplicate
                try:
                    with self._version_lock(version):
                        return self._add_sample_unlocked(
                            version, sample_id, files, metadata
                        )
                except DatasetQuotaExceeded as exc:
                    if self.task_name != "action_group_classifier":
                        raise DatasetVersionApprovalRequired(
                            f"Explicit approval is required before creating "
                            f"{self.task_name}/{exc.next_version}."
                        ) from exc
                    current_root = self._existing_version_root(version)
                    current_manifest = self._read_manifest(
                        current_root / "manifest.json"
                    )
                    if not current_manifest.get("samples"):
                        raise DatasetBuildError(
                            "A single sample exceeds the configured version quota."
                        )
                    versions = self.list_versions()
                    latest = versions[-1]
                    if latest != version:
                        version = latest
                        continue
                    version = f"v{int(latest[1:]) + 1}"
                    self._rotate_action_version_locked(latest, version)
                    versions.append(version)

    def add_sample_group_automatically(
        self,
        publication_group_id: str,
        samples: Sequence[
            tuple[str, Mapping[str, bytes | str | Path], Mapping[str, Any]]
        ],
    ) -> list[dict[str, Any]]:
        if self.task_name != "action_group_classifier":
            raise DatasetBuildError(
                "Atomic sample groups are supported only for managed Action data."
            )
        if not isinstance(publication_group_id, str) or not publication_group_id:
            raise ValueError("A non-empty Action publication group id is required.")
        if len(samples) < 3:
            raise DatasetBuildError("An Action publication group requires at least three crops.")
        if len(samples) > self.quota.max_samples:
            raise DatasetBuildError(
                "An Action publication group exceeds the per-version sample-count quota."
            )

        sample_ids = [sample_id for sample_id, _, _ in samples]
        if len(set(sample_ids)) != len(sample_ids):
            raise DatasetBuildError("Action sample ids must be unique within a group.")
        if any(not isinstance(value, str) or not _SAMPLE_ID.fullmatch(value) for value in sample_ids):
            raise ValueError("Sample id must be a simple filename-safe identifier.")

        prepared_samples = []
        image_hashes = set()
        for sample_id, files, source_metadata in samples:
            metadata = dict(source_metadata)
            if metadata.get("sample_group_id") != publication_group_id:
                raise DatasetBuildError(
                    "Action sample metadata does not match the publication group."
                )
            metadata["publication_group_id"] = publication_group_id
            metadata["publication_group_sample_ids"] = sample_ids
            self._validate_metadata(metadata, files)
            if set(files) != {"image"}:
                raise DatasetBuildError("Action publication groups require one image per sample.")
            digest = self._input_sha256(files["image"])
            if digest in image_hashes:
                raise DatasetBuildError(
                    "Identical image content occurs more than once in an Action group."
                )
            image_hashes.add(digest)
            prepared_samples.append((sample_id, files, metadata, digest))
        reference_metadata = prepared_samples[0][2]
        if any(
            metadata.get(field) != reference_metadata.get(field)
            for _, _, metadata, _ in prepared_samples[1:]
            for field in _ACTION_GROUP_SHARED_FIELDS
        ):
            raise DatasetBuildError(
                "Action publication group members do not share one Clip/annotation/evidence identity."
            )
        expected_frame_ids = set(reference_metadata["frame_annotation_ids"])
        selected_frame_ids = {
            metadata["frame_annotation_id"]
            for _, _, metadata, _ in prepared_samples
        }
        if (
            len(expected_frame_ids) != len(reference_metadata["frame_annotation_ids"])
            or selected_frame_ids != expected_frame_ids
            or len(selected_frame_ids) != len(prepared_samples)
        ):
            raise DatasetBuildError(
                "Action publication group must contain one crop for each distinct evidence frame."
            )

        with self._task_rotation_lock():
            versions = self.list_versions()
            existing = self._find_existing_group(prepared_samples, versions)
            if existing is not None:
                return existing
            if not versions:
                version = "v1"
                self._create_version(version)
                versions = [version]
            else:
                version = versions[-1]

            while True:
                try:
                    with self._version_lock(version):
                        return self._add_sample_group_unlocked(
                            version, publication_group_id, prepared_samples
                        )
                except DatasetQuotaExceeded:
                    current_root = self._existing_version_root(version)
                    current_manifest = self._read_manifest(
                        current_root / "manifest.json"
                    )
                    if not current_manifest.get("samples"):
                        raise DatasetBuildError(
                            "An Action event group exceeds the configured version quota."
                        )
                    versions = self.list_versions()
                    latest = versions[-1]
                    if latest != version:
                        version = latest
                        continue
                    version = f"v{int(latest[1:]) + 1}"
                    self._rotate_action_version_locked(latest, version)
                    versions.append(version)

    def _find_existing_group(
        self,
        prepared_samples: Sequence[
            tuple[str, Mapping[str, bytes | str | Path], Mapping[str, Any], str]
        ],
        versions: list[str],
    ) -> list[dict[str, Any]] | None:
        found: dict[str, tuple[str, dict[str, Any]]] = {}
        expected = {sample_id for sample_id, _, _, _ in prepared_samples}
        for version in versions:
            root = self._existing_version_root(version)
            manifest = self._read_manifest(root / "manifest.json")
            for existing in manifest.get("samples", []):
                sample_id = existing.get("sample_id")
                if sample_id in expected:
                    self._verify_persisted_action_sample(existing, version)
                    if sample_id in found:
                        raise DatasetBuildError(
                            f"Action sample id appears in multiple versions: {sample_id}"
                        )
                    found[sample_id] = (version, existing)
        if not found:
            return None
        if set(found) != expected:
            raise DatasetBuildError(
                "A partially published Action group exists; recover or review it before retrying."
            )
        if len({version for version, _ in found.values()}) != 1:
            raise DatasetBuildError(
                "Action publication group members are split across dataset versions."
            )

        results = []
        for sample_id, files, metadata, digest in prepared_samples:
            version, existing = found[sample_id]
            image_record = existing.get("files", {}).get("image", {})
            if (
                image_record.get("sha256") != digest
                or existing.get("metadata") != dict(metadata)
                or existing.get("metadata", {}).get("publication_group_id")
                != metadata.get("publication_group_id")
                or existing.get("metadata", {}).get("publication_group_sample_ids")
                != metadata.get("publication_group_sample_ids")
            ):
                raise FileExistsError(
                    f"Action sample identity already exists with different content: {sample_id}"
                )
            manifest = self._read_manifest(
                self._existing_version_root(version) / "manifest.json"
            )
            results.append({
                "task": self.task_name,
                "version": version,
                "sample_id": sample_id,
                "sample_count": manifest.get("sample_count", 0),
                "storage_size_bytes": manifest.get("storage_size_bytes", 0),
                "warning": False,
                "warning_message": None,
                "training_ready": manifest.get("training_ready", False),
                "already_present": True,
            })
        return results

    def _add_sample_group_unlocked(
        self,
        version: str,
        publication_group_id: str,
        prepared_samples: Sequence[
            tuple[str, Mapping[str, bytes | str | Path], Mapping[str, Any], str]
        ],
    ) -> list[dict[str, Any]]:
        self._assert_mutation_locks(version)
        version_root = self._existing_version_root(version)
        self._ensure_version_writable(version_root, "Action group publication")
        manifest_path = version_root / "manifest.json"
        manifest = self._read_manifest(manifest_path)
        if manifest.get("task") != self.task_name or manifest.get("version") != version:
            raise DatasetBuildError("Dataset manifest does not match its task/version directory.")
        if self.database is None:
            raise DatasetBuildError(
                "A database is required to verify source, Clip, and annotation references."
            )
        existing_ids = {sample.get("sample_id") for sample in manifest.get("samples", [])}
        if existing_ids.intersection(sample[0] for sample in prepared_samples):
            raise FileExistsError("An Action sample id already exists in this dataset version.")
        self._check_write_uniqueness(version, prepared_samples)
        if len(manifest.get("samples", [])) + len(prepared_samples) > self.quota.max_samples:
            raise DatasetQuotaExceeded(
                self.task_name,
                version,
                [f"maximum sample count {self.quota.max_samples}"],
                self._next_version_name(),
            )

        stages: list[Path] = []
        committed: list[Path] = []
        original = json.loads(json.dumps(manifest))
        original_bytes = manifest_path.read_bytes()
        manifest_written = False
        database_rows_written = False
        try:
            sample_entries = []
            additional_size = 0
            for sample_id, files, metadata, _ in prepared_samples:
                self._validate_metadata(metadata, files)
                self._validate_manifest_references(metadata)
                stage = create_temporary_directory("dataset-sample")
                stages.append(stage)
                file_records = {}
                for key, entry in self._prepare_inputs(files).items():
                    staged_file = stage / entry["filename"]
                    _copy_input(files[key], staged_file)
                    self._validate_file(key, staged_file, metadata)
                    file_records[key] = {
                        "path": entry["filename"],
                        "size_bytes": staged_file.stat().st_size,
                        "sha256": _sha256_file(staged_file),
                    }
                sample = {
                    "sample_id": sample_id,
                    "files": file_records,
                    "metadata": dict(metadata),
                }
                (stage / "sample.json").write_text(
                    json.dumps(sample, ensure_ascii=False, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                additional_size += self._staged_directory_size(stage)
                sample_entries.append(sample)

            candidate = json.loads(json.dumps(manifest))
            candidate["samples"].extend(sample_entries)
            candidate["sample_count"] = len(candidate["samples"])
            candidate["validation_status"] = "valid"
            projected_size = self._projected_storage_size(
                version_root, candidate, additional_size
            )
            if projected_size > self.quota.max_storage_bytes:
                raise DatasetQuotaExceeded(
                    self.task_name,
                    version,
                    [f"maximum storage size {self.quota.max_storage_bytes} bytes"],
                    self._next_version_name(),
                )
            manifest_growth = projected_size - self._tree_size(version_root) - additional_size
            staged_transfer = (
                0
                if all(
                    stage.stat().st_dev == self.dataset_root.stat().st_dev
                    for stage in stages
                )
                else additional_size
            )
            needed_free = staged_transfer + max(0, manifest_growth)
            free_bytes = shutil.disk_usage(self.dataset_root).free
            if free_bytes - needed_free < self.quota.minimum_free_bytes:
                raise InsufficientDatasetSpace(
                    "Publishing the Action group would violate its minimum-free-space quota."
                )

            samples_root = version_root / "samples"
            samples_root.mkdir(parents=True, exist_ok=True)
            for stage, sample in zip(stages, sample_entries):
                destination = samples_root / sample["sample_id"]
                publish_temporary_directory(stage, destination)
                committed.append(destination)

            candidate["storage_size_bytes"] = self._tree_size(version_root)
            validation = self._validate_manifest_data(version_root, candidate)
            if not validation["valid"]:
                raise DatasetBuildError(
                    "Action group failed dataset validation: "
                    + "; ".join(validation["errors"])
                )
            candidate["training_ready"] = validation["training_ready"]
            self._write_manifest(version_root, candidate)
            manifest_written = True
            with self.database.transaction() as connection:
                for sample in sample_entries:
                    metadata = sample["metadata"]
                    image = sample["files"]["image"]
                    image_path = (
                        Path(self.task_name)
                        / version
                        / "samples"
                        / sample["sample_id"]
                        / image["path"]
                    ).as_posix()
                    connection.execute(
                        """
                        INSERT INTO managed_action_samples(
                            sample_id, version, publication_group_id,
                            source_video_id, clip_id, annotation_revision_id,
                            frame_annotation_id, split, action_class, image_path,
                            image_sha256, provenance_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sample["sample_id"],
                            version,
                            publication_group_id,
                            metadata["source_video_id"],
                            metadata["clip_id"],
                            metadata["annotation_id"],
                            metadata["frame_annotation_id"],
                            metadata["split"],
                            metadata["action_class"],
                            image_path,
                            image["sha256"],
                            json.dumps(metadata, sort_keys=True),
                        ),
                    )
            database_rows_written = True
            for sample in sample_entries:
                self._verify_persisted_action_sample(sample, version)
            actual_size = self._tree_size(version_root)
            if (
                actual_size > self.quota.max_storage_bytes
                or candidate["sample_count"] > self.quota.max_samples
            ):
                raise DatasetQuotaExceeded(
                    self.task_name,
                    version,
                    ["quota changed while the Action group was being committed"],
                    self._next_version_name(),
                )
            usage = actual_size / self.quota.max_storage_bytes
            sample_usage = candidate["sample_count"] / self.quota.max_samples
            warnings = []
            if usage >= self.quota.warning_threshold:
                warnings.append(f"storage quota is at {usage:.0%}")
            if sample_usage >= self.quota.warning_threshold:
                warnings.append(f"sample count is at {sample_usage:.0%} of its limit")
            return [
                {
                    "task": self.task_name,
                    "version": version,
                    "sample_id": sample["sample_id"],
                    "sample_count": candidate["sample_count"],
                    "storage_size_bytes": actual_size,
                    "warning": bool(warnings),
                    "warning_message": (
                        f"{self.task_name}/{version} warning: {'; '.join(warnings)}."
                        if warnings
                        else None
                    ),
                    "training_ready": candidate["training_ready"],
                }
                for sample in sample_entries
            ]
        except Exception:
            if database_rows_written:
                with self.database.transaction() as connection:
                    connection.executemany(
                        "DELETE FROM managed_action_samples WHERE sample_id = ?",
                        [(sample["sample_id"],) for sample in sample_entries],
                    )
            for path in committed:
                if path.exists():
                    shutil.rmtree(path)
            if manifest_written or manifest_path.read_bytes() != original_bytes:
                self._write_manifest(version_root, original)
            raise
        finally:
            for stage in stages:
                if stage.exists():
                    from .runtime_paths import cleanup_temporary_directory

                    cleanup_temporary_directory(stage)

    def _verify_persisted_action_sample(
        self, sample: Mapping[str, Any], version: str
    ) -> None:
        if self.database is None:
            raise DatasetBuildError(
                "A database is required to verify persisted Action samples."
            )
        sample_id = sample.get("sample_id")
        metadata = sample.get("metadata")
        image = sample.get("files", {}).get("image", {})
        if not isinstance(sample_id, str) or not isinstance(metadata, Mapping):
            raise DatasetBuildError("Persisted Action sample metadata is malformed.")
        expected_relative_path = (
            Path(self.task_name)
            / version
            / "samples"
            / sample_id
            / str(image.get("path", ""))
        ).as_posix()
        row = self.database.connection.execute(
            "SELECT * FROM managed_action_samples WHERE sample_id = ?",
            (sample_id,),
        ).fetchone()
        if row is None:
            raise DatasetBuildError(
                f"Action sample has no database persistence record: {sample_id}"
            )
        if (
            row["version"] != version
            or row["publication_group_id"] != metadata.get("publication_group_id")
            or row["source_video_id"] != metadata.get("source_video_id")
            or row["clip_id"] != metadata.get("clip_id")
            or row["annotation_revision_id"] != metadata.get("annotation_id")
            or row["frame_annotation_id"] != metadata.get("frame_annotation_id")
            or row["split"] != metadata.get("split")
            or row["action_class"] != metadata.get("action_class")
            or row["image_path"] != expected_relative_path
            or row["image_sha256"] != image.get("sha256")
            or json.loads(row["provenance_json"]) != dict(metadata)
        ):
            raise DatasetBuildError(
                f"Action sample database record does not match its manifest: {sample_id}"
            )
        version_root = self._existing_version_root(version)
        sample_root = version_root / "samples" / sample_id
        sample_record_path = sample_root / "sample.json"
        image_path = sample_root / str(image.get("path", ""))
        if not sample_record_path.is_file() or not image_path.is_file():
            raise DatasetBuildError(
                f"Action sample files are incomplete: {sample_id}"
            )
        try:
            sample_record = json.loads(sample_record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetBuildError(
                f"Action sample record is unreadable: {sample_id}"
            ) from exc
        if sample_record != dict(sample):
            raise DatasetBuildError(
                f"Action sample record differs from its manifest: {sample_id}"
            )
        if _sha256_file(image_path) != image.get("sha256"):
            raise DatasetBuildError(
                f"Action sample image hash differs from its manifest: {sample_id}"
            )

    def _check_write_uniqueness(
        self,
        version: str,
        samples: Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any], str]],
    ) -> None:
        incoming_ids = {sample[0] for sample in samples}
        incoming_hashes = {sample[3] for sample in samples}
        incoming_sources = {
            sample[2]["source_sha256"]: sample[2]["split"] for sample in samples
        }
        for existing_version in self.list_versions():
            root = self._existing_version_root(existing_version)
            manifest = self._read_manifest(root / "manifest.json")
            for existing in manifest.get("samples", []):
                existing_id = existing.get("sample_id")
                metadata = existing.get("metadata", {})
                image_hash = existing.get("files", {}).get("image", {}).get("sha256")
                if existing_version != version and existing_id in incoming_ids:
                    raise FileExistsError(
                        f"Sample id already exists in {existing_version}: {existing_id}"
                    )
                if image_hash in incoming_hashes and (
                    existing_version != version or existing_id not in incoming_ids
                ):
                    raise DatasetBuildError(
                        "Duplicate sample file content already exists in another dataset version."
                    )
                source_sha = metadata.get("source_sha256")
                if (
                    source_sha in incoming_sources
                    and metadata.get("split") != incoming_sources[source_sha]
                ):
                    raise DatasetBuildError(
                        f"Source video {source_sha} occurs in multiple splits."
                    )

    @staticmethod
    def _input_sha256(value: bytes | str | Path) -> str:
        if isinstance(value, bytes):
            return hashlib.sha256(value).hexdigest()
        return _sha256_file(Path(value).expanduser())

    def _find_existing_sample(
        self,
        versions: list[str],
        sample_id: str,
        image_digest: str,
        metadata: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        for version in versions:
            version_root = self._existing_version_root(version)
            manifest = self._read_manifest(version_root / "manifest.json")
            for sample in manifest.get("samples", []):
                image_record = sample.get("files", {}).get("image", {})
                if sample.get("sample_id") == sample_id:
                    if (
                        image_record.get("sha256") == image_digest
                        and sample.get("metadata") == dict(metadata)
                    ):
                        return {
                            "task": self.task_name,
                            "version": version,
                            "sample_id": sample_id,
                            "sample_count": manifest.get("sample_count", 0),
                            "storage_size_bytes": manifest.get("storage_size_bytes", 0),
                            "warning": False,
                            "warning_message": None,
                            "training_ready": manifest.get("training_ready", False),
                            "already_present": True,
                        }
                    raise FileExistsError(
                        f"Sample identity already exists with different content: {sample_id}"
                    )
                if image_record.get("sha256") == image_digest:
                    raise DatasetBuildError(
                        "Identical image content already exists in another dataset version."
                    )
        return None

    @contextmanager
    def _task_rotation_lock(self):
        depth = getattr(self._lock_state, "task_depth", 0)
        if depth:
            self._lock_state.task_depth = depth + 1
            try:
                yield
            finally:
                self._lock_state.task_depth -= 1
            return
        self.task_root.mkdir(parents=True, exist_ok=True)
        if self.task_root.is_symlink():
            raise DatasetBuildError(
                f"Dataset task directory must not be a symbolic link: {self.task_root}"
            )
        lock_root = self.task_root / ".locks"
        lock_root.mkdir(parents=True, exist_ok=True)
        if lock_root.is_symlink():
            raise DatasetBuildError(
                f"Dataset lock directory must not be a symbolic link: {lock_root}"
            )
        lock_path = lock_root / "rotation.lock"
        if lock_path.is_symlink():
            raise DatasetBuildError(
                f"Dataset rotation lock must not be a symbolic link: {lock_path}"
            )
        with _cross_process_file_lock(lock_path):
            self._lock_state.task_depth = 1
            self._lock_state.task_locked = True
            try:
                if self.task_name == "action_group_classifier":
                    self._recover_action_rotation_locked()
                yield
            finally:
                self._lock_state.task_locked = False
                self._lock_state.task_depth = 0

    def add_sample(
        self,
        version: str,
        sample_id: str,
        files: Mapping[str, bytes | str | Path],
        metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        with self._task_rotation_lock():
            with self._version_lock(version):
                version_root = self._existing_version_root(version)
                self._ensure_version_writable(version_root, "sample insertion")
                return self._add_sample_unlocked(version, sample_id, files, metadata)

    def _add_sample_unlocked(
        self,
        version: str,
        sample_id: str,
        files: Mapping[str, bytes | str | Path],
        metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._assert_mutation_locks(version)
        version_root = self._existing_version_root(version)
        self._ensure_version_writable(version_root, "sample insertion")
        if not isinstance(sample_id, str) or not _SAMPLE_ID.fullmatch(sample_id):
            raise ValueError("Sample id must be a simple filename-safe identifier.")
        manifest_path = version_root / "manifest.json"
        manifest = self._read_manifest(manifest_path)
        if manifest.get("task") != self.task_name or manifest.get("version") != version:
            raise DatasetBuildError("Dataset manifest does not match its task/version directory.")
        if any(sample.get("sample_id") == sample_id for sample in manifest["samples"]):
            raise FileExistsError(f"Sample already exists in this dataset version: {sample_id}")
        if self.database is None:
            raise DatasetBuildError(
                "A database is required to verify source, Clip, and annotation references."
            )
        self._validate_metadata(metadata, files)
        if self.task_name == "action_group_classifier":
            raise DatasetBuildError(
                "Action samples must be committed as a complete three-crop publication group."
            )
        prepared = self._prepare_inputs(files)
        if len(manifest["samples"]) + 1 > self.quota.max_samples:
            raise DatasetQuotaExceeded(
                self.task_name,
                version,
                [f"maximum sample count {self.quota.max_samples}"],
                self._next_version_name(),
            )
        image_digest = self._input_sha256(files["image"])
        self._check_write_uniqueness(
            version, [(sample_id, files, metadata, image_digest)]
        )

        stage = create_temporary_directory("dataset-sample")
        committed_sample = version_root / "samples" / sample_id
        old_manifest = json.loads(json.dumps(manifest))
        original_bytes = manifest_path.read_bytes()
        committed = False
        try:
            staged_files: dict[str, dict[str, Any]] = {}
            for key, entry in prepared.items():
                filename = entry["filename"]
                staged_path = stage / filename
                _copy_input(files[key], staged_path)
                self._validate_file(key, staged_path, metadata)
                staged_files[key] = {
                    "path": filename,
                    "size_bytes": staged_path.stat().st_size,
                    "sha256": _sha256_file(staged_path),
                }
            sample = {
                "sample_id": sample_id,
                "files": staged_files,
                "metadata": dict(metadata),
            }
            (stage / "sample.json").write_text(
                json.dumps(sample, ensure_ascii=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            additional_size = self._staged_directory_size(stage)
            candidate = json.loads(json.dumps(manifest))
            candidate["samples"].append(sample)
            candidate["sample_count"] = len(candidate["samples"])
            candidate["validation_status"] = "valid"
            projected_size = self._projected_storage_size(
                version_root, candidate, additional_size
            )
            if projected_size > self.quota.max_storage_bytes:
                raise DatasetQuotaExceeded(
                    self.task_name,
                    version,
                    [f"maximum storage size {self.quota.max_storage_bytes} bytes"],
                    self._next_version_name(),
                )
            manifest_growth = (
                projected_size - self._tree_size(version_root) - additional_size
            )
            staged_transfer = (
                0
                if stage.stat().st_dev == self.dataset_root.stat().st_dev
                else additional_size
            )
            needed_free = staged_transfer + max(0, manifest_growth)
            if (
                shutil.disk_usage(self.dataset_root).free - needed_free
                < self.quota.minimum_free_bytes
            ):
                raise InsufficientDatasetSpace(
                    "Adding this sample would violate the minimum-free-space quota."
                )

            samples_root = committed_sample.parent
            samples_root.mkdir(parents=True, exist_ok=True)
            publish_temporary_directory(stage, committed_sample)
            committed = True
            candidate["storage_size_bytes"] = self._tree_size(version_root)
            validation = self._validate_manifest_data(version_root, candidate)
            candidate["training_ready"] = validation["training_ready"]
            if not validation["valid"]:
                raise DatasetBuildError(
                    "New sample failed dataset validation: "
                    + "; ".join(validation["errors"])
                )
            self._write_manifest(version_root, candidate)
            actual_size = self._tree_size(version_root)
            if (
                candidate["sample_count"] > self.quota.max_samples
                or actual_size > self.quota.max_storage_bytes
            ):
                raise DatasetQuotaExceeded(
                    self.task_name,
                    version,
                    ["quota changed while the sample was being committed"],
                    self._next_version_name(),
                )
            usage = actual_size / self.quota.max_storage_bytes
            sample_usage = candidate["sample_count"] / self.quota.max_samples
            warnings = []
            if usage >= self.quota.warning_threshold:
                warnings.append(f"storage quota is at {usage:.0%}")
            if sample_usage >= self.quota.warning_threshold:
                warnings.append(f"sample count is at {sample_usage:.0%} of its limit")
            warning = bool(warnings)
            return {
                "task": self.task_name,
                "version": version,
                "sample_id": sample_id,
                "sample_count": candidate["sample_count"],
                "storage_size_bytes": actual_size,
                "warning": warning,
                "warning_message": (
                    f"{self.task_name}/{version} warning: {'; '.join(warnings)}."
                    if warnings else None
                ),
                "training_ready": candidate["training_ready"],
            }
        except Exception:
            if committed and committed_sample.exists():
                shutil.rmtree(committed_sample)
            if stage.exists():
                from .runtime_paths import cleanup_temporary_directory

                cleanup_temporary_directory(stage)
            if manifest_path.read_bytes() != original_bytes:
                self._write_manifest(version_root, old_manifest)
            raise

    def recover_incomplete_samples(self, version: str) -> dict[str, Any]:
        with self._task_rotation_lock(), self._version_lock(version):
            version_root = self._existing_version_root(version)
            self._ensure_version_writable(version_root, "recovery")
            manifest = self._read_manifest(version_root / "manifest.json")
            known = {sample["sample_id"] for sample in manifest.get("samples", [])}
            sample_root = version_root / "samples"
            if sample_root.is_symlink():
                raise DatasetBuildError(
                    f"Dataset samples directory must not be a symbolic link: {sample_root}"
                )
            entries = list(sample_root.iterdir()) if sample_root.exists() else []
            unsafe = [path for path in entries if path.is_symlink()]
            if unsafe:
                return {
                    "recovered": [],
                    "errors": [f"Symbolic link in samples directory: {unsafe[0].name}"],
                }
            orphans = sorted(
                path for path in entries
                if path.is_dir() and path.name not in known
            )
            if not orphans:
                return {"recovered": [], "errors": []}
            recovered = []
            errors = []
            for path in orphans:
                try:
                    sample = json.loads((path / "sample.json").read_text(encoding="utf-8"))
                    if sample.get("sample_id") != path.name:
                        raise DatasetBuildError("Orphan sample sidecar id does not match its directory.")
                    self._validate_metadata(sample["metadata"], {})
                    for key, record in sample["files"].items():
                        file_path = path / record["path"]
                        if (
                            Path(record["path"]).name != record["path"]
                            or not file_path.is_file()
                            or file_path.is_symlink()
                            or file_path.stat().st_size != record["size_bytes"]
                            or _sha256_file(file_path) != record["sha256"]
                        ):
                            raise DatasetBuildError(f"Orphan {key} file is incomplete or changed.")
                        self._validate_file(key, file_path, sample["metadata"])
                    self._validate_manifest_references(sample["metadata"])
                    recovered.append(sample)
                except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
                    errors.append(f"{path.name}: {exc}")
            if errors:
                return {"recovered": [], "errors": errors}

            try:
                self._check_write_uniqueness(
                    version,
                    [
                        (
                            sample["sample_id"],
                            {},
                            sample["metadata"],
                            sample["files"]["image"]["sha256"],
                        )
                        for sample in recovered
                    ],
                )
            except (DatasetBuildError, FileExistsError) as exc:
                return {"recovered": [], "errors": [str(exc)]}

            group_members: dict[str, set[str]] = {}
            group_expectations: dict[str, set[str]] = {}
            group_samples: dict[str, list[dict[str, Any]]] = {}
            for sample in [*manifest.get("samples", []), *recovered]:
                metadata = sample.get("metadata", {})
                group_id = metadata.get("publication_group_id")
                if group_id is None:
                    continue
                expected_ids = metadata.get("publication_group_sample_ids")
                if (
                    not isinstance(group_id, str)
                    or not group_id
                    or not isinstance(expected_ids, list)
                    or len(expected_ids) < 3
                    or any(not isinstance(value, str) for value in expected_ids)
                    or len(set(expected_ids)) != len(expected_ids)
                ):
                    errors.append(
                        f"{sample.get('sample_id', '<unknown>')}: invalid publication group metadata."
                    )
                    continue
                expected = set(expected_ids)
                previous = group_expectations.setdefault(group_id, expected)
                if previous != expected:
                    errors.append(
                        f"{group_id}: inconsistent expected membership for publication group."
                    )
                group_members.setdefault(group_id, set()).add(sample["sample_id"])
                group_samples.setdefault(group_id, []).append(sample)
            for group_id, expected in group_expectations.items():
                members = group_samples.get(group_id, [])
                if group_members.get(group_id, set()) != expected:
                    errors.append(
                        f"{group_id}: incomplete Action publication group; "
                        "all expected crops must be present before recovery."
                    )
                    continue
                reference_metadata = members[0].get("metadata", {})
                if any(
                    sample.get("metadata", {}).get(field)
                    != reference_metadata.get(field)
                    for sample in members[1:]
                    for field in _ACTION_GROUP_SHARED_FIELDS
                ):
                    errors.append(
                        f"{group_id}: inconsistent Clip/annotation/evidence provenance."
                    )
                    continue
                frame_ids = reference_metadata.get("frame_annotation_ids")
                selected_frame_ids = {
                    sample.get("metadata", {}).get("frame_annotation_id")
                    for sample in members
                }
                if (
                    not isinstance(frame_ids, list)
                    or len(set(frame_ids)) != len(frame_ids)
                    or selected_frame_ids != set(frame_ids)
                    or len(selected_frame_ids) != len(members)
                ):
                    errors.append(
                        f"{group_id}: publication group does not contain one crop per evidence frame."
                    )
            if errors:
                return {"recovered": [], "errors": errors}

            candidate = json.loads(json.dumps(manifest))
            candidate["samples"].extend(recovered)
            candidate["sample_count"] = len(candidate["samples"])
            candidate["storage_size_bytes"] = self._tree_size(version_root)
            validation = self._validate_manifest_data(version_root, candidate)
            if not validation["valid"]:
                return {"recovered": [], "errors": validation["errors"]}
            if candidate["sample_count"] > self.quota.max_samples:
                return {
                    "recovered": [],
                    "errors": ["Recovering samples would exceed the sample-count quota."],
                }
            projected_size = self._projected_storage_size(version_root, candidate, 0)
            free_bytes = shutil.disk_usage(self.dataset_root).free
            if (
                projected_size > self.quota.max_storage_bytes
                or free_bytes - max(0, projected_size - self._tree_size(version_root))
                < self.quota.minimum_free_bytes
            ):
                return {
                    "recovered": [],
                    "errors": ["Recovering samples would exceed storage or free-space limits."],
                }
            candidate["validation_status"] = "valid"
            candidate["training_ready"] = validation["training_ready"]
            original = json.loads(json.dumps(manifest))
            try:
                self._write_manifest(version_root, candidate)
                final = self._validate_manifest_data(
                    version_root, self._read_manifest(version_root / "manifest.json")
                )
                if (
                    not final["valid"]
                    or self._tree_size(version_root) > self.quota.max_storage_bytes
                ):
                    raise DatasetBuildError(
                        "Recovered manifest failed validation or exceeded quota: "
                        + "; ".join(final["errors"])
                    )
            except Exception:
                self._write_manifest(version_root, original)
                raise
            return {
                "recovered": [sample["sample_id"] for sample in recovered],
                "errors": [],
            }

    def validate_version(self, version: str) -> dict[str, Any]:
        version_root = self._existing_version_root(version)
        manifest = self._read_manifest(version_root / "manifest.json")
        result = self._validate_manifest_data(version_root, manifest)
        try:
            result["state"] = self._read_version_state(version_root)
        except DatasetBuildError:
            result["state"] = manifest.get("state") or "invalid_state"
        return result

    @contextmanager
    def _version_lock(self, version: str):
        if not getattr(self._lock_state, "task_locked", False):
            raise DatasetBuildError(
                "Dataset version locks must be acquired after the task lock."
            )
        if not isinstance(version, str) or not re.fullmatch(r"v[1-9][0-9]*", version):
            raise ValueError("Dataset version must use a name such as 'v1' or 'v2'.")
        depths = getattr(self._lock_state, "version_depths", {})
        if depths.get(version, 0):
            depths[version] += 1
            try:
                yield
            finally:
                depths[version] -= 1
            return
        if self.task_root.is_symlink():
            raise DatasetBuildError(
                f"Dataset task directory must not be a symbolic link: {self.task_root}"
            )
        lock_root = self.task_root / ".locks"
        lock_root.mkdir(parents=True, exist_ok=True)
        if lock_root.is_symlink():
            raise DatasetBuildError(
                f"Dataset lock directory must not be a symbolic link: {lock_root}"
            )
        lock_path = lock_root / f"{version}.lock"
        if lock_path.is_symlink():
            raise DatasetBuildError(
                f"Dataset version lock must not be a symbolic link: {lock_path}"
            )
        with _cross_process_file_lock(lock_path):
            depths[version] = 1
            self._lock_state.version_depths = depths
            self._lock_state.versions_locked = set(depths)
            try:
                yield
            finally:
                depths.pop(version, None)
                self._lock_state.versions_locked = set(depths)

    def _validate_manifest_data(
        self, version_root: Path, manifest: dict[str, Any]
    ) -> dict[str, Any]:
        errors: list[str] = []
        if version_root.is_symlink() or not version_root.is_dir():
            return {
                "valid": False,
                "training_ready": False,
                "validation_status": "invalid",
                "errors": ["Dataset version directory is missing or unsafe."],
                "sample_count": 0,
                "storage_size_bytes": 0,
                "target_limitation": self.target.limitation,
                "training_readiness_reasons": [
                    "Dataset version directory is missing or unsafe."
                ],
            }
        seen_hashes: set[str] = set()
        source_splits: dict[str, str] = {}
        samples = manifest.get("samples")
        if not isinstance(samples, list):
            errors.append("Manifest samples must be a list.")
            samples = []
        for sample in samples:
            try:
                self._validate_metadata(sample["metadata"], {})
                if (
                    not isinstance(sample["sample_id"], str)
                    or not _SAMPLE_ID.fullmatch(sample["sample_id"])
                ):
                    raise DatasetBuildError("Manifest contains an unsafe sample id.")
                sample_root = version_root / "samples" / sample["sample_id"]
                if not sample_root.is_dir() or sample_root.is_symlink():
                    raise DatasetBuildError("Sample directory is missing.")
                sample_sidecar = sample_root / "sample.json"
                if sample_sidecar.is_symlink():
                    raise DatasetBuildError("Sample sidecar must not be a symbolic link.")
                sample_meta = json.loads(
                    sample_sidecar.read_text(encoding="utf-8")
                )
                if sample_meta != sample:
                    raise DatasetBuildError("Sample sidecar does not match the manifest.")
                for key, record in sample["files"].items():
                    if (
                        not isinstance(record.get("path"), str)
                        or Path(record["path"]).name != record["path"]
                    ):
                        raise DatasetBuildError("Manifest contains an unsafe sample file path.")
                    path = sample_root / record["path"]
                    if not path.is_file() or path.is_symlink():
                        raise DatasetBuildError(f"Required {key} file is missing.")
                    if path.stat().st_size != record["size_bytes"]:
                        raise DatasetBuildError(f"{key} file size differs from manifest.")
                    digest = _sha256_file(path)
                    if digest != record["sha256"]:
                        raise DatasetBuildError(f"{key} hash differs from manifest.")
                    if key == "image" and digest in seen_hashes:
                        raise DatasetBuildError("Duplicate sample file content detected.")
                    if key == "image":
                        seen_hashes.add(digest)
                    self._validate_file(key, path, sample["metadata"])
                source_id = sample["metadata"]["source_sha256"]
                split = sample["metadata"]["split"]
                previous_split = source_splits.setdefault(source_id, split)
                if previous_split != split:
                    raise DatasetBuildError(
                        f"Source video {source_id} occurs in multiple splits."
                    )
                self._validate_manifest_references(sample["metadata"])
            except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
                errors.append(f"{sample.get('sample_id', '<unknown>')}: {exc}")

        expected_count = len(samples)
        if manifest.get("sample_count") != expected_count:
            errors.append("Manifest sample_count does not match its entries.")
        if manifest.get("task") != self.task_name:
            errors.append("Manifest task does not match its builder.")
        if manifest.get("target_contract") != self.target.contract():
            errors.append("Manifest target contract differs from the shipped model target.")
        if manifest.get("class_map") != {
            str(index): label for index, label in enumerate(self.target.labels)
        }:
            errors.append("Manifest class map differs from the shipped model target.")
        try:
            expected_size = self._tree_size(version_root)
        except (DatasetBuildError, OSError) as exc:
            errors.append(str(exc))
            expected_size = -1
        if manifest.get("storage_size_bytes") != expected_size:
            errors.append("Manifest storage size differs from actual files.")
        if expected_size > self.quota.max_storage_bytes:
            errors.append("Dataset version exceeds its configured storage quota.")
        if expected_count > self.quota.max_samples:
            errors.append("Dataset version exceeds its configured sample-count quota.")
        known_samples = {sample.get("sample_id") for sample in samples}
        sample_root = version_root / "samples"
        if sample_root.is_symlink():
            errors.append("Dataset samples directory must not be a symbolic link.")
        if sample_root.exists() and not sample_root.is_symlink():
            for path in sample_root.iterdir():
                if path.is_symlink():
                    errors.append(f"Symbolic link in samples directory: {path.name}")
                elif path.is_dir() and path.name not in known_samples:
                    errors.append(f"Unmanifested sample directory exists: {path.name}")
        target_ready = bool(self.target.ready_for_export)
        assigned_splits = {sample.get("metadata", {}).get("split") for sample in samples}
        split_ready = (
            {"train", "validation"}.issubset(assigned_splits)
            and len(source_splits) >= 2
        )
        ready = (
            not errors
            and bool(samples)
            and split_ready
            and target_ready
            and self.database is not None
            and bool(manifest.get("training_contract_exported"))
        )
        readiness_reasons = []
        if not split_ready:
            readiness_reasons.append(
                "At least two source videos must populate train and validation splits."
            )
        if not target_ready:
            readiness_reasons.append(self.target.limitation)
        if self.database is None:
            readiness_reasons.append("Application-database source references are unverified.")
        if not manifest.get("training_contract_exported"):
            readiness_reasons.append(
                "The per-sample provenance store is not a model-compatible training export."
            )
        return {
            "valid": not errors,
            "training_ready": ready,
            "validation_status": "valid" if not errors else "invalid",
            "errors": errors,
            "sample_count": expected_count,
            "storage_size_bytes": expected_size,
            "target_limitation": self.target.limitation,
            "training_readiness_reasons": readiness_reasons,
        }

    def _validate_metadata(
        self, metadata: Mapping[str, Any], files: Mapping[str, Any]
    ) -> None:
        if not isinstance(metadata, Mapping):
            raise DatasetBuildError("Sample metadata must be an object.")
        for name in ("source_video_id", "clip_id"):
            if not isinstance(metadata.get(name), str) or not metadata[name].strip():
                raise DatasetBuildError(f"Sample requires a valid {name}.")
        source_sha = metadata.get("source_sha256")
        if not isinstance(source_sha, str) or not _SHA256.fullmatch(source_sha):
            raise DatasetBuildError("Sample requires a lowercase source SHA-256.")
        if metadata.get("split") not in _SPLITS:
            raise DatasetBuildError("Sample split must be train, validation, or test.")
        if metadata.get("review_status") != "verified":
            raise DatasetBuildError("Only human-verified samples are eligible.")
        self._validate_task_metadata(metadata, files)

    def _validate_task_metadata(
        self, metadata: Mapping[str, Any], files: Mapping[str, Any]
    ) -> None:
        raise NotImplementedError

    def _prepare_inputs(
        self, files: Mapping[str, bytes | str | Path]
    ) -> dict[str, dict[str, Any]]:
        raise NotImplementedError

    def _validate_file(self, key: str, path: Path, metadata: Mapping[str, Any]) -> None:
        raise NotImplementedError

    def _validate_database_references(self, metadata: Mapping[str, Any]) -> None:
        if self.database is None:
            raise DatasetBuildError(
                "Source and Clip references were not verified against the application database."
            )
        source = self.database.get_source_video(metadata["source_video_id"])
        clip = self.database.get_clip(metadata["clip_id"])
        if source is None or clip is None:
            raise DatasetBuildError("Source video or Clip reference does not exist.")
        if (
            clip.get("annotation_dataset_id") is not None
            and clip["annotation_dataset_id"] != metadata.get("annotation_dataset_id")
        ):
            raise DatasetBuildError(
                "Sample annotation dataset differs from its referenced Clip."
            )
        if source.get("metadata_json"):
            source_metadata = json.loads(source["metadata_json"])
            stored_hash = source_metadata.get("sha256")
            if stored_hash and stored_hash != metadata["source_sha256"]:
                raise DatasetBuildError(
                    "Sample source SHA-256 differs from the imported source-video record."
                )
        if clip["source_video_id"] != metadata["source_video_id"]:
            raise DatasetBuildError("Clip and source video references do not match.")
        start_ms, end_ms = clip["start_ms"], clip["end_ms"]
        clip_revision = metadata.get("clip_revision")
        if clip_revision is not None:
            if (
                isinstance(clip_revision, bool)
                or not isinstance(clip_revision, int)
                or clip_revision < 1
            ):
                raise DatasetBuildError("Sample Clip revision must be a positive integer.")
            version = self.database.connection.execute(
                """
                SELECT source_video_id, annotation_dataset_id, start_ms, end_ms
                FROM clip_versions WHERE clip_id = ? AND revision = ?
                """,
                (metadata["clip_id"], clip_revision),
            ).fetchone()
            if (
                version is None
                or version["source_video_id"] != metadata["source_video_id"]
                or version["annotation_dataset_id"]
                != clip["annotation_dataset_id"]
            ):
                raise DatasetBuildError("Sample Clip revision reference is missing or mismatched.")
            start_ms, end_ms = version["start_ms"], version["end_ms"]
            if (
                metadata.get("clip_start_ms") != start_ms
                or metadata.get("clip_end_ms") != end_ms
            ):
                raise DatasetBuildError(
                    "Sample Clip boundaries differ from the referenced immutable revision."
                )
        if "timestamp_ms" in metadata and not (
            start_ms <= metadata["timestamp_ms"] < end_ms
        ):
            raise DatasetBuildError("Sample timestamp falls outside its Clip revision.")
        if "frame_annotation_ids" in metadata:
            for annotation_id in metadata["frame_annotation_ids"]:
                annotation = self.database.connection.execute(
                    "SELECT * FROM frame_annotations WHERE id = ?", (annotation_id,)
                ).fetchone()
                if (
                    annotation is None
                    or annotation["source_video_id"] != metadata["source_video_id"]
                    or annotation["clip_id"] != metadata["clip_id"]
                    or annotation["review_status"] != "verified"
                ):
                    raise DatasetBuildError(
                        f"Frame annotation reference is missing, unverified, or mismatched: "
                        f"{annotation_id}"
                    )

    def _validate_manifest_references(
        self, metadata: Mapping[str, Any]
    ) -> None:
        self._validate_database_references(metadata)

    @staticmethod
    def _read_manifest(path: Path) -> dict[str, Any]:
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"Dataset manifest does not exist: {path}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise DatasetBuildError("Dataset manifest must be a JSON object.")
        return manifest

    @staticmethod
    def _tree_size(root: Path) -> int:
        paths = list(root.rglob("*"))
        symlinks = [path for path in paths if path.is_symlink()]
        if symlinks:
            raise DatasetBuildError(
                f"Dataset files must not be symbolic links: {symlinks[0]}"
            )
        return sum(path.stat().st_size for path in paths if path.is_file())

    @staticmethod
    def _staged_directory_size(root: Path) -> int:
        owner_marker = ".clip-labeler-temp-owner.json"
        return sum(
            path.stat().st_size
            for path in root.rglob("*")
            if path.is_file() and path.name != owner_marker
        )

    def _projected_storage_size(
        self,
        root: Path,
        manifest: Mapping[str, Any],
        additional_bytes: int,
    ) -> int:
        manifest_path = root / "manifest.json"
        current_size = self._tree_size(root)
        old_manifest_size = (
            manifest_path.stat().st_size if manifest_path.is_file() else 0
        )
        base_size = current_size - old_manifest_size + additional_bytes
        candidate = json.loads(json.dumps(manifest))
        candidate["storage_size_bytes"] = 0
        for _ in range(10):
            payload = json.dumps(
                candidate, ensure_ascii=False, indent=2, sort_keys=True
            ).encode("utf-8")
            projected_size = base_size + len(payload)
            if candidate["storage_size_bytes"] == projected_size:
                return projected_size
            candidate["storage_size_bytes"] = projected_size
        raise DatasetBuildError("Could not calculate a stable projected manifest size.")

    def _write_initial_manifest_locked(
        self, root: Path, manifest: dict[str, Any], version: str
    ) -> None:
        self._assert_mutation_locks(version)
        if (root / "manifest.json").exists():
            raise DatasetBuildError("Refusing to overwrite an existing dataset manifest.")
        if manifest.get("task") != self.task_name or manifest.get("version") != version:
            raise DatasetBuildError("Initial dataset manifest does not match its version.")
        if (
            self.task_name == "action_group_classifier"
            and manifest.get("state") != "collecting"
        ) or (
            self.task_name != "action_group_classifier"
            and manifest.get("state") is not None
        ):
            raise DatasetBuildError(
                "Initial manifest does not match the dataset task's lifecycle contract."
            )
        self._write_manifest_file(root, manifest, allow_initial=True)

    def _write_manifest(self, root: Path, manifest: dict[str, Any]) -> None:
        version = root.name
        self._assert_mutation_locks(version)
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise DatasetBuildError(
                f"Refusing to seed or replace a missing dataset manifest: {manifest_path}"
            )
        current = self._read_manifest(manifest_path)
        self._ensure_version_writable(root, "manifest update")
        if manifest.get("state") != current.get("state"):
            raise DatasetBuildError(
                "Ordinary manifest updates cannot change dataset lifecycle state."
            )
        if manifest.get("task") != self.task_name or manifest.get("version") != version:
            raise DatasetBuildError("Dataset manifest does not match its task/version directory.")
        self._write_manifest_file(root, manifest)

    def _write_manifest_file(
        self,
        root: Path,
        manifest: dict[str, Any],
        *,
        allow_initial: bool = False,
        rotation_transaction_id: str | None = None,
    ) -> None:
        manifest_path = root / "manifest.json"
        version = manifest.get("version")
        self._assert_mutation_locks(version)
        transaction_id = manifest.get("rotation_transaction_id")
        is_rotation_stage = (
            self.task_name == "action_group_classifier"
            and isinstance(transaction_id, str)
            and re.fullmatch(r"[0-9a-f]{32}", transaction_id) is not None
            and root.name == self._rotation_stage_path(transaction_id).name
        )
        if (
            manifest.get("task") != self.task_name
            or (root.name != version and not is_rotation_stage)
        ):
            raise DatasetBuildError("Dataset manifest does not match its task/version directory.")
        if manifest_path.exists():
            if allow_initial or manifest_path.is_symlink() or not manifest_path.is_file():
                raise DatasetBuildError("Refusing to overwrite an unsafe dataset manifest.")
            current = self._read_manifest(manifest_path)
            current_state = current.get("state")
            if current_state in {"finalized", "validated"}:
                raise DatasetBuildError(
                    f"Dataset version {version} is immutable and its manifest cannot be updated."
                )
            if self.task_name == "action_group_classifier" and current_state != "collecting":
                raise DatasetBuildError(
                    f"Dataset version {version} has no explicit lifecycle state and is read-only."
                )
            if current.get("state") != manifest.get("state"):
                journal = self._read_rotation_journal()
                if (
                    rotation_transaction_id is None
                    or self.task_name != "action_group_classifier"
                    or journal is None
                    or journal.get("transaction_id") != rotation_transaction_id
                    or journal.get("old_version") != version
                    or journal.get("phase") not in {
                        "committing", "old_finalized", "published"
                    }
                    or manifest.get("rotation_transaction_id")
                    != rotation_transaction_id
                    or current.get("state") != "collecting"
                    or manifest.get("state") != "finalized"
                ):
                    raise DatasetBuildError(
                        "Dataset lifecycle state may change only through an authorized Action rotation."
                    )
        elif not allow_initial:
            raise DatasetBuildError("Refusing to seed a missing dataset manifest.")
        elif not root.is_dir() or root.is_symlink() or any(root.iterdir()):
            raise DatasetBuildError(
                "Initial manifest creation requires a new, empty, safe version directory."
            )
        manifest["storage_size_bytes"] = TaskDatasetBuilder._tree_size(root)
        # Account for the updated manifest itself until its serialized size stabilizes.
        for _ in range(3):
            payload = json.dumps(
                manifest, ensure_ascii=False, indent=2, sort_keys=True
            ).encode("utf-8")
            estimated = (
                TaskDatasetBuilder._tree_size(root)
                - (manifest_path.stat().st_size if manifest_path.exists() else 0)
                + len(payload)
            )
            if manifest["storage_size_bytes"] == estimated:
                break
            manifest["storage_size_bytes"] = estimated
        payload = json.dumps(
            manifest, ensure_ascii=False, indent=2, sort_keys=True
        ).encode("utf-8")
        temporary = create_temporary_directory("dataset-manifest")
        try:
            staged = temporary / "manifest.json"
            staged.write_bytes(payload)
            sibling_stage = manifest_path.with_name(
                f".{manifest_path.name}.{uuid.uuid4().hex}.pending"
            )
            try:
                shutil.copy2(staged, sibling_stage)
                if _sha256_file(staged) != _sha256_file(sibling_stage):
                    raise IOError("Staged dataset manifest failed its copy verification.")
                sibling_stage.replace(manifest_path)
            finally:
                sibling_stage.unlink(missing_ok=True)
        finally:
            if temporary.exists():
                from .runtime_paths import cleanup_temporary_directory

                cleanup_temporary_directory(temporary)

    def _next_version_name(self) -> str:
        versions = self.list_versions()
        return f"v{max((int(value[1:]) for value in versions), default=0) + 1}"


class YoloActionEventDatasetBuilder(TaskDatasetBuilder):
    task_name = "yolo_action_event"
    target = YOLO_TARGET

    def _validate_task_metadata(
        self, metadata: Mapping[str, Any], files: Mapping[str, Any]
    ) -> None:
        annotation_ids = metadata.get("frame_annotation_ids")
        if not isinstance(annotation_ids, list) or not annotation_ids or not all(
            isinstance(value, str) and value for value in annotation_ids
        ):
            raise DatasetBuildError("YOLO sample requires frame annotation provenance.")
        if metadata.get("origin") not in {
            "user_created", "user_corrected", "ai_accepted_by_user"
        }:
            raise DatasetBuildError("YOLO sample requires an attributable annotation origin.")
        if not isinstance(metadata.get("timestamp_ms"), int) or metadata["timestamp_ms"] < 0:
            raise DatasetBuildError("YOLO sample requires a non-negative frame timestamp.")
        if (
            not isinstance(metadata.get("frame_width"), int)
            or not isinstance(metadata.get("frame_height"), int)
            or metadata["frame_width"] <= 0
            or metadata["frame_height"] <= 0
        ):
            raise DatasetBuildError("YOLO sample requires decoded frame dimensions.")
        labels = metadata.get("labels")
        if not isinstance(labels, list) or not labels or not all(
            isinstance(label, Mapping) for label in labels
        ):
            raise DatasetBuildError("YOLO sample requires explicit box-to-annotation labels.")
        if {label.get("frame_annotation_id") for label in labels} != set(annotation_ids):
            raise DatasetBuildError(
                "YOLO box labels must correspond one-to-one with frame annotation references."
            )
        if files and set(files) != {"image", "labels"}:
            raise DatasetBuildError("YOLO samples require exactly an image and label file.")

    def _prepare_inputs(
        self, files: Mapping[str, bytes | str | Path]
    ) -> dict[str, dict[str, Any]]:
        if set(files) != {"image", "labels"}:
            raise DatasetBuildError("YOLO samples require exactly an image and label file.")
        return {
            "image": {"filename": f"image{self._extension(files['image'], '.jpg')}"},
            "labels": {"filename": "labels.txt"},
        }

    def _validate_file(self, key: str, path: Path, metadata: Mapping[str, Any]) -> None:
        if key == "image":
            with Image.open(path) as image:
                image.verify()
            return
        if key != "labels":
            raise DatasetBuildError(f"Unexpected YOLO sample file: {key}")
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines:
            raise DatasetBuildError("YOLO label file must contain at least one box.")
        expected_ids = {index: label for index, label in enumerate(YOLO_CLASSES.values())}
        for line_number, line in enumerate(lines, 1):
            fields = line.split()
            if len(fields) != 5:
                raise DatasetBuildError(f"Malformed YOLO label row {line_number}.")
            try:
                class_id = int(fields[0])
                coordinates = [float(value) for value in fields[1:]]
            except ValueError as exc:
                raise DatasetBuildError(f"Non-numeric YOLO label row {line_number}.") from exc
            if class_id not in expected_ids or not all(
                math.isfinite(value) and 0 < value <= 1 for value in coordinates
            ):
                raise DatasetBuildError(
                    f"YOLO class id/box is outside the shipped class map at row {line_number}."
                )
            if line_number > len(metadata["labels"]):
                raise DatasetBuildError("YOLO label file has extra boxes.")
            label = metadata["labels"][line_number - 1]
            x1, y1, x2, y2 = label["bbox_xyxy"]
            frame_width = metadata["frame_width"]
            frame_height = metadata["frame_height"]
            if not (0 <= x1 < x2 <= frame_width and 0 <= y1 < y2 <= frame_height):
                raise DatasetBuildError("YOLO manifest box is outside frame bounds.")
            expected = (
                label["class_id"],
                (x1 + x2) / (2 * frame_width),
                (y1 + y2) / (2 * frame_height),
                (x2 - x1) / frame_width,
                (y2 - y1) / frame_height,
            )
            actual = (class_id, *coordinates)
            if actual[0] != expected[0] or any(
                abs(actual[index] - expected[index]) > 1e-5 for index in range(1, 5)
            ):
                raise DatasetBuildError(
                    "YOLO label file does not match the manifest box and class."
                )
        if len(lines) != len(metadata["labels"]):
            raise DatasetBuildError("YOLO label file is missing manifest boxes.")

    def _validate_manifest_references(
        self, metadata: Mapping[str, Any]
    ) -> None:
        super()._validate_database_references(metadata)
        if len(set(metadata["frame_annotation_ids"])) != len(
            metadata["frame_annotation_ids"]
        ):
            raise DatasetBuildError("Duplicate frame annotation references are not allowed.")
        for annotation_id in metadata["frame_annotation_ids"]:
            row = self.database.connection.execute(
                """
                SELECT class_id, class_code, origin, timestamp_ms, bbox_json,
                       frame_width, frame_height
                FROM frame_annotations WHERE id = ?
                """,
                (annotation_id,),
            ).fetchone()
            label = next(
                item for item in metadata["labels"]
                if item["frame_annotation_id"] == annotation_id
            )
            if (
                row is None
                or not 0 <= row["class_id"] < len(YOLO_CLASSES)
                or YOLO_CLASSES.get(row["class_id"]) != row["class_code"]
                or row["origin"] != metadata["origin"]
                or row["timestamp_ms"] != metadata["timestamp_ms"]
                or row["class_id"] != label["class_id"]
                or row["class_code"] != label["class_code"]
                or json.loads(row["bbox_json"]) != label["bbox_xyxy"]
                or row["frame_width"] != metadata["frame_width"]
                or row["frame_height"] != metadata["frame_height"]
            ):
                raise DatasetBuildError(
                    f"Frame annotation differs from the YOLO class/provenance record: "
                    f"{annotation_id}"
                )

    @staticmethod
    def _extension(value: bytes | str | Path, default: str) -> str:
        if isinstance(value, bytes):
            return default
        extension = Path(value).suffix.lower()
        if extension not in {".jpg", ".jpeg", ".png", ".webp"}:
            raise DatasetBuildError(f"Unsupported image extension: {extension}")
        return extension


class ActionGroupClassifierDatasetBuilder(TaskDatasetBuilder):
    task_name = "action_group_classifier"
    target = ACTION_TARGET
    manifest_native_training = True

    def __init__(
        self,
        dataset_root: str | Path,
        quota: DatasetQuota,
        *,
        database: Any | None = None,
    ):
        super().__init__(dataset_root, quota, database=database)
        from .action_candidates import load_action_group_main_tag_candidates
        from .taxonomy import TaxonomyEngine

        candidates = load_action_group_main_tag_candidates(TaxonomyEngine())
        self._groups_by_tag = {
            tag: group
            for group, tags in candidates.items()
            for tag in tags
        }

    @staticmethod
    def class_map() -> dict[str, str]:
        return {
            str(index): label
            for label, index in ACTION_CLASSES.items()
        }

    @classmethod
    def class_map_sha256(cls) -> str:
        payload = json.dumps(cls.class_map(), separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _validate_manifest_data(
        self, version_root: Path, manifest: dict[str, Any]
    ) -> dict[str, Any]:
        report = super()._validate_manifest_data(version_root, manifest)
        class_counts = {label: 0 for label in self.target.labels}
        split_counts = {
            split: {label: 0 for label in self.target.labels}
            for split in ("train", "validation", "test")
        }
        for sample in manifest.get("samples", []):
            metadata = sample.get("metadata", {})
            action_class = metadata.get("action_class")
            split = metadata.get("split")
            if action_class in class_counts:
                class_counts[action_class] += 1
                if split in split_counts:
                    split_counts[split][action_class] += 1
        report["class_counts"] = class_counts
        report["split_class_counts"] = split_counts
        report["missing_classes"] = [
            label for label, count in class_counts.items() if not count
        ]
        if report["missing_classes"]:
            report["training_readiness_reasons"].append(
                "Missing Action classes: " + ", ".join(report["missing_classes"])
            )
            report["training_ready"] = False
        return report

    def validate_all_versions(self) -> dict[str, Any]:
        versions = self.list_versions()
        reports = {
            version: self.validate_version(version)
            for version in versions
        }
        errors: list[str] = [
            f"{version}: {error}"
            for version, report in reports.items()
            for error in report.get("errors", [])
        ]
        source_splits: dict[str, str] = {}
        image_owners: dict[str, tuple[str, str]] = {}
        sample_ids: dict[str, str] = {}
        class_counts = {label: 0 for label in self.target.labels}
        split_class_counts = {
            split: {label: 0 for label in self.target.labels}
            for split in ("train", "validation", "test")
        }
        for version in versions:
            root = self._existing_version_root(version)
            manifest = self._read_manifest(root / "manifest.json")
            for sample in manifest.get("samples", []):
                sample_id = sample.get("sample_id")
                previous_version = sample_ids.setdefault(sample_id, version)
                if previous_version != version:
                    errors.append(
                        f"Sample id {sample_id} occurs in both {previous_version} and {version}."
                    )
                metadata = sample.get("metadata", {})
                source_sha = metadata.get("source_sha256")
                split = metadata.get("split")
                if isinstance(source_sha, str) and split in _SPLITS:
                    previous_split = source_splits.setdefault(source_sha, split)
                    if previous_split != split:
                        errors.append(
                            f"Source video {source_sha} occurs in multiple dataset splits."
                        )
                image_sha = sample.get("files", {}).get("image", {}).get("sha256")
                if isinstance(image_sha, str):
                    previous_owner = image_owners.setdefault(image_sha, (version, sample_id))
                    if previous_owner != (version, sample_id):
                        errors.append(
                            "Duplicate image content occurs across dataset versions: "
                            f"{previous_owner[0]}/{previous_owner[1]} and {version}/{sample_id}."
                        )
                action_class = metadata.get("action_class")
                if action_class in class_counts:
                    class_counts[action_class] += 1
                    if split in split_class_counts:
                        split_class_counts[split][action_class] += 1

        missing_classes = [
            label for label, count in class_counts.items() if not count
        ]
        missing_train_classes = [
            label for label, count in split_class_counts["train"].items() if not count
        ]
        missing_validation_classes = [
            label for label, count in split_class_counts["validation"].items() if not count
        ]
        assigned_splits = set(source_splits.values())
        readiness_reasons = []
        if len(assigned_splits) < 2:
            readiness_reasons.append(
                "At least two source-video groups must populate separate train and validation splits."
            )
        if missing_classes:
            readiness_reasons.append("Missing Action classes: " + ", ".join(missing_classes))
        if missing_train_classes:
            readiness_reasons.append(
                "Classes missing from training: " + ", ".join(missing_train_classes)
            )
        if missing_validation_classes:
            readiness_reasons.append(
                "Classes missing from validation: " + ", ".join(missing_validation_classes)
            )
        valid = not errors and all(report.get("valid", False) for report in reports.values())
        training_ready = (
            valid
            and bool(reports)
            and {"train", "validation"}.issubset(assigned_splits)
            and not missing_classes
            and not missing_train_classes
            and not missing_validation_classes
        )
        return {
            "valid": valid,
            "training_ready": training_ready,
            "validation_status": "valid" if valid else "invalid",
            "versions": reports,
            "errors": errors,
            "sample_count": sum(report.get("sample_count", 0) for report in reports.values()),
            "storage_size_bytes": sum(
                report.get("storage_size_bytes", 0) for report in reports.values()
            ),
            "source_split_count": len(source_splits),
            "source_splits": source_splits,
            "class_counts": class_counts,
            "split_class_counts": split_class_counts,
            "missing_classes": missing_classes,
            "missing_train_classes": missing_train_classes,
            "missing_validation_classes": missing_validation_classes,
            "training_readiness_reasons": readiness_reasons,
        }

    def _validate_task_metadata(
        self, metadata: Mapping[str, Any], files: Mapping[str, Any]
    ) -> None:
        if metadata.get("sample_contract") != "reviewed_action_frame_v1":
            raise DatasetBuildError("Action sample does not use the reviewed-frame contract.")
        if metadata.get("class_map") != self.class_map():
            raise DatasetBuildError("Action sample class map differs from the shipped 9-class map.")
        if (
            metadata.get("class_map_version") is not None
            and metadata["class_map_version"] != ACTION_CLASS_MAP_VERSION
        ):
            raise DatasetBuildError("Action sample class-map version is unsupported.")
        if metadata.get("class_map_sha256") != self.class_map_sha256():
            raise DatasetBuildError("Action sample class-map hash differs from the shipped map.")
        action_class = metadata.get("action_class")
        if action_class not in ACTION_CLASSES:
            raise DatasetBuildError("Action sample label is not in the shipped class map.")
        annotation_id = metadata.get("annotation_id")
        annotation_revision = metadata.get("annotation_revision")
        if not isinstance(annotation_id, str) or not annotation_id:
            raise DatasetBuildError("Action sample requires its reviewed annotation revision.")
        if (
            isinstance(annotation_revision, bool)
            or not isinstance(annotation_revision, int)
            or annotation_revision < 1
        ):
            raise DatasetBuildError("Action sample requires a positive annotation revision.")
        main_tags = metadata.get("main_tags")
        if not isinstance(main_tags, list) or not main_tags:
            raise DatasetBuildError("Action sample requires the reviewed Main Tag values.")
        mapped_groups = {
            self._groups_by_tag[tag.get("code")]
            for tag in main_tags
            if isinstance(tag, Mapping) and tag.get("code") in self._groups_by_tag
        }
        if mapped_groups != {action_class}:
            raise DatasetBuildError(
                "Reviewed Main Tags must resolve to exactly the stored Action class."
            )
        if metadata.get("annotation_review_status") != "verified":
            raise DatasetBuildError("Action samples require a verified Main Tag annotation.")
        if metadata.get("review_status") != "verified":
            raise DatasetBuildError("Action samples require a verified frame detection.")
        frame_ids = metadata.get("frame_annotation_ids")
        if not isinstance(frame_ids, list) or len(frame_ids) < 3 or len(set(frame_ids)) != len(frame_ids):
            raise DatasetBuildError(
                "Action samples require at least three distinct verified frame annotations."
            )
        evidence = metadata.get("frame_evidence")
        if not isinstance(evidence, list) or len(evidence) != len(frame_ids):
            raise DatasetBuildError("Action sample frame evidence does not match its annotations.")
        evidence_by_id = {
            item.get("frame_annotation_id"): item
            for item in evidence
            if isinstance(item, Mapping)
        }
        if set(evidence_by_id) != set(frame_ids):
            raise DatasetBuildError("Action sample frame evidence contains mismatched ids.")
        try:
            evidence_times = [item["timestamp_ms"] for item in evidence]
            evidence_indexes = [item["frame_index"] for item in evidence]
        except KeyError as exc:
            raise DatasetBuildError("Action frame evidence is missing timestamp or frame index.") from exc
        if (
            any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in evidence_times + evidence_indexes)
            or len(set(evidence_times)) != len(evidence_times)
            or len(set(evidence_indexes)) != len(evidence_indexes)
            or max(evidence_times) - min(evidence_times) < 1000
        ):
            raise DatasetBuildError(
                "Action evidence must use distinct frames spanning at least 1000 milliseconds."
            )
        selected_frame_id = metadata.get("frame_annotation_id")
        if selected_frame_id not in evidence_by_id:
            raise DatasetBuildError("Selected Action frame is absent from its evidence group.")
        selected_evidence = evidence_by_id[selected_frame_id]
        if (
            metadata.get("timestamp_ms") != selected_evidence.get("timestamp_ms")
            or metadata.get("frame_index") != selected_evidence.get("frame_index")
        ):
            raise DatasetBuildError("Action sample frame identity differs from its evidence group.")
        crop = metadata.get("crop_provenance")
        if (
            not isinstance(crop, Mapping)
            or crop.get("input_contract") != "verified_action_event_bbox_v1"
            or not isinstance(crop.get("source_frame_sha256"), str)
            or not _SHA256.fullmatch(crop["source_frame_sha256"])
            or not isinstance(crop.get("bbox_xyxy"), list)
            or len(crop["bbox_xyxy"]) != 4
            or not isinstance(crop.get("frame_width"), int)
            or not isinstance(crop.get("frame_height"), int)
            or crop["frame_width"] <= 0
            or crop["frame_height"] <= 0
            or not isinstance(crop.get("crop_sha256"), str)
            or not _SHA256.fullmatch(crop["crop_sha256"])
            or crop.get("frame_index") != metadata.get("frame_index")
            or crop.get("timestamp_method") != metadata.get("timestamp_method")
        ):
            raise DatasetBuildError(
                "Action crop provenance must verify the source frame, input contract, and detection box."
            )
        try:
            x1, y1, x2, y2 = crop["bbox_xyxy"]
        except (TypeError, ValueError) as exc:
            raise DatasetBuildError("Action detection box must contain four coordinates.") from exc
        if (
            not all(isinstance(value, (int, float)) and math.isfinite(value)
                    for value in (x1, y1, x2, y2))
            or not (0 <= x1 < x2 <= crop["frame_width"])
            or not (0 <= y1 < y2 <= crop["frame_height"])
        ):
            raise DatasetBuildError("Action detection box is invalid or outside the source frame.")
        if files and set(files) != {"image"}:
            raise DatasetBuildError("Action Group samples require exactly one image crop.")

    def _prepare_inputs(
        self, files: Mapping[str, bytes | str | Path]
    ) -> dict[str, dict[str, Any]]:
        if set(files) != {"image"}:
            raise DatasetBuildError("Action Group samples require exactly one image crop.")
        extension = YoloActionEventDatasetBuilder._extension(files["image"], ".jpg")
        return {"image": {"filename": f"crop{extension}"}}

    def _validate_file(self, key: str, path: Path, metadata: Mapping[str, Any]) -> None:
        if key != "image":
            raise DatasetBuildError(f"Unexpected Action Group sample file: {key}")
        with Image.open(path) as image:
            image.verify()
        crop = metadata["crop_provenance"]
        if crop["crop_sha256"] != _sha256_file(path):
            raise DatasetBuildError("Crop hash differs from its stored provenance.")

    def _validate_manifest_references(
        self, metadata: Mapping[str, Any]
    ) -> None:
        super()._validate_database_references(metadata)
        annotation = self.database.connection.execute(
            """
            SELECT clip_id, revision, main_tags_json, taxonomy_version_id,
                   review_status, review_state, origin
            FROM clip_annotations WHERE id = ?
            """,
            (metadata["annotation_id"],),
        ).fetchone()
        workflow_state = self.database.get_clip_workflow_state(metadata["clip_id"])
        if (
            annotation is None
            or annotation["clip_id"] != metadata["clip_id"]
            or annotation["revision"] != metadata["annotation_revision"]
            or annotation["review_status"] != "verified"
            or annotation["review_state"] != "confirmed"
            or annotation["origin"]
            not in {"user_created", "user_corrected", "ai_accepted_by_user"}
            or annotation["origin"] != metadata.get("annotation_origin")
            or json.loads(annotation["main_tags_json"]) != metadata["main_tags"]
            or annotation["taxonomy_version_id"] != metadata.get("taxonomy_version_id")
            or (
                workflow_state is not None
                and workflow_state["status"] != "approved"
            )
        ):
            raise DatasetBuildError(
                "Action label provenance differs from its eligible verified annotation revision."
            )
        frame_ids = metadata["frame_annotation_ids"]
        rows = {}
        for annotation_id in frame_ids:
            row = self.database.connection.execute(
                """
                SELECT source_video_id, clip_id, class_code, review_status,
                       origin, timestamp_ms, frame_index, source_frame_sha256,
                       timestamp_method
                FROM frame_annotations WHERE id = ?
                """,
                (annotation_id,),
            ).fetchone()
            if row is not None:
                rows[annotation_id] = row
        if set(rows) != set(frame_ids):
            raise DatasetBuildError("Action frame evidence references a missing detection.")
        for annotation_id, evidence in {
            item["frame_annotation_id"]: item for item in metadata["frame_evidence"]
        }.items():
            row = rows[annotation_id]
            if (
                row["source_video_id"] != metadata["source_video_id"]
                or row["clip_id"] != metadata["clip_id"]
                or row["class_code"] != "action_event"
                or row["review_status"] != "verified"
                or row["origin"]
                not in {"user_created", "user_corrected", "ai_accepted_by_user"}
                or row["timestamp_ms"] != evidence["timestamp_ms"]
                or row["frame_index"] != evidence["frame_index"]
                or row["source_frame_sha256"] != evidence["source_frame_sha256"]
                or row["timestamp_method"] != evidence["timestamp_method"]
            ):
                raise DatasetBuildError(
                    f"Action frame evidence differs from its verified detection: {annotation_id}."
                )
        selected = rows.get(metadata["frame_annotation_id"])
        if (
            selected is None
            or selected["timestamp_ms"] != metadata["timestamp_ms"]
            or selected["frame_index"] != metadata["frame_index"]
            or selected["source_frame_sha256"]
            != metadata["crop_provenance"]["source_frame_sha256"]
            or selected["timestamp_method"] != metadata["timestamp_method"]
        ):
            raise DatasetBuildError("Selected crop does not match its verified source frame.")
        detection = self.database.connection.execute(
            """
            SELECT bbox_json, frame_width, frame_height
            FROM frame_annotations WHERE id = ?
            """,
            (metadata["frame_annotation_id"],),
        ).fetchone()
        if (
            detection is None
            or json.loads(detection["bbox_json"])
            != metadata["crop_provenance"]["bbox_xyxy"]
            or detection["frame_width"] != metadata["crop_provenance"]["frame_width"]
            or detection["frame_height"] != metadata["crop_provenance"]["frame_height"]
        ):
            raise DatasetBuildError(
                "Action crop box differs from its verified detection annotation."
            )


def builder_for_task(
    task_name: str,
    dataset_root: str | Path,
    quotas: Mapping[str, Mapping[str, Any]],
    *,
    database: Any | None = None,
) -> TaskDatasetBuilder:
    builders = {
        "yolo_action_event": YoloActionEventDatasetBuilder,
        "action_group_classifier": ActionGroupClassifierDatasetBuilder,
    }
    try:
        builder_type = builders[task_name]
        quota = DatasetQuota.from_mapping(quotas[task_name])
    except KeyError as exc:
        raise ValueError(f"Unknown or unconfigured dataset task: {task_name}") from exc
    return builder_type(dataset_root, quota, database=database)
