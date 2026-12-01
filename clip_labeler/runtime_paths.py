from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


PACKAGE_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = PACKAGE_DIR.parent
_OWNER_FILE = ".clip-labeler-temp-owner.json"
DATASET_TASKS = {
    "yolo_action_event": {
        "label": "YOLO action-event detection",
        "versions": ("v1", "v2"),
    },
    "action_group_classifier": {
        "label": "Action Group classifier",
        "versions": ("v1", "v2"),
    },
}
SUPPORTED_VIDEO_SUFFIXES = (".avi", ".mkv", ".mov", ".mp4", ".webm")


def _file_sha256(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def user_state_directory() -> Path:
    return REPOSITORY_ROOT.resolve()


def canonical_database_path() -> Path:
    return (REPOSITORY_ROOT / "data" / "clip_labeler.sqlite3").resolve()


def resolve_database_path(database_path: str | Path | None = None) -> Path:
    if database_path is None:
        return canonical_database_path()
    return Path(database_path).expanduser().resolve()


def settings_directory() -> Path:
    return (REPOSITORY_ROOT / "config").resolve()


def log_directory() -> Path:
    return (REPOSITORY_ROOT / "logs").resolve()


def samples_root() -> Path:
    return (REPOSITORY_ROOT / "samples").resolve()


def discover_sample_videos(directory: str | Path | None = None) -> tuple[Path, ...]:
    root = Path(directory).expanduser().resolve() if directory is not None else samples_root()
    if not root.exists():
        raise FileNotFoundError(f"Clip Labeler samples directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Clip Labeler samples path is not a directory: {root}")
    return tuple(
        sorted(
            (
                path.resolve()
                for path in root.rglob("*")
                if path.is_file()
                and path.suffix.lower() in SUPPORTED_VIDEO_SUFFIXES
                and is_project_local_path(path)
            ),
            key=lambda path: (path.name.casefold(), str(path).casefold()),
        )
    )


def model_root() -> Path:
    return (REPOSITORY_ROOT / "models").resolve()


def is_project_local_path(path: str | Path) -> bool:
    candidate = Path(path).expanduser().resolve(strict=False)
    project_root = REPOSITORY_ROOT.resolve()
    return candidate == project_root or project_root in candidate.parents


def default_dataset_storage_root() -> Path:
    return (model_root() / "datasets").resolve()


def resolve_dataset_storage_root(
    dataset_root: str | Path | None = None,
    *,
    default: str | Path | None = None,
) -> Path:
    configured = dataset_root if dataset_root is not None else default
    if configured is None:
        return default_dataset_storage_root()
    if not isinstance(configured, (str, Path)) or not str(configured).strip():
        raise ValueError("Dataset storage root must be a non-empty path.")
    root = Path(configured).expanduser()
    if not root.is_absolute():
        root = (REPOSITORY_ROOT / root).resolve(strict=False)
    return root.resolve(strict=False)


def validate_dataset_storage_root(
    dataset_root: str | Path | None = None,
    *,
    default: str | Path | None = None,
    create_if_missing: bool = False,
) -> dict:
    root = resolve_dataset_storage_root(dataset_root, default=default)
    if root.name in {"", "."}:
        raise ValueError("Dataset root must not be empty.")
    if create_if_missing:
        root.mkdir(parents=True, exist_ok=True)
    if not root.exists():
        raise FileNotFoundError(f"Dataset storage root does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset storage root is not a directory: {root}")
    probe = root / f".clip-labeler-probe-{uuid.uuid4().hex}"
    try:
        with probe.open("x", encoding="utf-8") as stream:
            stream.write("probe")
        writable = True
    except OSError as exc:
        raise PermissionError(f"Dataset storage root is not writable: {root}") from exc
    finally:
        probe.unlink(missing_ok=True)
    free_bytes = shutil.disk_usage(root).free
    warning_threshold = max(1_000_000_000, int(free_bytes * 0.2))
    return {
        "root": root,
        "exists": True,
        "writable": writable,
        "free_bytes": free_bytes,
        "warning_threshold_bytes": warning_threshold,
    }


def resolve_dataset_task_root(
    task_name: str,
    *,
    dataset_root: str | Path | None = None,
    version: str = "v1",
    create_if_missing: bool = False,
) -> Path:
    known_tasks = tuple(DATASET_TASKS)
    if task_name not in known_tasks:
        raise ValueError(
            f"Unknown dataset task '{task_name}'. Known tasks: {', '.join(known_tasks)}"
        )
    if not isinstance(version, str) or not re.fullmatch(r"v[1-9][0-9]*", version):
        raise ValueError("Dataset version must use a name such as 'v1' or 'v2'.")
    root = resolve_dataset_storage_root(dataset_root)
    task_directory = root / task_name
    if task_directory.is_symlink():
        raise ValueError(f"Dataset task directory must not be a symbolic link: {task_directory}")
    task_root = task_directory / version
    if task_root.is_symlink():
        raise ValueError(f"Dataset version directory must not be a symbolic link: {task_root}")
    if create_if_missing:
        task_root.mkdir(parents=True, exist_ok=True)
    return task_root


def temporary_root() -> Path:
    root = (REPOSITORY_ROOT / "temp").resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _validate_operation(operation: str) -> str:
    normalized = "".join(
        character.lower() if character.isalnum() else "-"
        for character in operation
    ).strip("-")
    if not normalized:
        raise ValueError("Temporary operation name must contain letters or digits.")
    return normalized


def create_temporary_directory(operation: str) -> Path:
    operation_name = _validate_operation(operation)
    directory = Path(
        tempfile.mkdtemp(prefix=f"{operation_name}-", dir=temporary_root())
    ).resolve()
    owner = {
        "pid": os.getpid(),
        "created_at": time.time(),
        "operation": operation_name,
    }
    try:
        (directory / _OWNER_FILE).write_text(
            json.dumps(owner, sort_keys=True), encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(directory)
        raise
    return directory


def cleanup_temporary_directory(directory: str | Path) -> None:
    target = Path(directory).resolve()
    if target.parent != temporary_root() or not target.name:
        raise ValueError("Refusing to remove a directory outside Clip Labeler temp.")
    owner_path = target / _OWNER_FILE
    if not target.is_dir() or not owner_path.is_file():
        raise ValueError(f"Not a managed Clip Labeler temporary directory: {target}")
    owner = json.loads(owner_path.read_text(encoding="utf-8"))
    if owner.get("pid") != os.getpid():
        raise ValueError("Refusing to remove another process's temporary directory.")
    shutil.rmtree(target)


def _read_owned_directory(directory: Path) -> tuple[Path, dict]:
    source = directory.resolve()
    if source.parent != temporary_root():
        raise ValueError("Temporary source is outside Clip Labeler temp.")
    owner_path = source / _OWNER_FILE
    if not source.is_dir() or not owner_path.is_file():
        raise ValueError(f"Not a managed Clip Labeler temporary directory: {source}")
    owner = json.loads(owner_path.read_text(encoding="utf-8"))
    if owner.get("pid") != os.getpid():
        raise ValueError("Refusing to publish another process's temporary directory.")
    return source, owner


def publish_temporary_file(source: str | Path, destination: str | Path) -> Path:
    source_path = Path(source).resolve()
    target = Path(destination).resolve()
    _read_owned_directory(source_path.parent)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(source_path, target)
    except OSError as error:
        if error.errno != errno.EXDEV and getattr(error, "winerror", None) != 17:
            raise
        staging = target.with_name(f".{target.name}.{uuid.uuid4().hex}.stage")
        try:
            shutil.copy2(source_path, staging)
            os.rename(staging, target)
        finally:
            staging.unlink(missing_ok=True)
    return target


def publish_temporary_directory(
    source: str | Path, destination: str | Path
) -> Path:
    source_path, owner = _read_owned_directory(Path(source))
    target = Path(destination).resolve()
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    owner_path = source_path / _OWNER_FILE
    owner_path.unlink()
    try:
        os.rename(source_path, target)
    except OSError as error:
        if error.errno != errno.EXDEV and getattr(error, "winerror", None) != 17:
            owner_path.write_text(json.dumps(owner, sort_keys=True), encoding="utf-8")
            raise
        owner_path.write_text(json.dumps(owner, sort_keys=True), encoding="utf-8")
        staging = target.with_name(f".{target.name}.{uuid.uuid4().hex}.stage")
        try:
            shutil.copytree(
                source_path,
                staging,
                ignore=shutil.ignore_patterns(_OWNER_FILE),
            )
            source_files = {
                path.relative_to(source_path): path
                for path in source_path.rglob("*")
                if path.is_file() and path.name != _OWNER_FILE
            }
            staged_files = {
                path.relative_to(staging): path
                for path in staging.rglob("*")
                if path.is_file()
            }
            if source_files.keys() != staged_files.keys():
                raise IOError("Published directory file list differs from its staging source.")
            for relative_path, source_file in source_files.items():
                staged_file = staged_files[relative_path]
                if (
                    source_file.stat().st_size != staged_file.stat().st_size
                    or _file_sha256(source_file) != _file_sha256(staged_file)
                ):
                    raise IOError(
                        f"Published directory failed file verification: {relative_path}"
                    )
            os.rename(staging, target)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        shutil.rmtree(source_path)
        return target
    return target


@contextmanager
def temporary_directory(operation: str) -> Iterator[Path]:
    directory = create_temporary_directory(operation)
    try:
        yield directory
    finally:
        cleanup_temporary_directory(directory)


def _process_is_running(pid: int) -> bool:
    if pid <= 0:
        return True
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        open_process = kernel32.OpenProcess
        open_process.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
        open_process.restype = ctypes.c_void_p
        process = open_process(0x1000, False, pid)
        if process:
            kernel32.CloseHandle(ctypes.c_void_p(process))
            return True
        return ctypes.get_last_error() != 87
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    return True


def cleanup_abandoned_temporary_directories(
    *, minimum_age_seconds: float = 7 * 24 * 60 * 60
) -> list[Path]:
    if minimum_age_seconds < 0:
        raise ValueError("Minimum temporary-directory age cannot be negative.")
    root = temporary_root()
    now = time.time()
    removed = []
    for candidate in root.iterdir():
        if not candidate.is_dir():
            continue
        owner_path = candidate / _OWNER_FILE
        if not owner_path.is_file():
            continue
        try:
            owner = json.loads(owner_path.read_text(encoding="utf-8"))
            pid = owner["pid"]
            created_at = float(owner["created_at"])
            if (
                isinstance(pid, bool)
                or not isinstance(pid, int)
                or now - created_at < minimum_age_seconds
                or _process_is_running(pid)
            ):
                continue
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        shutil.rmtree(candidate)
        removed.append(candidate)
    return removed
