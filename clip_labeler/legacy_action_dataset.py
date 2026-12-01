from __future__ import annotations

import hashlib
import json
import stat
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image, ImageFilter, ImageStat

from .support.dataset_audit import _candidate_pairs, _difference_hash
from .support.model_registry import ACTION_CLASSES


_NEAR_DUPLICATE_DISTANCE = 6
_QUALITY_THRESHOLDS = {
    "low_resolution_short_side_pixels": 224,
    "very_low_resolution_short_side_pixels": 64,
    "extreme_aspect_ratio_below": 0.5,
    "extreme_aspect_ratio_above": 2.0,
    "small_file_bytes": 3 * 1024,
    "large_file_bytes": 10 * 1024 * 1024,
    "dark_brightness_mean_below": 32.0,
    "bright_brightness_mean_above": 225.0,
    "low_contrast_stddev_below": 8.0,
    "near_uniform_contrast_stddev_below": 3.0,
    "low_sharpness_laplacian_variance_below": 100.0,
}
_IMAGE_EXTENSIONS = {
    ".bmp",
    ".gif",
    ".jpeg",
    ".jpg",
    ".pgm",
    ".png",
    ".ppm",
    ".tif",
    ".tiff",
    ".webp",
}
_SPLITS = ("train", "val")


@dataclass(frozen=True)
class LegacyActionIssue:
    code: str
    message: str
    path: str | None = None
    severity: str = "error"


@dataclass(frozen=True)
class LegacyActionFinding:
    code: str
    category: str
    priority: str
    evidence: str
    recommended_action: str
    relative_path: str | None = None
    class_name: str | None = None
    split: str | None = None


@dataclass(frozen=True)
class LegacyActionNearDuplicate:
    first_path: str
    second_path: str
    hamming_distance: int
    across_splits: bool


@dataclass(frozen=True)
class LegacyActionSample:
    relative_path: str
    image_path: Path
    split: str
    class_name: str
    class_id: int | None
    size_bytes: int | None
    sha256: str | None
    image_width: int | None = None
    image_height: int | None = None
    aspect_ratio: float | None = None
    brightness_mean: float | None = None
    contrast_stddev: float | None = None
    laplacian_variance: float | None = None
    difference_hash: int | None = None
    issues: tuple[LegacyActionIssue, ...] = ()
    findings: tuple[LegacyActionFinding, ...] = ()

    @property
    def usable(self) -> bool:
        return self.sha256 is not None and not self.issues and self.class_id is not None


@dataclass(frozen=True)
class LegacyActionDatasetReport:
    root: Path
    root_status: str
    class_map_status: str
    class_counts: dict[str, dict[str, int]]
    samples: tuple[LegacyActionSample, ...]
    issues: tuple[LegacyActionIssue, ...]
    duplicate_groups: tuple[tuple[str, ...], ...]
    validation_leakage_groups: tuple[tuple[str, ...], ...]
    fingerprint: str | None
    near_duplicate_pairs: tuple[LegacyActionNearDuplicate, ...] = ()
    class_distribution: dict[str, dict[str, int | float | None]] | None = None
    split_distribution: dict[str, int | float] | None = None
    extension_counts: dict[str, int] | None = None
    underrepresented_classes: tuple[str, ...] = ()
    findings: tuple[LegacyActionFinding, ...] = ()
    image_quality_summary: dict[str, dict[str, float | int]] | None = None
    readiness: dict[str, str] | None = None

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    @property
    def usable_samples(self) -> tuple[LegacyActionSample, ...]:
        return tuple(sample for sample in self.samples if sample.usable)

    @property
    def usable_count(self) -> int:
        return len(self.usable_samples)

    @property
    def unknown_classes(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    sample.class_name
                    for sample in self.samples
                    if sample.class_id is None
                }
            )
        )

    @property
    def missing_class_directories(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                issue.path
                for issue in self.issues
                if issue.code == "missing_class_directory" and issue.path is not None
            )
        )

    @property
    def training_ready(self) -> bool:
        return (
            self.root_status == "ready"
            and self.class_map_status == "valid"
            and self.usable_count == self.sample_count
            and not any(issue.severity == "error" for issue in self.issues)
            and not self.validation_leakage_groups
            and all(
                self.class_counts[split][label] > 0
                for split in _SPLITS
                for label in ACTION_CLASSES
            )
        )

    def to_dict(self) -> dict:
        findings_by_priority = Counter(
            finding.priority for finding in self.findings
        )
        invalid_image_count = sum(
            sample.sha256 is None or bool(sample.issues)
            for sample in self.samples
        )
        unmapped_sample_count = sum(
            sample.class_id is None for sample in self.samples
        )
        return {
            "audit_version": 1,
            "root": str(self.root),
            "root_status": self.root_status,
            "class_map_status": self.class_map_status,
            "executive_summary": {
                "sample_count": self.sample_count,
                "training_usable_count": self.usable_count,
                "invalid_or_unreadable_image_count": invalid_image_count,
                "unmapped_sample_count": unmapped_sample_count,
                "canonical_class_count": len(ACTION_CLASSES),
                "train_count": (self.split_distribution or {}).get("train", 0),
                "validation_count": (self.split_distribution or {}).get(
                    "validation", 0
                ),
                "exact_duplicate_group_count": len(self.duplicate_groups),
                "exact_cross_split_duplicate_group_count": len(
                    self.validation_leakage_groups
                ),
                "near_duplicate_pair_count": len(self.near_duplicate_pairs),
                "near_cross_split_pair_count": sum(
                    pair.across_splits for pair in self.near_duplicate_pairs
                ),
                "flagged_sample_count": sum(
                    bool(sample.findings) for sample in self.samples
                ),
                "finding_counts_by_priority": dict(findings_by_priority),
                "training_data_validation": (
                    "eligible by existing legacy adapter checks"
                    if self.training_ready
                    else "blocked by existing legacy adapter checks"
                ),
                "semantic_label_quality": (
                    "unverified; no human semantic label review is implied"
                ),
                "source_video_leakage": (
                    "cannot be conclusively evaluated; provenance is unavailable"
                ),
            },
            "canonical_classes": [
                {"name": name, "id": class_id}
                for name, class_id in ACTION_CLASSES.items()
            ],
            "sample_count": self.sample_count,
            "usable_count": self.usable_count,
            "invalid_count": invalid_image_count,
            "invalid_image_count": invalid_image_count,
            "unmapped_sample_count": unmapped_sample_count,
            "training_ineligible_count": self.sample_count - self.usable_count,
            "class_counts": self.class_counts,
            "class_distribution": self.class_distribution or {},
            "split_distribution": self.split_distribution or {},
            "supported_extension_counts": self.extension_counts or {},
            "underrepresented_classes": list(self.underrepresented_classes),
            "duplicate_groups": [list(group) for group in self.duplicate_groups],
            "validation_leakage_groups": [
                list(group) for group in self.validation_leakage_groups
            ],
            "near_duplicate_method": (
                "Existing project 64-bit difference hash; candidates at Hamming "
                f"distance <= {_NEAR_DUPLICATE_DISTANCE} require human review."
            ),
            "near_duplicate_distance_threshold": _NEAR_DUPLICATE_DISTANCE,
            "near_duplicate_pairs": [
                {
                    "first_path": pair.first_path,
                    "second_path": pair.second_path,
                    "hamming_distance": pair.hamming_distance,
                    "across_splits": pair.across_splits,
                }
                for pair in self.near_duplicate_pairs
            ],
            "image_quality_summary": self.image_quality_summary or {},
            "quality_thresholds": _QUALITY_THRESHOLDS,
            "findings": [
                {
                    "code": finding.code,
                    "category": finding.category,
                    "priority": finding.priority,
                    "evidence": finding.evidence,
                    "recommended_action": finding.recommended_action,
                    "relative_path": finding.relative_path,
                    "class_name": finding.class_name,
                    "split": finding.split,
                }
                for finding in self.findings
            ],
            "readiness": self.readiness or {},
            "source_video_provenance": (
                "Unavailable; image hashes and filenames cannot establish or "
                "exclude source-video split leakage."
            ),
            "fingerprint": self.fingerprint,
            "issues": [
                {
                    "code": issue.code,
                    "message": issue.message,
                    "path": issue.path,
                    "severity": issue.severity,
                }
                for issue in self.issues
            ],
            "samples": [
                {
                    "relative_path": sample.relative_path,
                    "split": sample.split,
                    "class_name": sample.class_name,
                    "class_id": sample.class_id,
                    "usable": sample.usable,
                    "size_bytes": sample.size_bytes,
                    "sha256": sample.sha256,
                    "image_width": sample.image_width,
                    "image_height": sample.image_height,
                    "aspect_ratio": sample.aspect_ratio,
                    "brightness_mean": sample.brightness_mean,
                    "contrast_stddev": sample.contrast_stddev,
                    "laplacian_variance": sample.laplacian_variance,
                    "findings": [
                        {
                            "code": finding.code,
                            "category": finding.category,
                            "priority": finding.priority,
                            "evidence": finding.evidence,
                            "recommended_action": finding.recommended_action,
                        }
                        for finding in sample.findings
                    ],
                }
                for sample in self.samples
            ],
        }


class LegacyActionDatasetAdapter:
    """Read-only inventory for the historical Action ImageFolder dataset."""

    def __init__(self, dataset_root: str | Path):
        self.root = Path(dataset_root).expanduser().absolute()

    def inspect(self) -> LegacyActionDatasetReport:
        issues: list[LegacyActionIssue] = []
        samples: list[LegacyActionSample] = []
        class_counts = {
            split: {label: 0 for label in ACTION_CLASSES}
            for split in _SPLITS
        }

        try:
            root_metadata = self.root.lstat()
        except FileNotFoundError:
            return self._empty_report(
                "missing",
                "missing",
                LegacyActionIssue(
                    "missing_root",
                    "Legacy CNN Action dataset directory is missing.",
                    str(self.root),
                ),
                class_counts,
            )
        except OSError as error:
            return self._empty_report(
                "unreadable",
                "unavailable",
                LegacyActionIssue(
                    "unreadable_root",
                    f"Cannot inspect legacy dataset root: {error}",
                    str(self.root),
                ),
                class_counts,
            )
        if stat.S_ISLNK(root_metadata.st_mode) or not stat.S_ISDIR(
            root_metadata.st_mode
        ):
            return self._empty_report(
                "unsafe",
                "unavailable",
                LegacyActionIssue(
                    "unsafe_root",
                    "Legacy dataset root must be a regular directory, not a symlink.",
                    str(self.root),
                ),
                class_counts,
            )

        class_map_status = self._inspect_class_map(issues)
        try:
            root_entries = sorted(self.root.iterdir(), key=lambda path: path.name)
        except OSError as error:
            issues.append(
                LegacyActionIssue(
                    "unreadable_root",
                    f"Cannot list legacy dataset root: {error}",
                    str(self.root),
                )
            )
            return self._report(
                "unreadable", class_map_status, class_counts, samples, issues
            )

        allowed_root_names = {"action_class_map.json", *_SPLITS}
        for entry in root_entries:
            if entry.name not in allowed_root_names:
                issues.append(
                    LegacyActionIssue(
                        "unexpected_root_entry",
                        "Unexpected entry is not part of the ImageFolder dataset contract.",
                        str(entry),
                    )
                )

        for split in _SPLITS:
            split_root = self.root / split
            try:
                split_metadata = split_root.lstat()
            except FileNotFoundError:
                issues.append(
                    LegacyActionIssue(
                        "missing_split",
                        f"Required {split!r} split directory is missing.",
                        str(split_root),
                    )
                )
                continue
            except OSError as error:
                issues.append(
                    LegacyActionIssue(
                        "unreadable_split",
                        f"Cannot inspect {split!r} split: {error}",
                        str(split_root),
                    )
                )
                continue
            if stat.S_ISLNK(split_metadata.st_mode) or not stat.S_ISDIR(
                split_metadata.st_mode
            ):
                issues.append(
                    LegacyActionIssue(
                        "unsafe_split",
                        f"The {split!r} split must be a regular directory.",
                        str(split_root),
                    )
                )
                continue
            try:
                class_entries = sorted(
                    split_root.iterdir(), key=lambda path: path.name
                )
            except OSError as error:
                issues.append(
                    LegacyActionIssue(
                        "unreadable_split",
                        f"Cannot list {split!r} split: {error}",
                        str(split_root),
                    )
                )
                continue

            present_classes: set[str] = set()
            for class_root in class_entries:
                try:
                    class_metadata = class_root.lstat()
                except OSError as error:
                    issues.append(
                        LegacyActionIssue(
                            "unreadable_class",
                            f"Cannot inspect class entry: {error}",
                            str(class_root),
                        )
                    )
                    continue
                if stat.S_ISLNK(class_metadata.st_mode) or not stat.S_ISDIR(
                    class_metadata.st_mode
                ):
                    issues.append(
                        LegacyActionIssue(
                            "unexpected_class_entry",
                            "Split entries must be class directories.",
                            str(class_root),
                        )
                    )
                    continue
                label = class_root.name
                if label in ACTION_CLASSES:
                    present_classes.add(label)
                else:
                    issues.append(
                        LegacyActionIssue(
                            "unknown_class_directory",
                            f"Unmapped class folder {label!r} is excluded from training.",
                            str(class_root),
                        )
                    )
                self._inspect_class_directory(
                    class_root,
                    split,
                    label,
                    ACTION_CLASSES.get(label),
                    samples,
                    class_counts,
                    issues,
                )

            for label in ACTION_CLASSES:
                if label not in present_classes:
                    issues.append(
                        LegacyActionIssue(
                            "missing_class_directory",
                            f"Required class folder {label!r} is missing from {split!r}.",
                            f"{split}/{label}",
                        )
                    )

        duplicate_groups, leakage_groups = self._find_duplicates(samples)
        for paths in duplicate_groups:
            path_samples = [
                sample for sample in samples if sample.relative_path in paths
            ]
            is_leakage = len({sample.split for sample in path_samples}) > 1
            issues.append(
                LegacyActionIssue(
                    "train_validation_duplicate" if is_leakage else "duplicate_image",
                    (
                        "Identical image content occurs in both training and validation; "
                        "training is blocked to prevent validation leakage."
                        if is_leakage
                        else "Identical image content occurs more than once."
                    ),
                    " | ".join(paths),
                    "error" if is_leakage else "warning",
                )
            )
        near_duplicate_pairs = self._find_near_duplicates(samples)
        samples = self._attach_duplicate_findings(
            samples, duplicate_groups, near_duplicate_pairs
        )

        return self._report(
            "ready",
            class_map_status,
            class_counts,
            samples,
            issues,
            duplicate_groups=duplicate_groups,
            leakage_groups=leakage_groups,
            near_duplicate_pairs=near_duplicate_pairs,
        )

    def _inspect_class_map(self, issues: list[LegacyActionIssue]) -> str:
        path = self.root / "action_class_map.json"
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            issues.append(
                LegacyActionIssue(
                    "missing_class_map",
                    "The legacy class map file is missing.",
                    str(path),
                )
            )
            return "missing"
        except OSError as error:
            issues.append(
                LegacyActionIssue(
                    "unreadable_class_map",
                    f"Cannot inspect legacy class map: {error}",
                    str(path),
                )
            )
            return "unreadable"
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
            issues.append(
                LegacyActionIssue(
                    "unsafe_class_map",
                    "The legacy class map must be a regular file.",
                    str(path),
                )
            )
            return "invalid"
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            issues.append(
                LegacyActionIssue(
                    "invalid_class_map",
                    f"Cannot read legacy class map: {error}",
                    str(path),
                )
            )
            return "invalid"
        if value != ACTION_CLASSES:
            issues.append(
                LegacyActionIssue(
                    "class_map_mismatch",
                    "Legacy class map does not exactly match the canonical Action mapping.",
                    str(path),
                )
            )
            return "invalid"
        return "valid"

    def _inspect_class_directory(
        self,
        class_root: Path,
        split: str,
        label: str,
        class_id: int | None,
        samples: list[LegacyActionSample],
        class_counts: dict[str, dict[str, int]],
        issues: list[LegacyActionIssue],
    ) -> None:
        try:
            entries = sorted(class_root.iterdir(), key=lambda path: path.name)
        except OSError as error:
            issues.append(
                LegacyActionIssue(
                    "unreadable_class",
                    f"Cannot list class folder: {error}",
                    str(class_root),
                )
            )
            return
        for path in entries:
            if not path.is_file() and not path.is_symlink():
                issues.append(
                    LegacyActionIssue(
                        "nested_directory",
                        "Nested directories are not supported by this ImageFolder layout.",
                        str(path),
                    )
                )
                continue
            if path.suffix.lower() not in _IMAGE_EXTENSIONS:
                issues.append(
                    LegacyActionIssue(
                        "unsupported_file",
                        "File is not a supported ImageFolder image and is excluded.",
                        str(path),
                    )
                )
                continue
            relative_path = path.relative_to(self.root).as_posix()
            sample_issues: list[LegacyActionIssue] = []
            size_bytes = None
            digest = None
            image_width = None
            image_height = None
            brightness_mean = None
            contrast_stddev = None
            laplacian_variance = None
            difference_hash = None
            try:
                metadata = path.lstat()
                size_bytes = metadata.st_size
                if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(
                    metadata.st_mode
                ):
                    raise OSError("Image path is not a regular file.")
                hasher = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        hasher.update(block)
                digest = hasher.hexdigest()
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    image.load()
                    image_width, image_height = image.size
                    grayscale = image.convert("L").resize((128, 128))
                    image_stats = ImageStat.Stat(grayscale)
                    brightness_mean = image_stats.mean[0]
                    contrast_stddev = image_stats.stddev[0]
                    laplacian = grayscale.filter(
                        ImageFilter.Kernel(
                            (3, 3),
                            (0, 1, 0, 1, -4, 1, 0, 1, 0),
                            scale=1,
                            offset=128,
                        )
                    )
                    laplacian_variance = ImageStat.Stat(laplacian).var[0]
                difference_hash = _difference_hash(path)
                after = path.stat()
                if (metadata.st_size, metadata.st_mtime_ns) != (
                    after.st_size,
                    after.st_mtime_ns,
                ):
                    raise OSError("Image changed while it was being inspected.")
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                issue = LegacyActionIssue(
                    "invalid_image",
                    f"Image is missing, unreadable, or invalid: {error}",
                    relative_path,
                )
                issues.append(issue)
                sample_issues.append(issue)
                difference_hash = None
            aspect_ratio = (
                image_width / image_height
                if image_width is not None and image_height
                else None
            )
            sample_findings = self._quality_findings(
                relative_path,
                split,
                label,
                size_bytes,
                image_width,
                image_height,
                aspect_ratio,
                brightness_mean,
                contrast_stddev,
                laplacian_variance,
            )
            if sample_issues:
                sample_findings.append(
                    LegacyActionFinding(
                        "invalid_image",
                        "image_integrity",
                        "critical",
                        sample_issues[0].message,
                        "Exclude from training; inspect the original file manually.",
                        relative_path,
                        label,
                        split,
                    )
                )
            if class_id is None:
                sample_findings.append(
                    LegacyActionFinding(
                        "unknown_class",
                        "class_mapping",
                        "high",
                        f"Folder {label!r} is not in the canonical nine-class mapping.",
                        "Review the folder mapping; do not infer or change the label automatically.",
                        relative_path,
                        label,
                        split,
                    )
                )
            sample = LegacyActionSample(
                relative_path=relative_path,
                image_path=path,
                split=split,
                class_name=label,
                class_id=class_id,
                size_bytes=size_bytes,
                sha256=digest,
                image_width=image_width,
                image_height=image_height,
                aspect_ratio=aspect_ratio,
                brightness_mean=brightness_mean,
                contrast_stddev=contrast_stddev,
                laplacian_variance=laplacian_variance,
                difference_hash=difference_hash,
                issues=tuple(sample_issues),
                findings=tuple(sample_findings),
            )
            samples.append(sample)
            if sample.usable and class_id is not None:
                class_counts[split][label] += 1

    @staticmethod
    def _find_duplicates(
        samples: list[LegacyActionSample],
    ) -> tuple[tuple[tuple[str, ...], ...], tuple[tuple[str, ...], ...]]:
        by_hash: dict[str, list[LegacyActionSample]] = defaultdict(list)
        for sample in samples:
            if sample.sha256 is not None:
                by_hash[sample.sha256].append(sample)
        groups = tuple(
            tuple(sorted(sample.relative_path for sample in group))
            for group in by_hash.values()
            if len(group) > 1
        )
        leakage = tuple(
            group
            for group in groups
            if len(
                {
                    sample.split
                    for sample in samples
                    if sample.relative_path in group
                }
            ) > 1
        )
        return tuple(sorted(groups)), tuple(sorted(leakage))

    @staticmethod
    def _quality_findings(
        relative_path: str,
        split: str,
        class_name: str,
        size_bytes: int | None,
        width: int | None,
        height: int | None,
        aspect_ratio: float | None,
        brightness_mean: float | None,
        contrast_stddev: float | None,
        laplacian_variance: float | None,
    ) -> list[LegacyActionFinding]:
        findings: list[LegacyActionFinding] = []

        def add(code: str, category: str, priority: str, evidence: str, action: str) -> None:
            findings.append(
                LegacyActionFinding(
                    code,
                    category,
                    priority,
                    evidence,
                    action,
                    relative_path,
                    class_name,
                    split,
                )
            )

        thresholds = _QUALITY_THRESHOLDS
        if width is not None and height is not None:
            short_side = min(width, height)
            if short_side < thresholds["very_low_resolution_short_side_pixels"]:
                add(
                    "very_low_resolution",
                    "image_quality",
                    "medium",
                    f"Image is {width}x{height}; its shorter side is {short_side}px.",
                    "Inspect at full size; decide whether it is visually usable.",
                )
            elif short_side < thresholds["low_resolution_short_side_pixels"]:
                add(
                    "low_resolution",
                    "image_quality",
                    "low",
                    f"Image is {width}x{height}; its shorter side is {short_side}px.",
                    "Review for upscaling or crop-detail loss; this is not an automatic rejection.",
                )
        if aspect_ratio is not None and (
            aspect_ratio < thresholds["extreme_aspect_ratio_below"]
            or aspect_ratio > thresholds["extreme_aspect_ratio_above"]
        ):
            add(
                "extreme_aspect_ratio",
                "image_quality",
                "medium",
                f"Image aspect ratio is {aspect_ratio:.3f}.",
                "Check for unintended crop or unusual framing.",
            )
        if size_bytes is not None and size_bytes < thresholds["small_file_bytes"]:
            add(
                "small_file",
                "image_quality",
                "low",
                f"File size is {size_bytes} bytes.",
                "Review image detail and compression; file size alone does not establish a defect.",
            )
        if size_bytes is not None and size_bytes > thresholds["large_file_bytes"]:
            add(
                "large_file",
                "image_quality",
                "low",
                f"File size is {size_bytes} bytes.",
                "Review for unusual encoding or dimensions.",
            )
        if brightness_mean is not None and (
            brightness_mean < thresholds["dark_brightness_mean_below"]
            or brightness_mean > thresholds["bright_brightness_mean_above"]
        ):
            add(
                "extreme_brightness",
                "image_quality",
                "medium",
                f"Mean grayscale brightness is {brightness_mean:.1f}/255.",
                "Check whether the action is visually identifiable.",
            )
        if contrast_stddev is not None and (
            contrast_stddev < thresholds["low_contrast_stddev_below"]
        ):
            code = (
                "near_uniform"
                if contrast_stddev
                < thresholds["near_uniform_contrast_stddev_below"]
                else "low_contrast"
            )
            add(
                code,
                "image_quality",
                "medium",
                f"Grayscale contrast standard deviation is {contrast_stddev:.1f}.",
                "Inspect for blank, uniform, or low-contrast content.",
            )
        if (
            laplacian_variance is not None
            and laplacian_variance
            < thresholds["low_sharpness_laplacian_variance_below"]
            and contrast_stddev is not None
            and contrast_stddev
            >= thresholds["near_uniform_contrast_stddev_below"]
        ):
            add(
                "low_sharpness_indicator",
                "image_quality",
                "medium",
                f"Downsampled Laplacian variance is {laplacian_variance:.1f}.",
                "Review sharpness visually; this numeric indicator is not a label judgment.",
            )
        return findings

    @staticmethod
    def _find_near_duplicates(
        samples: list[LegacyActionSample],
    ) -> tuple[LegacyActionNearDuplicate, ...]:
        near_duplicates: list[LegacyActionNearDuplicate] = []
        valid_by_split = {
            split: [
                sample
                for sample in samples
                if sample.split == split and sample.difference_hash is not None
            ]
            for split in _SPLITS
        }
        for split_samples in valid_by_split.values():
            hashes = [sample.difference_hash for sample in split_samples]
            for left_index, right_index, distance in _candidate_pairs(
                hashes, hashes, _NEAR_DUPLICATE_DISTANCE
            ):
                left, right = split_samples[left_index], split_samples[right_index]
                if left.sha256 != right.sha256:
                    near_duplicates.append(
                        LegacyActionNearDuplicate(
                            left.relative_path,
                            right.relative_path,
                            distance,
                            False,
                        )
                    )
        train_samples = valid_by_split["train"]
        validation_samples = valid_by_split["val"]
        train_hashes = [sample.difference_hash for sample in train_samples]
        validation_hashes = [
            sample.difference_hash for sample in validation_samples
        ]
        for train_index, validation_index, distance in _candidate_pairs(
            train_hashes, validation_hashes, _NEAR_DUPLICATE_DISTANCE
        ):
            train_sample = train_samples[train_index]
            validation_sample = validation_samples[validation_index]
            if train_sample.sha256 != validation_sample.sha256:
                near_duplicates.append(
                    LegacyActionNearDuplicate(
                        train_sample.relative_path,
                        validation_sample.relative_path,
                        distance,
                        True,
                    )
                )
        return tuple(
            sorted(
                near_duplicates,
                key=lambda pair: (
                    not pair.across_splits,
                    pair.hamming_distance,
                    pair.first_path,
                    pair.second_path,
                ),
            )
        )

    @staticmethod
    def _attach_duplicate_findings(
        samples: list[LegacyActionSample],
        duplicate_groups: tuple[tuple[str, ...], ...],
        near_duplicate_pairs: tuple[LegacyActionNearDuplicate, ...],
    ) -> list[LegacyActionSample]:
        findings_by_path: dict[str, list[LegacyActionFinding]] = defaultdict(list)
        sample_by_path = {sample.relative_path: sample for sample in samples}
        for group in duplicate_groups:
            group_samples = [sample_by_path[path] for path in group]
            across_splits = len({sample.split for sample in group_samples}) > 1
            for sample in group_samples:
                findings_by_path[sample.relative_path].append(
                    LegacyActionFinding(
                        "exact_duplicate_across_splits"
                        if across_splits
                        else "exact_duplicate",
                        "split_integrity" if across_splits else "duplicate",
                        "high" if across_splits else "medium",
                        "Exact SHA-256 match: " + ", ".join(group),
                        (
                            "Manually investigate possible train/validation leakage; "
                            "do not move samples automatically."
                            if across_splits
                            else "Review whether duplicated copies are intentional."
                        ),
                        sample.relative_path,
                        sample.class_name,
                        sample.split,
                    )
                )
        for pair in near_duplicate_pairs:
            for path, related_path in (
                (pair.first_path, pair.second_path),
                (pair.second_path, pair.first_path),
            ):
                sample = sample_by_path[path]
                findings_by_path[path].append(
                    LegacyActionFinding(
                        "near_duplicate_across_splits"
                        if pair.across_splits
                        else "near_duplicate_within_split",
                        "split_integrity" if pair.across_splits else "duplicate",
                        "high" if pair.across_splits else "medium",
                        (
                            f"Difference-hash Hamming distance {pair.hamming_distance}; "
                            f"possible match: {related_path}."
                        ),
                        (
                            "Visually compare both images and investigate possible split "
                            "leakage; this candidate is not proof of shared source video."
                            if pair.across_splits
                            else "Visually compare the pair; a perceptual-hash match is only a candidate."
                        ),
                        path,
                        sample.class_name,
                        sample.split,
                    )
                )
        return [
            replace(
                sample,
                findings=sample.findings
                + tuple(findings_by_path.get(sample.relative_path, ())),
            )
            for sample in samples
        ]

    def _empty_report(
        self,
        root_status: str,
        class_map_status: str,
        issue: LegacyActionIssue,
        class_counts: dict[str, dict[str, int]],
    ) -> LegacyActionDatasetReport:
        return LegacyActionDatasetReport(
            root=self.root,
            root_status=root_status,
            class_map_status=class_map_status,
            class_counts=class_counts,
            samples=(),
            issues=(issue,),
            duplicate_groups=(),
            validation_leakage_groups=(),
            fingerprint=None,
            class_distribution={},
            split_distribution={},
            underrepresented_classes=(),
            extension_counts={},
            findings=(
                LegacyActionFinding(
                    issue.code,
                    "structure",
                    "critical",
                    issue.message,
                    "Restore the dataset root before attempting a new inspection.",
                    issue.path,
                ),
            ),
            image_quality_summary={},
            readiness={
                "structural_validity": "Not assessable.",
                "image_integrity": "Not assessable.",
                "class_mapping": "Not assessable.",
                "split_integrity": "Not assessable.",
                "label_quality": "Unverified; no human semantic review has occurred.",
                "provenance_confidence": "Unknown; source-video provenance is unavailable.",
                "overall_readiness": "Not assessable until the dataset can be inspected.",
                "first_experimental_training_run": "Not assessable.",
            },
        )

    def _report(
        self,
        root_status: str,
        class_map_status: str,
        class_counts: dict[str, dict[str, int]],
        samples: list[LegacyActionSample],
        issues: list[LegacyActionIssue],
        *,
        duplicate_groups: tuple[tuple[str, ...], ...] = (),
        leakage_groups: tuple[tuple[str, ...], ...] = (),
        near_duplicate_pairs: tuple[LegacyActionNearDuplicate, ...] = (),
    ) -> LegacyActionDatasetReport:
        fingerprint_data = [
            (
                sample.relative_path,
                sample.split,
                sample.class_name,
                sample.size_bytes,
                sample.sha256,
            )
            for sample in sorted(samples, key=lambda item: item.relative_path)
        ]
        fingerprint = hashlib.sha256(
            json.dumps(fingerprint_data, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        total_by_class = {
            label: class_counts["train"][label] + class_counts["val"][label]
            for label in ACTION_CLASSES
        }
        total_usable = sum(total_by_class.values())
        class_distribution = {
            label: {
                "train": class_counts["train"][label],
                "validation": class_counts["val"][label],
                "total": total_by_class[label],
                "percent": (
                    round(100 * total_by_class[label] / total_usable, 2)
                    if total_usable
                    else 0.0
                ),
                "train_validation_ratio": (
                    round(
                        class_counts["train"][label] / class_counts["val"][label],
                        3,
                    )
                    if class_counts["val"][label]
                    else None
                ),
            }
            for label in ACTION_CLASSES
        }
        underrepresented_classes = tuple(
            label
            for label, count in total_by_class.items()
            if total_usable and count / total_usable < 0.05
        )
        split_totals = {
            split: sum(class_counts[split].values()) for split in _SPLITS
        }
        total_splits = sum(split_totals.values())
        split_distribution = {
            "train": split_totals["train"],
            "validation": split_totals["val"],
            "train_percent": (
                round(100 * split_totals["train"] / total_splits, 2)
                if total_splits
                else 0.0
            ),
            "validation_percent": (
                round(100 * split_totals["val"] / total_splits, 2)
                if total_splits
                else 0.0
            ),
            "train_validation_ratio": (
                round(split_totals["train"] / split_totals["val"], 3)
                if split_totals["val"]
                else None
            ),
        }
        findings = [
            finding for sample in samples for finding in sample.findings
        ]
        findings.extend(self._issue_findings(issues, samples, self.root))
        if total_by_class and min(total_by_class.values()) > 0:
            imbalance_ratio = max(total_by_class.values()) / min(
                total_by_class.values()
            )
            if imbalance_ratio > 2:
                findings.append(
                    LegacyActionFinding(
                        "class_imbalance",
                        "class_distribution",
                        "medium",
                        f"Largest/smallest class count ratio is {imbalance_ratio:.2f}:1.",
                        "Account for this imbalance when interpreting an experimental run; do not rebalance automatically.",
                    )
                )
        for label in underrepresented_classes:
            findings.append(
                LegacyActionFinding(
                    "underrepresented_class",
                    "class_distribution",
                    "medium",
                    f"{label} has {total_by_class[label]} usable samples "
                    f"({class_distribution[label]['percent']:.2f}% of the dataset).",
                    "Review coverage before drawing conclusions; do not move or duplicate samples.",
                    class_name=label,
                )
            )
        if total_splits and split_totals["val"]:
            split_ratio = split_totals["train"] / split_totals["val"]
            if split_ratio < 3 or split_ratio > 6:
                findings.append(
                    LegacyActionFinding(
                        "split_size_imbalance",
                        "class_distribution",
                        "medium",
                        f"Train/validation size ratio is {split_ratio:.2f}:1.",
                        "Confirm this historical split is intentional before interpreting validation metrics.",
                    )
                )
        image_quality_summary = self._image_quality_summary(samples)
        structural_codes = {
            "missing_root",
            "unsafe_root",
            "missing_split",
            "unsafe_split",
            "missing_class_map",
            "invalid_class_map",
            "class_map_mismatch",
            "missing_class_directory",
            "unknown_class_directory",
            "nested_directory",
            "unexpected_class_entry",
            "unexpected_root_entry",
        }
        structural_valid = (
            root_status == "ready"
            and class_map_status == "valid"
            and not any(issue.code in structural_codes for issue in issues)
        )
        image_integrity_pass = all(
            sample.sha256 is not None and not sample.issues for sample in samples
        )
        training_validation_ready = (
            root_status == "ready"
            and class_map_status == "valid"
            and sum(sample.usable for sample in samples) == len(samples)
            and not any(issue.severity == "error" for issue in issues)
            and not leakage_groups
            and all(
                class_counts[split][label] > 0
                for split in _SPLITS
                for label in ACTION_CLASSES
            )
        )
        no_duplicates = not duplicate_groups and not near_duplicate_pairs
        readiness = {
            "structural_validity": (
                "Pass." if structural_valid else "Findings require review."
            ),
            "image_integrity": (
                "Pass; all discovered images are readable."
                if image_integrity_pass
                else f"{sum(sample.sha256 is None or bool(sample.issues) for sample in samples)} image(s) are invalid."
            ),
            "class_mapping": (
                "Pass; the class map matches all nine canonical classes."
                if class_map_status == "valid"
                and not any(sample.class_id is None for sample in samples)
                else "Findings require review."
            ),
            "split_integrity": (
                "No exact or near-duplicate image pairs found."
                if no_duplicates
                else "Duplicate candidates found; investigate before interpreting validation."
            ),
            "label_quality": (
                "Unverified; automated quality indicators cannot confirm semantic labels."
            ),
            "provenance_confidence": (
                "Low/unknown; source-video provenance is absent, so video-level leakage cannot be ruled out."
            ),
            "overall_readiness": (
                "Technical checks do not verify label semantics or source-video isolation. "
                "Human review is still required before label quality can be considered verified."
            ),
            "first_experimental_training_run": (
                "Technically eligible under the existing dataset checks; any first "
                "run should be treated as provisional because semantic labels and "
                "source-video isolation have not been verified."
                if training_validation_ready
                else "Blocked under the existing dataset checks until structural, "
                "image-integrity, mapping, or split findings are resolved."
            ),
        }
        priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        findings.sort(
            key=lambda finding: (
                priority_order.get(finding.priority, 4),
                finding.relative_path or "",
                finding.code,
            )
        )
        return LegacyActionDatasetReport(
            root=self.root,
            root_status=root_status,
            class_map_status=class_map_status,
            class_counts=class_counts,
            samples=tuple(samples),
            issues=tuple(issues),
            duplicate_groups=duplicate_groups,
            validation_leakage_groups=leakage_groups,
            fingerprint=fingerprint,
            near_duplicate_pairs=near_duplicate_pairs,
            class_distribution=class_distribution,
            split_distribution=split_distribution,
            underrepresented_classes=underrepresented_classes,
            extension_counts=dict(
                sorted(
                    Counter(
                        sample.image_path.suffix.lower()
                        for sample in samples
                    ).items()
                )
            ),
            findings=tuple(findings),
            image_quality_summary=image_quality_summary,
            readiness=readiness,
        )

    @staticmethod
    def _issue_findings(
        issues: list[LegacyActionIssue],
        samples: list[LegacyActionSample],
        root: Path,
    ) -> list[LegacyActionFinding]:
        known_sample_issues = {
            (issue.code, issue.path)
            for sample in samples
            for issue in sample.issues
        }
        priority_by_code = {
            "missing_root": "critical",
            "unreadable_root": "critical",
            "unsafe_root": "critical",
            "invalid_image": "critical",
            "train_validation_duplicate": "high",
            "class_map_mismatch": "high",
            "missing_class_directory": "high",
            "unknown_class_directory": "high",
            "missing_split": "high",
            "nested_directory": "medium",
        }
        findings = []
        for issue in issues:
            if (issue.code, issue.path) in known_sample_issues:
                continue
            try:
                relative_path = (
                    Path(issue.path).relative_to(root).as_posix()
                    if issue.path
                    else issue.path
                )
            except ValueError:
                relative_path = issue.path
            findings.append(
                LegacyActionFinding(
                    issue.code,
                    "structure",
                    priority_by_code.get(
                        issue.code, "medium" if issue.severity == "error" else "low"
                    ),
                    issue.message,
                    "Inspect the reported path and repair only after human review.",
                    relative_path,
                )
            )
        return findings

    @staticmethod
    def _image_quality_summary(
        samples: list[LegacyActionSample],
    ) -> dict[str, dict[str, float | int]]:
        metrics = {
            "width": [sample.image_width for sample in samples if sample.image_width is not None],
            "height": [sample.image_height for sample in samples if sample.image_height is not None],
            "aspect_ratio": [sample.aspect_ratio for sample in samples if sample.aspect_ratio is not None],
            "file_size_bytes": [sample.size_bytes for sample in samples if sample.size_bytes is not None],
            "brightness_mean": [sample.brightness_mean for sample in samples if sample.brightness_mean is not None],
            "contrast_stddev": [sample.contrast_stddev for sample in samples if sample.contrast_stddev is not None],
            "laplacian_variance": [sample.laplacian_variance for sample in samples if sample.laplacian_variance is not None],
        }
        summary = {}
        for name, values in metrics.items():
            if not values:
                continue
            ordered = sorted(values)
            summary[name] = {
                "min": round(ordered[0], 3),
                "p05": round(ordered[int(0.05 * (len(ordered) - 1))], 3),
                "median": round(ordered[len(ordered) // 2], 3),
                "p95": round(ordered[int(0.95 * (len(ordered) - 1))], 3),
                "max": round(ordered[-1], 3),
            }
        return summary
