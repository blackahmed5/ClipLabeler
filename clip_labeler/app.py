from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import stat
import threading
import uuid
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QSignalBlocker,
    Qt,
    QSettings,
    QThreadPool,
    QTimer,
    QRectF,
)
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .support.model_registry import ACTION_CLASSES, MODEL_REGISTRY, YOLO_CLASSES
from .support.dataset_audit import audit_yolo_dataset

from .action_candidates import load_action_group_main_tag_candidates
from .action_dataset import ActionSampleCollectionService
from .action_training import ActionCNNTrainingService, ActionModelActivationService
from .config import load_config
from .db import DatasetDatabase
from .dataset_builder import DatasetQuota
from .dataset_inspection import (
    ActionGroupInspectionService,
    PoolSummary,
    SampleSummary,
    YoloActionEventInspectionService,
)
from .legacy_action_dataset import (
    LegacyActionDatasetAdapter,
    LegacyActionDatasetReport,
)
from .exports import ClipWebMExportService, TrainingDatasetService
from .media import MediaService
from .model_targets import MODEL_TARGETS
from .proposal_process import run_isolated_proposal_generation
from .runtime_paths import (
    cleanup_abandoned_temporary_directories,
    cleanup_temporary_directory,
    create_temporary_directory,
    default_dataset_storage_root,
    resolve_database_path,
    is_project_local_path,
    resolve_dataset_storage_root,
    samples_root,
    settings_directory,
    SUPPORTED_VIDEO_SUFFIXES,
    user_state_directory,
    validate_dataset_storage_root,
)
from .taxonomy import TaxonomyEngine
from .ui.video_workspace import VideoWorkspace, WORKSPACE_STYLESHEET
from .ui.workers import FunctionWorker
from .workflow import AnnotationService, ModelSuggestionService


logger = logging.getLogger("clip_labeler.app")


def audit_yolo_training_readiness(data_yaml_path: Path) -> dict[str, Any]:
    data_yaml_path = Path(data_yaml_path)
    dataset_root = data_yaml_path.parent
    try:
        root_metadata = dataset_root.lstat()
    except FileNotFoundError:
        return {
            "status": "not_found",
            "training_ready": False,
            "training_blockers": [f"Dataset directory not found: {dataset_root}"],
        }
    if stat.S_ISLNK(root_metadata.st_mode) or not stat.S_ISDIR(root_metadata.st_mode):
        return {
            "status": "unsafe_path",
            "training_ready": False,
            "training_blockers": [f"Dataset path is not a regular directory: {dataset_root}"],
        }
    try:
        config_metadata = data_yaml_path.lstat()
    except FileNotFoundError:
        return {
            "status": "not_found",
            "training_ready": False,
            "training_blockers": [f"Dataset YAML not found: {data_yaml_path}"],
        }
    if stat.S_ISLNK(config_metadata.st_mode) or not stat.S_ISREG(config_metadata.st_mode):
        return {
            "status": "unsafe_path",
            "training_ready": False,
            "training_blockers": [f"Dataset YAML is not a regular file: {data_yaml_path}"],
        }

    report = audit_yolo_dataset(data_yaml_path)
    blockers: list[str] = []
    if report.get("status") != "audited":
        blockers.append(
            report.get("error")
            or f"Dataset audit did not complete: {report.get('status', 'unknown status')}."
        )
    blockers.extend(
        f"Dataset configuration: {message}"
        for message in report.get("config_errors", ())
    )
    for key, description in (
        ("missing_annotations", "images are missing labels"),
        ("orphan_annotations", "labels have no matching image"),
        ("corrupt_images", "images are unreadable"),
        ("train_validation_duplicates", "exact duplicates cross train and validation"),
    ):
        count = len(report.get(key, ()))
        if count:
            blockers.append(f"{count} {description}.")
    for issue in report.get("malformed_annotations", ()):
        filename = Path(issue.get("path", "label file")).name
        line = issue.get("line")
        location = f"{filename}:{line}" if line else filename
        blockers.append(
            f"Invalid annotation at {location}: {issue.get('reason', 'invalid label')}."
        )

    train_counts = report.get("class_distribution", {}).get("train", {})
    missing_train_classes = [
        item for item, count in train_counts.items() if not count
    ]
    if missing_train_classes:
        blockers.append(
            "Training split has no examples for "
            + ", ".join(missing_train_classes)
            + "."
        )

    report["training_ready"] = not blockers
    report["training_blockers"] = blockers
    return report


class DatasetPreviewLabel(QLabel):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._source_pixmap = QPixmap()
        self._boxes: tuple[tuple[str, float, float, float, float], ...] = ()

    def set_dataset_image(
        self,
        pixmap: QPixmap,
        boxes: tuple[tuple[str, float, float, float, float], ...] = (),
    ) -> None:
        self._source_pixmap = pixmap
        self._boxes = boxes if not pixmap.isNull() else ()
        if pixmap.isNull():
            QLabel.setPixmap(self, QPixmap())
            return
        self._render_dataset_image()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render_dataset_image()

    def _render_dataset_image(self) -> None:
        if self._source_pixmap.isNull() or self.width() <= 0 or self.height() <= 0:
            return
        rendered = self._source_pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        painter = QPainter(rendered)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#63d6ff"), 2))
        for label, center_x, center_y, width, height in self._boxes:
            rect = QRectF(
                (center_x - width / 2) * rendered.width(),
                (center_y - height / 2) * rendered.height(),
                width * rendered.width(),
                height * rendered.height(),
            )
            painter.drawRect(rect)
            painter.drawText(rect.left() + 3, max(12, rect.top() - 3), label)
        painter.end()
        QLabel.setPixmap(self, rendered)


class ClipLabelerWindow(QMainWindow):
    """Independent clip annotation, suggestion review, and dataset preparation UI."""

    def __init__(
        self,
        *,
        database_path: str | Path | None = None,
        settings_path: str | Path | None = None,
    ):
        super().__init__()
        self.config = load_config()
        self.taxonomy = TaxonomyEngine(self.config.taxonomy_path)
        self.media = MediaService()
        cleanup_abandoned_temporary_directories()
        data_dir = user_state_directory()
        self.data_directory = data_dir
        effective_settings_path = (
            Path(settings_path).expanduser().resolve()
            if settings_path is not None
            else settings_directory() / "settings.ini"
        )
        effective_settings_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings = QSettings(
            str(effective_settings_path), QSettings.IniFormat
        )
        self.maximum_clip_duration_seconds = self._read_maximum_clip_duration()
        self.proposal_sample_interval_seconds = self._read_proposal_sample_interval()
        self.proposal_minimum_confidence = self._read_proposal_minimum_confidence()
        self.dataset_storage_root = self._read_dataset_storage_root()
        self.developer_mode = self._read_developer_mode()
        self.database = DatasetDatabase(
            resolve_database_path(database_path)
        )
        self.taxonomy_version_id = (
            f"{self.taxonomy.taxonomy_id}:v{self.taxonomy.taxonomy_version}"
        )
        self.database.register_taxonomy_version(
            version_id=self.taxonomy_version_id,
            taxonomy_id=self.taxonomy.taxonomy_id,
            version_name=f"v{self.taxonomy.taxonomy_version}",
            schema_version=self.taxonomy.schema_version,
            taxonomy_json=self.taxonomy.taxonomy_snapshot(),
        )
        previous_taxonomy_version_id = (
            f"{self.taxonomy.taxonomy_id}:v{self.taxonomy.taxonomy_version - 1}"
        )
        if self.database.get_taxonomy_version(previous_taxonomy_version_id):
            self.database.migrate_annotation_datasets(
                previous_taxonomy_version_id,
                self.taxonomy_version_id,
            )
        self.annotations = AnnotationService(self.database, self.taxonomy, self.media)
        self.suggestions = ModelSuggestionService(self.database)
        self.clip_exporter = ClipWebMExportService(self.database, self.media)
        self.training_exporter = TrainingDatasetService(
            self.database, self.taxonomy, self.media
        )
        self.thumbnail_directory = create_temporary_directory("thumbnails")
        self._source_metadata: dict[str, dict] = {}
        self._thumbnail_pool = QThreadPool(self)
        self._thumbnail_pool.setMaxThreadCount(1)
        self._thumbnail_workers: dict[tuple[str, int], FunctionWorker] = {}
        self._media_pool = QThreadPool(self)
        self._media_pool.setMaxThreadCount(1)
        self._import_worker: FunctionWorker | None = None
        self._inference_pool = QThreadPool(self)
        self._inference_pool.setMaxThreadCount(1)
        self._inference_worker: FunctionWorker | None = None
        self._proposal_worker: FunctionWorker | None = None
        self._proposal_cancel_event: threading.Event | None = None
        self._proposal_request: dict | None = None
        self._action_group_candidates: dict[str, tuple[str, ...]] | None = None
        self._export_pool = QThreadPool(self)
        self._export_pool.setMaxThreadCount(1)
        self._action_pool = QThreadPool(self)
        self._action_pool.setMaxThreadCount(1)
        self._export_worker: FunctionWorker | None = None
        self._training_export_worker: FunctionWorker | None = None
        self._dataset_export_results_dialog: QMessageBox | None = None
        self._action_collection_worker: FunctionWorker | None = None
        self._action_collection_pending: set[str] = set()
        self._action_status_worker: FunctionWorker | None = None
        self._action_training_worker: FunctionWorker | None = None
        self._action_training_cancel_event: threading.Event | None = None
        self._action_training_audit_source: str | None = None
        self._inspection_pool = QThreadPool(self)
        self._inspection_pool.setMaxThreadCount(1)
        self._dataset_inspection_workers: dict[str, FunctionWorker] = {}
        self._dataset_inspection_reports: dict[str, PoolSummary] = {}
        self._dataset_inspection_widgets: dict[str, dict[str, Any]] = {}
        self._dataset_inspection_selection: dict[str, tuple[str | None, str | None]] = {}
        self._yolo_model_status_widgets: dict[str, QLabel | QPushButton] = {}
        self._yolo_training_dataset_worker: FunctionWorker | None = None
        self._legacy_action_dataset_worker: FunctionWorker | None = None
        self._legacy_action_dataset_report: LegacyActionDatasetReport | None = None
        self._legacy_action_dataset_widgets: dict[str, Any] = {}
        self._legacy_action_reviews: dict[str, dict[str, Any]] = {}
        self._legacy_action_review_store_ready = False
        self._legacy_action_selected_sample_path: str | None = None
        self._legacy_action_selected_row = -1
        self._legacy_action_review_original: dict[str, Any] | None = None
        self._legacy_action_review_dirty = False
        self._export_results_dialog: QMessageBox | None = None
        self._legacy_action_selection_guard = False
        self._legacy_action_filter_indices: dict[str, int] = {}
        self._developer_page_disposal_pending = False
        self._shutdown_requested = False
        self._shutdown_complete = False
        self._clean_startup_pending = True
        self._build_ui()
        self._load_annotation_datasets()

    def _read_maximum_clip_duration(self) -> int:
        try:
            value = int(self.settings.value("maximum_clip_duration_seconds", 14))
        except (TypeError, ValueError):
            return 14
        return value if 8 <= value <= 14 else 14

    def _read_proposal_sample_interval(self) -> float:
        try:
            value = float(self.settings.value("proposal_sample_interval_seconds", 1.0))
        except (TypeError, ValueError):
            return 1.0
        return value if value in (0.5, 1.0, 1.5, 2.0) else 1.0

    def _read_proposal_minimum_confidence(self) -> float:
        try:
            value = float(self.settings.value("proposal_minimum_confidence", 0.25))
        except (TypeError, ValueError):
            return 0.25
        return value if value in (0.25, 0.35, 0.5, 0.65) else 0.25

    def _read_developer_mode(self) -> bool:
        value = self.settings.value("developer_mode", False)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def _read_dataset_storage_root(self) -> str:
        value = self.settings.value("dataset_storage_root")
        if not value:
            return str(self.config.dataset_root)
        if not isinstance(value, str):
            raise ValueError("Saved dataset_storage_root must be a path string.")
        candidate = value.strip()
        if not candidate:
            raise ValueError("Saved dataset_storage_root must not be empty.")
        if not is_project_local_path(candidate):
            raise ValueError(
                f"Saved dataset storage root must remain inside the Clip Labeler project: {candidate}"
            )
        return candidate

    def _apply_dataset_storage_root(self, value: str) -> tuple[str, str | None]:
        candidate = value.strip()
        if not candidate:
            return candidate, "Dataset storage root must not be empty."
        try:
            resolved_candidate = resolve_dataset_storage_root(candidate)
            if not is_project_local_path(resolved_candidate):
                raise ValueError(
                    f"Dataset storage root must remain inside the Clip Labeler project: {resolved_candidate}"
                )
            metadata = validate_dataset_storage_root(candidate, create_if_missing=True)
        except (FileNotFoundError, NotADirectoryError, PermissionError, OSError, ValueError) as exc:
            return candidate, str(exc)
        root = str(metadata["root"])
        self.settings.setValue("dataset_storage_root", root)
        self.settings.sync()
        if self.settings.status() != QSettings.NoError:
            return candidate, "Could not persist the dataset storage root setting."
        self.dataset_storage_root = root
        return root, None

    def _browse_dataset_storage_root(self) -> None:
        current = self.dataset_storage_root or str(default_dataset_storage_root())
        path = QFileDialog.getExistingDirectory(self, "Choose dataset storage root", current)
        if path:
            self.dataset_storage_root_field.setText(path)
            self._dataset_storage_root_changed()

    def _dataset_storage_root_changed(self) -> None:
        value = self.dataset_storage_root_field.text()
        _, error = self._apply_dataset_storage_root(value)
        if error:
            self.dataset_storage_root_status.setText(
                f"Root unavailable; active root remains {self.dataset_storage_root}: {error}"
            )
            self.dataset_storage_root_status.setStyleSheet("color: #ffb3b3;")
            return
        self._show_dataset_storage_status()
        self._refresh_legacy_dataset_indicators()

    def _show_dataset_storage_status(self) -> None:
        try:
            metadata = validate_dataset_storage_root(self.dataset_storage_root)
        except (FileNotFoundError, NotADirectoryError, PermissionError, OSError, ValueError) as exc:
            self.dataset_storage_root_status.setText(
                f"Dataset storage root: {self.dataset_storage_root} | {exc}"
            )
            self.dataset_storage_root_status.setStyleSheet("color: #ffb3b3;")
            return
        self.dataset_storage_root_status.setText(
            f"Dataset storage root: {metadata['root']} | "
            f"free: {self._format_bytes(metadata['free_bytes'])}"
        )
        self.dataset_storage_root_status.setStyleSheet("color: #aef2c1;")

    @staticmethod
    def _format_bytes(free_bytes: int) -> str:
        units = ["B", "KB", "MB", "GB", "TB"]
        value = float(free_bytes)
        index = 0
        while value >= 1024 and index < len(units) - 1:
            value /= 1024.0
            index += 1
        return f"{value:.1f} {units[index]}"

    def _build_ui(self) -> None:
        root = QWidget(self)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(4, 4, 4, 4)
        root_layout.setSpacing(4)
        header = QWidget()
        header.setObjectName("workspaceHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(8, 3, 8, 3)
        brand = QHBoxLayout()
        brand.setSpacing(8)
        title = QLabel("Clip Labeler")
        title.setObjectName("brand")
        context = QLabel("Annotation Dataset")
        context.setObjectName("datasetContext")
        brand.addWidget(title)
        brand.addWidget(context)
        header_layout.addLayout(brand)
        header_layout.addStretch(1)
        self.annotation_dataset_combo = QComboBox()
        self.annotation_dataset_combo.setObjectName("activeAnnotationDataset")
        self.annotation_dataset_combo.setAccessibleName("Active Annotation Dataset")
        self.annotation_dataset_combo.setMinimumWidth(180)
        self.annotation_dataset_combo.currentIndexChanged.connect(
            self._annotation_dataset_changed
        )
        header_layout.addWidget(self.annotation_dataset_combo, 2)
        new_dataset_button = QPushButton("New Dataset")
        new_dataset_button.setObjectName("newDatasetButton")
        new_dataset_button.clicked.connect(self._create_annotation_dataset)
        header_layout.addWidget(new_dataset_button)
        self.export_clip_button = QPushButton("Export Selected Clip")
        self.export_clip_button.setObjectName("normalClipExportButton")
        self.export_clip_button.clicked.connect(self._export_clip)
        header_layout.addWidget(self.export_clip_button)
        self.return_to_workspace_button = QPushButton("Clip workspace")
        self.return_to_workspace_button.setObjectName("returnToWorkspaceButton")
        self.return_to_workspace_button.clicked.connect(
            lambda: self._show_page("workspace")
        )
        self.return_to_workspace_button.hide()
        header_layout.addWidget(self.return_to_workspace_button)

        self.tools_menu = QMenu(self)
        self.tools_menu.addAction("Settings", lambda: self._show_page("settings"))
        self.developer_action = self.tools_menu.addAction(
            "Developer",
            lambda: self._show_page("developer"),
        )
        self.developer_action.setVisible(self.developer_mode)
        self.tools_button = QPushButton("More tools")
        self.tools_button.setObjectName("moreToolsButton")
        self.tools_button.setMenu(self.tools_menu)
        header_layout.addWidget(self.tools_button)
        root_layout.addWidget(header)

        self.page_stack = QStackedWidget()
        self.page_stack.setObjectName("applicationPages")
        self.workspace = VideoWorkspace(
            self.taxonomy,
            self._thumbnail_for_clip,
            maximum_clip_duration_ms=self.maximum_clip_duration_seconds * 1000,
            parent=self,
        )
        self.workspace.setObjectName("clipWorkspace")
        self.workspace.source_combo.setMinimumWidth(120)
        self.source_combo = self.workspace.source_combo
        self.workspace.sourceSelected.connect(self._source_selected)
        self.workspace.importRequested.connect(self._import_video)
        self.workspace.generateProposalsRequested.connect(
            self._generate_ai_proposals
        )
        self.workspace.cancelProposalsRequested.connect(
            self._cancel_ai_proposals
        )
        self.workspace.clipSelected.connect(self._workspace_clip_selected)
        self.workspace.createProposalRequested.connect(self._create_manual_proposal)
        self.workspace.adjustRequested.connect(self._adjust_workspace_clip)
        self.workspace.workflowStatusRequested.connect(self._set_clip_workflow_status)
        self.workspace.annotationSaveRequested.connect(self._save_workspace_annotation)
        self.workspace.annotationReviewRequested.connect(self._review_workspace_annotation)
        self.workspace.thumbnailRequested.connect(self._queue_thumbnail)
        self.workspace.batchExportRequested.connect(self._export_selected_clips)
        self.workspace.mediaError.connect(
            lambda message: self.statusBar().showMessage(f"Media: {message}", 12000)
        )
        video_page = QWidget()
        video_page.setObjectName("clipWorkspacePage")
        video_layout = QVBoxLayout(video_page)
        video_layout.setContentsMargins(0, 0, 0, 0)
        video_layout.addWidget(self.workspace, 1)
        self.page_stack.addWidget(video_page)
        self._page_by_name = {
            "workspace": video_page,
            "settings": None,
            "developer": None,
        }
        self.developer_page = None
        self.developer_tabs = None
        self._legacy_dataset_status_labels: dict[str, QLabel] = {}
        self._suggestion_widgets: dict[str, dict[str, Any]] = {}
        self.export_training_button = None
        self.training_dataset_combo = None
        self.suggestion_combo = None
        self.suggestion_details = None
        self.corrected_label = None
        self.corrected_bbox = None
        self.infer_button = None
        self.infer_position_button = None
        self.action_data_refresh_button = None
        self.action_training_status = None
        self.action_train_epochs = None
        self.action_train_button = None
        self.action_cancel_button = None
        self.action_candidate_combo = None
        self.action_candidate_details = None
        self.action_activate_button = None
        self.action_restore_button = None

        settings_page = QWidget()
        settings_layout = QVBoxLayout(settings_page)
        settings_layout.setContentsMargins(26, 24, 26, 24)
        settings_title = QLabel("Settings")
        settings_title.setObjectName("pageTitle")
        settings_layout.addWidget(settings_title)
        clip_settings = QGroupBox("Clip capture")
        clip_settings_form = QFormLayout(clip_settings)
        self.maximum_duration_combo = QComboBox()
        for seconds in range(8, 15):
            self.maximum_duration_combo.addItem(f"{seconds} seconds", seconds)
        self.maximum_duration_combo.setCurrentIndex(
            self.maximum_duration_combo.findData(self.maximum_clip_duration_seconds)
        )
        self.maximum_duration_combo.currentIndexChanged.connect(
            self._maximum_clip_duration_changed
        )
        clip_settings_form.addRow("Maximum clip duration", self.maximum_duration_combo)
        self.proposal_sample_interval_combo = QComboBox()
        for seconds in (0.5, 1.0, 1.5, 2.0):
            self.proposal_sample_interval_combo.addItem(f"{seconds:g} seconds", seconds)
        self.proposal_sample_interval_combo.setCurrentIndex(
            self.proposal_sample_interval_combo.findData(
                self.proposal_sample_interval_seconds
            )
        )
        self.proposal_sample_interval_combo.currentIndexChanged.connect(
            self._proposal_sample_interval_changed
        )
        clip_settings_form.addRow(
            "AI proposal sample interval", self.proposal_sample_interval_combo
        )
        self.proposal_confidence_combo = QComboBox()
        for confidence in (0.25, 0.35, 0.5, 0.65):
            self.proposal_confidence_combo.addItem(
                f"{confidence:.2f}", confidence
            )
        self.proposal_confidence_combo.setCurrentIndex(
            self.proposal_confidence_combo.findData(
                self.proposal_minimum_confidence
            )
        )
        self.proposal_confidence_combo.currentIndexChanged.connect(
            self._proposal_confidence_changed
        )
        clip_settings_form.addRow(
            "Minimum YOLO confidence", self.proposal_confidence_combo
        )
        self.dataset_storage_root_field = QLineEdit(self.dataset_storage_root)
        self.dataset_storage_root_field.editingFinished.connect(
            self._dataset_storage_root_changed
        )
        self.dataset_storage_root_status = QLabel()
        dataset_root_row = QWidget()
        dataset_root_layout = QHBoxLayout(dataset_root_row)
        dataset_root_layout.setContentsMargins(0, 0, 0, 0)
        dataset_root_layout.addWidget(self.dataset_storage_root_field, 1)
        browse_button = QPushButton("Browse")
        browse_button.clicked.connect(self._browse_dataset_storage_root)
        dataset_root_layout.addWidget(browse_button)
        clip_settings_form.addRow("Dataset storage root", dataset_root_row)
        clip_settings_form.addRow("", self.dataset_storage_root_status)
        self.developer_mode_checkbox = QCheckBox("Enable Developer Mode")
        self.developer_mode_checkbox.setChecked(self.developer_mode)
        self.developer_mode_checkbox.toggled.connect(self._developer_mode_changed)
        clip_settings_form.addRow("Developer tools", self.developer_mode_checkbox)
        settings_layout.addWidget(clip_settings)
        settings_layout.addWidget(
            QLabel(
                f"Database: {self.database.db_path}\n"
                f"Media tools: {self.media.ffmpeg_path}\n"
                f"Thumbnails: {self.thumbnail_directory}\n"
                f"Dataset root: {self.dataset_storage_root}\n\n"
                "Original source videos are read-only. Clip revisions, annotations, and "
                "review state are stored separately."
            )
        )
        self._show_dataset_storage_status()
        settings_layout.addStretch(1)
        self.page_stack.addWidget(settings_page)
        self._page_by_name["settings"] = settings_page

        root_layout.addWidget(self.page_stack, 1)
        self.setCentralWidget(root)
        self.setStyleSheet(WORKSPACE_STYLESHEET + """
            QWidget#workspaceHeader { background: #10161f; border: 1px solid #253142; border-radius: 6px; }
            QLabel#brand { color: #eef4fc; font-size: 14pt; font-weight: 800; }
            QLabel#datasetContext { color: #9eafc4; font-size: 9pt; }
            QLabel#pageTitle { color: #eef4fc; font-size: 18pt; font-weight: 700; }
            QTabWidget#developerTabs::pane { background: #151c27; border: 1px solid #35445a; }
            QTabWidget#developerTabs QTabBar::tab { background: #202a38; color: #c4cfdd; padding: 8px 18px; min-width: 120px; }
            QTabWidget#developerTabs QTabBar::tab:selected { background: #315783; color: #ffffff; font-weight: 700; }
            QTabWidget#developerTabs QTabBar::tab:!selected:hover { background: #2b394c; color: #f0f5fc; }
            QTabWidget#developerSectionTabs::pane { border-color: #2d3b4f; }
            QTabWidget#developerSectionTabs QTabBar::tab { padding: 6px 12px; min-width: 88px; }
            QPushButton:focus, QComboBox:focus, QLineEdit:focus, QSpinBox:focus,
            QListWidget:focus, QTabBar::tab:focus {
                border: 1px solid #9cc9ff;
            }
            QLabel#developerSectionHint { color: #9eafc4; }
            QGroupBox#legacyActionAuditDetails, QGroupBox#legacyActionSampleDetails,
            QGroupBox#action_group_classifierSampleDiagnostics, QGroupBox#yolo_action_eventSampleDiagnostics,
            QGroupBox#actionSuggestionDiagnostics, QGroupBox#yoloSuggestionDiagnostics {
                background: #171f2b; border-color: #3b4b60;
            }
        """)
        self.setWindowTitle("Clip Labeler")
        self.setMinimumSize(960, 600)
        self.resize(1366, 768)
        self._show_page("workspace")
        self.statusBar().showMessage(
            "Clip workspace ready. Existing clips may not have recorded review history."
        )

    def _show_page(self, page_name: str) -> None:
        if page_name == "developer":
            if not self.developer_mode:
                return
            page = self._ensure_developer_page()
            if page is None:
                return
        else:
            page = self._page_by_name.get(page_name)
            if page is None:
                page = self._page_by_name["workspace"]
        if page is not self._page_by_name["workspace"]:
            self.workspace.preview.pause()
        self.page_stack.setCurrentWidget(page)
        self.return_to_workspace_button.setVisible(
            page is not self._page_by_name["workspace"]
        )

    def _ensure_developer_page(self) -> QWidget | None:
        if not self.developer_mode:
            return None
        if self.developer_page is not None:
            self._developer_page_disposal_pending = False
            if self.page_stack.indexOf(self.developer_page) < 0:
                self.page_stack.addWidget(self.developer_page)
            self._page_by_name["developer"] = self.developer_page
            self._refresh_legacy_dataset_indicators()
            return self.developer_page
        page = QWidget()
        page.setObjectName("developerPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 8, 10, 8)
        title = QLabel("Developer Mode")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        tabs = QTabWidget()
        tabs.setObjectName("developerTabs")
        tabs.setDocumentMode(True)
        tabs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._legacy_dataset_status_labels = {}
        self._suggestion_widgets = {}
        tabs.addTab(
            self._build_dataset_workspace("action_group_classifier"),
            "CNN Dataset",
        )
        tabs.addTab(
            self._build_dataset_workspace("yolo_action_event"),
            "YOLO Dataset",
        )
        layout.addWidget(tabs, 1)
        self.developer_tabs = tabs
        self.developer_page = page
        self._page_by_name["developer"] = page
        self.page_stack.addWidget(page)
        self._refresh_legacy_dataset_indicators()
        self._refresh_suggestions()
        return page

    def _build_dataset_workspace(self, modality: str) -> QWidget:
        page = QWidget()
        workspace_name = (
            "cnnDatasetWorkspace"
            if modality == "action_group_classifier"
            else "yoloDatasetWorkspace"
        )
        page.setObjectName(workspace_name)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        sections = QTabWidget()
        sections.setObjectName("developerSectionTabs")
        sections.setDocumentMode(True)
        sections.setAccessibleName(
            "CNN Dataset sections"
            if modality == "action_group_classifier"
            else "YOLO Dataset sections"
        )
        inspector_details = {
            "action_group_classifier": (
                "CNN Action Group Dataset Inspector",
                "Inspect managed Action Group samples and historical training data.",
            ),
            "yolo_action_event": (
                "YOLO Action Event Dataset Inspector",
                "Inspect managed frame images, stored boxes, and dataset versions.",
            ),
        }
        title, description = inspector_details[modality]
        inspector = self._build_dataset_inspector_tab(
            modality, title, description
        )
        inspector.setToolTip(
            "Read-only dataset inspection. Samples and finalized versions are not edited here."
        )
        sections.addTab(inspector, "Managed samples")
        if modality == "action_group_classifier":
            sections.addTab(
                self._build_legacy_action_dataset_browser(),
                "Legacy samples",
            )
            sections.addTab(
                self._build_suggestion_tab(
                    "action",
                    "CNN Action Group Suggestions",
                    "Review Action Group crop suggestions.",
                ),
                "Suggestions",
            )
            sections.addTab(
                self._build_action_training_tab(),
                "Training & models",
            )
        else:
            detection_section = QWidget()
            detection_layout = QVBoxLayout(detection_section)
            detection_layout.setContentsMargins(4, 4, 4, 4)
            detection_layout.setSpacing(8)
            detection_layout.addWidget(
                self._build_yolo_model_management_panel()
            )
            detection_layout.addWidget(
                self._build_suggestion_tab(
                    "yolo",
                    "YOLO Detection Suggestions",
                    "Generate or review detections for the selected Workspace Clip.",
                ),
                1,
            )
            sections.addTab(detection_section, "Detection review")
            export_section = QWidget()
            export_layout = QVBoxLayout(export_section)
            export_layout.setContentsMargins(4, 4, 4, 4)
            export_layout.setSpacing(8)
            export_layout.addWidget(self._build_yolo_tools_tab())
            legacy_group = QGroupBox("Legacy YOLO data · informational only")
            legacy_layout = QVBoxLayout(legacy_group)
            legacy_label = QLabel(
                "Legacy YOLO data status unavailable. This folder is separate from "
                "the managed pool and is not used by managed export."
            )
            legacy_label.setObjectName("legacyYoloDatasetStatus")
            legacy_label.setWordWrap(True)
            legacy_layout.addWidget(legacy_label)
            export_layout.addWidget(legacy_group)
            export_layout.addStretch(1)
            self._legacy_dataset_status_labels["yolo_data"] = legacy_label
            sections.addTab(export_section, "Dataset export")
        layout.addWidget(sections, 1)
        return page

    def _build_legacy_action_dataset_browser(self) -> QWidget:
        group = QGroupBox("Legacy CNN Action data")
        group.setObjectName("legacyActionDatasetBrowser")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(10, 12, 10, 8)
        layout.setSpacing(6)
        explanation = QLabel(
            "Read-only ImageFolder · Train/Validation splits preserved"
        )
        explanation.setWordWrap(True)
        explanation.setToolTip(
            "This historical dataset remains separate from the managed pool. "
            "Inspection and review never edit or copy its images or labels. "
            "Source-video provenance is unavailable."
        )
        layout.addWidget(explanation)

        dataset_status = QLabel("Not checked")
        dataset_status.setObjectName("legacyActionDatasetStatus")
        dataset_status.setWordWrap(True)
        layout.addWidget(dataset_status)
        self._legacy_dataset_status_labels["action_classifier_data"] = (
            dataset_status
        )

        toolbar = QHBoxLayout()
        refresh_button = QPushButton("Scan")
        refresh_button.setObjectName("inspectLegacyActionDatasetButton")
        refresh_button.setToolTip("Validate images, class mapping, and split integrity.")
        refresh_button.clicked.connect(self._refresh_legacy_action_dataset)
        toolbar.addWidget(refresh_button)
        inspection_status = QLabel("Not scanned")
        inspection_status.setObjectName("legacyActionDatasetInspectionStatus")
        inspection_status.setToolTip("Detailed audit findings appear below.")
        toolbar.addWidget(inspection_status, 1)
        layout.addLayout(toolbar)

        summary = QLabel("Scan to browse samples")
        summary.setObjectName("legacyActionDatasetSummary")
        summary.setWordWrap(True)
        summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        audit_details = QGroupBox("Audit summary")
        audit_details.setObjectName("legacyActionAuditDetails")
        audit_details.setCheckable(True)
        audit_details.setChecked(False)
        audit_details_layout = QVBoxLayout(audit_details)
        audit_details_layout.setContentsMargins(8, 8, 8, 6)
        audit_details_layout.addWidget(summary)
        layout.addWidget(audit_details)

        filters = QHBoxLayout()
        filters.setSpacing(5)
        split_filter = QComboBox()
        split_filter.setObjectName("legacyActionDatasetSplitFilter")
        split_filter.addItem("All splits", None)
        split_filter.addItem("Train", "train")
        split_filter.addItem("Validation", "val")
        split_filter.currentIndexChanged.connect(
            self._filter_legacy_action_samples
        )
        filters.addWidget(split_filter)
        class_filter = QComboBox()
        class_filter.setObjectName("legacyActionDatasetClassFilter")
        class_filter.addItem("All classes", None)
        for label in ACTION_CLASSES:
            class_filter.addItem(label, label)
        class_filter.currentIndexChanged.connect(
            self._filter_legacy_action_samples
        )
        filters.addWidget(class_filter, 1)
        finding_filter = QComboBox()
        finding_filter.setObjectName("legacyActionDatasetFindingFilter")
        finding_filter.addItem("All findings", None)
        finding_filter.addItem("Any finding", "any")
        for priority in ("critical", "high", "medium", "low"):
            finding_filter.addItem(f"{priority.title()} priority", priority)
        finding_filter.currentIndexChanged.connect(
            self._filter_legacy_action_samples
        )
        layout.addLayout(filters)

        diagnostic_filters = QHBoxLayout()
        diagnostic_filters.setSpacing(5)
        diagnostic_filters.addWidget(finding_filter, 1)
        review_filter = QComboBox()
        review_filter.setObjectName("legacyActionDatasetReviewFilter")
        review_filter.addItem("All review states", None)
        review_filter.addItem("Unreviewed", "unreviewed")
        review_filter.addItem("Stale review", "stale")
        for value, label in (
            ("needs_review", "Needs review"),
            ("label_correct", "Label appears correct"),
            ("label_incorrect", "Label appears incorrect"),
            ("ambiguous", "Ambiguous / insufficient evidence"),
            ("unusable_image", "Unusable image"),
        ):
            review_filter.addItem(label, value)
        review_filter.currentIndexChanged.connect(
            self._filter_legacy_action_samples
        )
        diagnostic_filters.addWidget(review_filter, 1)
        layout.addLayout(diagnostic_filters)

        sample_list = QListWidget()
        sample_list.setObjectName("legacyActionDatasetSamples")
        sample_list.setMinimumHeight(72)
        sample_list.setMaximumHeight(125)
        sample_list.setToolTip("Filter by split, class, audit findings, or review state.")
        sample_list.currentRowChanged.connect(
            self._select_legacy_action_sample
        )
        layout.addWidget(sample_list)
        preview = QLabel("Select a legacy sample to preview its image.")
        preview.setObjectName("legacyActionDatasetPreview")
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.setMinimumHeight(115)
        preview.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
        )
        layout.addWidget(preview)
        details = QLabel("Sample path, split, label, and validation will appear here.")
        details.setObjectName("legacyActionDatasetDetails")
        details.setWordWrap(True)
        details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        sample_details = QGroupBox("Sample details")
        sample_details.setObjectName("legacyActionSampleDetails")
        sample_details.setCheckable(True)
        sample_details.setChecked(False)
        sample_details_layout = QVBoxLayout(sample_details)
        sample_details_layout.setContentsMargins(8, 8, 8, 6)
        sample_details_layout.addWidget(details)
        layout.addWidget(sample_details)

        review_status = QLabel(
            "Review decisions are stored separately from source images and labels."
        )
        review_status.setObjectName("legacyActionDatasetReviewStatus")
        review_status.setWordWrap(True)
        layout.addWidget(review_status)
        review_controls = QVBoxLayout()
        review_controls.setSpacing(5)
        review_input_row = QHBoxLayout()
        review_decision = QComboBox()
        review_decision.setObjectName("legacyActionDatasetReviewDecision")
        review_decision.addItem("Select a review decision", None)
        for value, label in (
            ("needs_review", "Needs review"),
            ("label_correct", "Label appears correct"),
            ("label_incorrect", "Label appears incorrect"),
            ("ambiguous", "Ambiguous / insufficient visual evidence"),
            ("unusable_image", "Unusable image"),
        ):
            review_decision.addItem(label, value)
        review_decision.currentIndexChanged.connect(
            self._legacy_action_review_input_changed
        )
        review_input_row.addWidget(review_decision, 1)
        review_note = QLineEdit()
        review_note.setObjectName("legacyActionDatasetReviewNote")
        review_note.setPlaceholderText("Optional review note")
        review_note.setToolTip("Optional note saved with the separate review record.")
        review_note.textChanged.connect(self._legacy_action_review_input_changed)
        review_input_row.addWidget(review_note, 1)
        review_controls.addLayout(review_input_row)
        save_review = QPushButton("Save review decision")
        save_review.setObjectName("saveLegacyActionDatasetReview")
        save_review.setToolTip(
            "Append a review record without changing the source image or label."
        )
        save_review.setEnabled(False)
        save_review.clicked.connect(self._save_legacy_action_review)
        review_controls.addWidget(save_review)
        layout.addLayout(review_controls)

        self._legacy_action_dataset_widgets = {
            "refresh": refresh_button,
            "status": inspection_status,
            "summary": summary,
            "audit_details": audit_details,
            "sample_details": sample_details,
            "split_filter": split_filter,
            "class_filter": class_filter,
            "finding_filter": finding_filter,
            "review_filter": review_filter,
            "samples": sample_list,
            "preview": preview,
            "details": details,
            "review_status": review_status,
            "review_decision": review_decision,
            "review_note": review_note,
            "save_review": save_review,
        }
        self._legacy_action_filter_indices = {
            key: widgets.currentIndex()
            for key, widgets in (
                ("split_filter", split_filter),
                ("class_filter", class_filter),
                ("finding_filter", finding_filter),
                ("review_filter", review_filter),
            )
        }
        return group

    def _refresh_legacy_dataset_indicators(self) -> None:
        if not self._legacy_dataset_status_labels:
            return
        root = resolve_dataset_storage_root(self.dataset_storage_root)
        try:
            root_metadata = root.lstat()
            if stat.S_ISLNK(root_metadata.st_mode) or not stat.S_ISDIR(
                root_metadata.st_mode
            ):
                raise NotADirectoryError(
                    f"Configured dataset root is not a safe directory: {root}"
                )
            with os.scandir(root):
                pass
        except FileNotFoundError:
            message = (
                f"Unavailable: configured dataset root does not exist: {root}"
            )
            for label in self._legacy_dataset_status_labels.values():
                label.setText("Dataset root unavailable")
                label.setToolTip(message)
            return
        except OSError as error:
            message = f"Unavailable: cannot read configured dataset root {root}: {error}"
            for label in self._legacy_dataset_status_labels.values():
                label.setText("Dataset root unreadable")
                label.setToolTip(message)
            return

        labels = {
            "yolo_data": "Legacy YOLO data",
            "action_classifier_data": "Legacy CNN Action data",
        }
        for folder, display_name in labels.items():
            path = root / folder
            label = self._legacy_dataset_status_labels[folder]
            try:
                metadata = path.lstat()
            except FileNotFoundError:
                label.setText(f"{display_name} not detected at {path}.")
                label.setToolTip(
                    f"{display_name} is optional and is not included in the managed pool."
                )
                continue
            except OSError as error:
                label.setText(f"{display_name} status unavailable")
                label.setToolTip(f"Path: {path}\nRead error: {error}")
                continue
            if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
                label.setText(
                    f"{display_name} path is unsafe"
                )
                label.setToolTip(f"Path is not a safe regular directory: {path}")
                continue
            label.setText(
                f"{display_name}: available · read-only · informational only"
            )
            label.setToolTip(
                f"{display_name} detected at {path}. Informational only; it is "
                "separate from the managed pool and does not establish current "
                "training eligibility."
            )

    def _refresh_legacy_action_dataset(self) -> None:
        widgets = self._legacy_action_dataset_widgets
        if not widgets or self._legacy_action_dataset_worker is not None:
            return
        if self._legacy_action_review_dirty and not self._confirm_legacy_review_change():
            return
        dataset_root = (
            resolve_dataset_storage_root(self.dataset_storage_root)
            / "action_classifier_data"
        )
        widgets["refresh"].setEnabled(False)
        widgets["status"].setText("Scanning…")
        widgets["status"].setToolTip(f"Read-only scan in progress: {dataset_root}")
        widgets["summary"].setText("Image integrity and class mapping are being checked.")
        widgets["summary"].setToolTip(str(dataset_root))
        widgets["samples"].clear()
        widgets["preview"].setPixmap(QPixmap())
        widgets["preview"].setText("Inspection in progress.")
        widgets["details"].setText("No sample selected.")
        self._legacy_action_selected_sample_path = None
        self._legacy_action_selected_row = -1
        self._legacy_action_review_dirty = False
        self._legacy_action_review_original = None
        with QSignalBlocker(widgets["review_decision"]), QSignalBlocker(
            widgets["review_note"]
        ):
            widgets["review_decision"].setCurrentIndex(0)
            widgets["review_note"].clear()
        widgets["save_review"].setEnabled(False)
        worker = FunctionWorker(
            lambda: LegacyActionDatasetAdapter(dataset_root).inspect(),
            task_context=("legacy_action_dataset",),
        )
        worker.signals.completed.connect(
            self._legacy_action_dataset_inspection_completed
        )
        worker.signals.failed.connect(self._legacy_action_dataset_inspection_failed)
        self._legacy_action_dataset_worker = worker
        self._inspection_pool.start(worker)

    def _legacy_action_dataset_inspection_completed(
        self, report: LegacyActionDatasetReport
    ) -> None:
        self._legacy_action_dataset_worker = None
        if self._shutdown_requested:
            self._schedule_developer_page_disposal()
            return
        widgets = self._legacy_action_dataset_widgets
        if not widgets:
            self._schedule_developer_page_disposal()
            return
        self._legacy_action_dataset_report = report
        self._legacy_action_selected_sample_path = None
        self._legacy_action_selected_row = -1
        self._legacy_action_review_dirty = False
        try:
            self._legacy_action_reviews = (
                self.database.latest_legacy_action_sample_reviews(
                    str(report.root.resolve())
                )
            )
            self._legacy_action_review_store_ready = True
        except sqlite3.Error as error:
            logger.exception("Could not load legacy Action review decisions.")
            self._legacy_action_reviews = {}
            self._legacy_action_review_store_ready = False
            widgets["review_status"].setText(
                f"Review records could not be loaded: {error}"
            )
        widgets["refresh"].setEnabled(True)
        state = (
            "Training checks eligible"
            if report.training_ready
            else "Review required"
        )
        status_detail = (
            f"{state}. {report.usable_count} training-usable of "
            f"{report.sample_count} discovered image(s); "
            f"class map: {report.class_map_status}."
        )
        widgets["status"].setText(
            f"{state} · {report.usable_count}/{report.sample_count} usable"
        )
        widgets["status"].setToolTip(status_detail)
        train_count = sum(report.class_counts["train"].values())
        validation_count = sum(report.class_counts["val"].values())
        summary_lines = [
            f"Read-only root: {report.root}",
            (
                f"Preserved splits: {train_count} usable train / "
                f"{validation_count} usable validation"
            ),
            (
                "Exact duplicate groups: "
                f"{len(report.duplicate_groups)}; train/validation leakage groups: "
                f"{len(report.validation_leakage_groups)}"
            ),
            (
                f"Near-duplicate candidates: {len(report.near_duplicate_pairs)} "
                f"(cross-split: {sum(pair.across_splits for pair in report.near_duplicate_pairs)}); "
                "dHash candidates require visual review."
            ),
            "Class distribution (train / validation): "
            + "; ".join(
                f"{label}: {report.class_counts['train'][label]} / "
                f"{report.class_counts['val'][label]}"
                for label in ACTION_CLASSES
            ),
            "Source-video provenance: unavailable; no provenance is inferred.",
            (
                "Image-quality indicators (not semantic judgments): "
                + "; ".join(
                    f"{priority}: {sum(f.priority == priority for f in report.findings)}"
                    for priority in ("critical", "high", "medium", "low")
                )
            ),
            report.readiness["label_quality"],
            report.readiness["provenance_confidence"],
        ]
        if report.unknown_classes:
            summary_lines.append(
                "Unmapped folders: " + ", ".join(report.unknown_classes)
            )
        error_count = sum(
            issue.severity == "error" for issue in report.issues
        )
        warning_count = sum(
            issue.severity == "warning" for issue in report.issues
        )
        summary_lines.append(
            f"Validation findings: {error_count} error(s), {warning_count} warning(s)."
        )
        for issue in report.issues[:5]:
            summary_lines.append(
                f"- {issue.severity.upper()} {issue.code}: {issue.message}"
            )
        if len(report.issues) > 5:
            summary_lines.append(
                f"- {len(report.issues) - 5} additional finding(s); inspect individual samples."
            )
        audit_summary = "\n".join(summary_lines)
        widgets["summary"].setText(audit_summary)
        widgets["summary"].setToolTip(audit_summary)

        class_filter = widgets["class_filter"]
        selected_class = class_filter.currentData()
        with QSignalBlocker(class_filter):
            class_filter.clear()
            class_filter.addItem("All classes", None)
            for label in ACTION_CLASSES:
                class_filter.addItem(label, label)
            for label in report.unknown_classes:
                class_filter.addItem(f"{label} (unmapped)", label)
            index = class_filter.findData(selected_class)
            class_filter.setCurrentIndex(index if index >= 0 else 0)
        self._legacy_action_filter_indices = {
            key: widgets[key].currentIndex()
            for key in (
                "split_filter",
                "class_filter",
                "finding_filter",
                "review_filter",
            )
        }
        if self._legacy_action_review_store_ready:
            reviewed_count = 0
            for sample in report.samples:
                review = self._legacy_action_review_for_sample(sample)
                if review is not None and not review["stale"]:
                    reviewed_count += 1
            widgets["review_status"].setText(
                f"Loaded {reviewed_count} current human-review decision(s); "
                "decisions remain separate from source images and labels."
            )
        if widgets["save_review"] is not None:
            widgets["save_review"].setEnabled(False)
        self._filter_legacy_action_samples()
        self._schedule_developer_page_disposal()

    def _legacy_action_dataset_inspection_failed(self, failure: tuple) -> None:
        self._legacy_action_dataset_worker = None
        context, message = failure
        if context != ("legacy_action_dataset",):
            logger.error(
                "Legacy Action inspection failed with invalid context: %r",
                failure,
            )
            self._schedule_developer_page_disposal()
            return
        widgets = self._legacy_action_dataset_widgets
        if widgets:
            widgets["refresh"].setEnabled(True)
            widgets["status"].setText("Scan failed")
            widgets["status"].setToolTip(message)
            widgets["summary"].setText(
                "The legacy dataset could not be inspected; it was not treated as empty."
            )
            widgets["summary"].setToolTip(message)
            widgets["samples"].clear()
            widgets["preview"].setPixmap(QPixmap())
            widgets["preview"].setText("No preview is available.")
            widgets["details"].setText("No inspection result is available.")
            widgets["review_status"].setText(
                "No review record was changed; the legacy dataset inspection failed."
            )
            widgets["save_review"].setEnabled(False)
        self._legacy_action_dataset_report = None
        self._schedule_developer_page_disposal()

    def _filter_legacy_action_samples(self, *_args) -> None:
        report = self._legacy_action_dataset_report
        widgets = self._legacy_action_dataset_widgets
        if report is None or not widgets:
            return
        if self._legacy_action_review_dirty and not self._confirm_legacy_review_change():
            for key, index in self._legacy_action_filter_indices.items():
                with QSignalBlocker(widgets[key]):
                    widgets[key].setCurrentIndex(index)
            return
        self._legacy_action_filter_indices = {
            key: widgets[key].currentIndex()
            for key in (
                "split_filter",
                "class_filter",
                "finding_filter",
                "review_filter",
            )
        }
        selected_split = widgets["split_filter"].currentData()
        selected_class = widgets["class_filter"].currentData()
        selected_finding = widgets["finding_filter"].currentData()
        selected_review = widgets["review_filter"].currentData()
        sample_list = widgets["samples"]
        sample_list.clear()
        for sample_index, sample in enumerate(report.samples):
            if selected_split is not None and sample.split != selected_split:
                continue
            if selected_class is not None and sample.class_name != selected_class:
                continue
            if selected_finding == "any" and not sample.findings:
                continue
            if selected_finding in {"critical", "high", "medium", "low"} and not any(
                finding.priority == selected_finding
                for finding in sample.findings
            ):
                continue
            review = self._legacy_action_review_for_sample(sample)
            if selected_review == "unreviewed" and review is not None and not review["stale"]:
                continue
            if selected_review == "stale" and (
                review is None or not review["stale"]
            ):
                continue
            if selected_review not in {None, "unreviewed", "stale"} and (
                review is None
                or review["stale"]
                or review["decision"] != selected_review
            ):
                continue
            validation = "valid" if sample.usable else "invalid"
            review_label = (
                "unreviewed"
                if review is None
                else "stale review"
                if review["stale"]
                else review["decision"].replace("_", " ")
            )
            item_label = (
                f"{sample.relative_path} — {validation} — {sample.split} — "
                f"{len(sample.findings)} finding(s) — {review_label}"
            )
            sample_list.addItem(item_label)
            sample_list.item(sample_list.count() - 1).setData(
                Qt.ItemDataRole.UserRole, sample_index
            )
        if sample_list.count():
            sample_list.setCurrentRow(0)
        else:
            self._clear_selected_legacy_action_sample(
                "No samples match these filters."
            )

    def _select_legacy_action_sample(self, row: int) -> None:
        if self._legacy_action_selection_guard:
            return
        report = self._legacy_action_dataset_report
        widgets = self._legacy_action_dataset_widgets
        if report is None or not widgets:
            return
        sample_list = widgets["samples"]
        sample = None
        if row >= 0:
            sample_index = sample_list.item(row).data(Qt.ItemDataRole.UserRole)
            if not isinstance(sample_index, int) or not 0 <= sample_index < len(
                report.samples
            ):
                return
            sample = report.samples[sample_index]
        next_path = sample.relative_path if sample is not None else None
        if (
            self._legacy_action_review_dirty
            and next_path != self._legacy_action_selected_sample_path
            and not self._confirm_legacy_review_change()
        ):
            if self._legacy_action_selected_row >= 0:
                self._legacy_action_selection_guard = True
                sample_list.setCurrentRow(self._legacy_action_selected_row)
                self._legacy_action_selection_guard = False
            return
        self._legacy_action_selected_sample_path = next_path
        self._legacy_action_selected_row = row
        if sample is None:
            self._clear_selected_legacy_action_sample()
            return

        review = self._legacy_action_review_for_sample(sample)
        self._legacy_action_review_original = review if review and not review["stale"] else None
        decision = widgets["review_decision"]
        note = widgets["review_note"]
        with QSignalBlocker(decision), QSignalBlocker(note):
            decision_index = (
                decision.findData(self._legacy_action_review_original["decision"])
                if self._legacy_action_review_original
                else decision.findData(None)
            )
            decision.setCurrentIndex(max(0, decision_index))
            note.setText(
                self._legacy_action_review_original["note"]
                if self._legacy_action_review_original
                else ""
            )
        self._legacy_action_review_dirty = False
        if review is None:
            widgets["review_status"].setText(
                "No human-review decision is stored for this sample."
                if self._legacy_action_review_store_ready
                else "Review storage is unavailable; no decision can be saved."
            )
        elif review["stale"]:
            widgets["review_status"].setText(
                "A previous review is stale because the sample identity, label, or split changed."
            )
        else:
            widgets["review_status"].setText(
                f"Saved review: {review['decision'].replace('_', ' ')} "
                f"({review['created_at']})."
            )
        widgets["save_review"].setEnabled(
            self._legacy_action_review_store_ready
            and decision.currentData() is not None
        )

        sample_eligible = report.training_ready and sample.usable
        details = [
            f"Sample: {sample.relative_path}",
            f"Image file: {sample.image_path}",
            f"Split: {sample.split}",
            f"Folder label: {sample.class_name}",
            f"Canonical Action Group label: {sample.class_name if sample.class_id is not None else 'unmapped'}",
            f"Canonical class ID: {sample.class_id if sample.class_id is not None else 'unavailable'}",
            f"Image size: {self._format_bytes(sample.size_bytes) if sample.size_bytes is not None else 'unavailable'}",
            (
                f"Image dimensions: {sample.image_width}x{sample.image_height}"
                if sample.image_width is not None and sample.image_height is not None
                else "Image dimensions: unavailable"
            ),
            (
                f"Aspect ratio: {sample.aspect_ratio:.3f}"
                if sample.aspect_ratio is not None
                else "Aspect ratio: unavailable"
            ),
            f"SHA-256: {sample.sha256 or 'unavailable'}",
            f"Image validation: {'valid' if sample.sha256 is not None and not sample.issues else 'invalid'}",
            (
                f"Brightness / contrast: {sample.brightness_mean:.1f} / "
                f"{sample.contrast_stddev:.1f}"
                if sample.brightness_mean is not None
                and sample.contrast_stddev is not None
                else "Brightness / contrast: unavailable"
            ),
            (
                f"Laplacian variance (sharpness indicator): {sample.laplacian_variance:.1f}"
                if sample.laplacian_variance is not None
                else "Sharpness indicator: unavailable"
            ),
            (
                "Training eligibility: eligible"
                if sample_eligible
                else "Training eligibility: blocked until the legacy dataset passes validation"
            ),
            "Source video / annotation provenance: unavailable.",
            "Stored sample and assigned label are read-only; review decisions do not edit the dataset.",
        ]
        if sample.issues:
            details.append("Sample findings:")
            details.extend(
                f"- {issue.code}: {issue.message}" for issue in sample.issues
            )
        if sample.findings:
            details.append("Audit indicators (not semantic label judgments):")
            details.extend(
                f"- {finding.priority.upper()} {finding.code}: {finding.evidence}"
                for finding in sample.findings
            )
        widgets["details"].setText("\n".join(details))
        preview = widgets["preview"]
        pixmap = (
            QPixmap(str(sample.image_path))
            if sample.sha256 is not None
            else QPixmap()
        )
        if pixmap.isNull():
            preview.setPixmap(QPixmap())
            preview.setText("Preview unavailable; see validation findings.")
        else:
            preview.setText("")
            preview.setPixmap(
                pixmap.scaled(
                    preview.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def _legacy_action_review_for_sample(
        self, sample: LegacyActionSample
    ) -> dict[str, Any] | None:
        review = self._legacy_action_reviews.get(sample.relative_path)
        if review is None:
            return None
        result = dict(review)
        result["stale"] = any(
            result[key] != value
            for key, value in (
                ("image_sha256", sample.sha256),
                ("split", sample.split),
                ("class_name", sample.class_name),
                ("class_id", sample.class_id),
            )
        )
        return result

    def _legacy_action_review_input_changed(self, *_args) -> None:
        widgets = self._legacy_action_dataset_widgets
        if not widgets or self._legacy_action_selected_sample_path is None:
            return
        decision = widgets["review_decision"].currentData()
        original = self._legacy_action_review_original
        self._legacy_action_review_dirty = (
            decision is not None
            and (
                original is None
                or decision != original["decision"]
                or widgets["review_note"].text() != original["note"]
            )
        )
        if self._legacy_action_review_dirty:
            widgets["review_status"].setText(
                (
                    "Unsaved review decision; save it before changing samples or filters."
                    if self._legacy_action_review_store_ready
                    else "Review storage is unavailable; the selected decision cannot be saved."
                )
            )
        widgets["save_review"].setEnabled(
            self._legacy_action_review_store_ready and decision is not None
        )

    def _confirm_legacy_review_change(self) -> bool:
        if not self._legacy_action_review_dirty:
            return True
        box = QMessageBox(self)
        box.setWindowTitle("Unsaved legacy dataset review")
        box.setText(
            "Save the current review decision before changing the selected sample or filters?"
        )
        save_button = box.addButton(
            "Save", QMessageBox.ButtonRole.AcceptRole
        )
        discard_button = box.addButton(
            "Discard", QMessageBox.ButtonRole.DestructiveRole
        )
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is save_button:
            return self._save_legacy_action_review(
                self._legacy_action_selected_sample_path
            )
        if box.clickedButton() is discard_button:
            self._legacy_action_review_dirty = False
            return True
        return False

    def _save_legacy_action_review(
        self, relative_path: str | None = None
    ) -> bool:
        report = self._legacy_action_dataset_report
        widgets = self._legacy_action_dataset_widgets
        selected_path = relative_path or self._legacy_action_selected_sample_path
        if (
            report is None
            or not widgets
            or selected_path is None
            or not self._legacy_action_review_store_ready
        ):
            return False
        sample = next(
            (
                item
                for item in report.samples
                if item.relative_path == selected_path
            ),
            None,
        )
        decision = widgets["review_decision"].currentData()
        if sample is None or decision is None:
            widgets["review_status"].setText(
                "Select a sample and a review decision before saving."
            )
            return False
        try:
            review = self.database.add_legacy_action_sample_review(
                dataset_root=str(report.root.resolve()),
                relative_path=sample.relative_path,
                image_sha256=sample.sha256,
                split=sample.split,
                class_name=sample.class_name,
                class_id=sample.class_id,
                decision=decision,
                note=widgets["review_note"].text(),
            )
        except (sqlite3.Error, ValueError) as error:
            logger.exception("Could not save legacy Action review decision.")
            widgets["review_status"].setText(
                f"Review decision was not saved: {error}"
            )
            return False
        self._legacy_action_reviews[sample.relative_path] = review
        review["stale"] = False
        self._legacy_action_review_original = review
        self._legacy_action_review_dirty = False
        widgets["review_status"].setText(
            f"Saved review: {decision.replace('_', ' ')} ({review['created_at']})."
        )
        widgets["save_review"].setEnabled(False)
        self._update_legacy_action_sample_list_item(sample)
        return True

    def _update_legacy_action_sample_list_item(
        self, sample: LegacyActionSample
    ) -> None:
        widgets = self._legacy_action_dataset_widgets
        if not widgets:
            return
        sample_list = widgets["samples"]
        report = self._legacy_action_dataset_report
        if report is None:
            return
        for row in range(sample_list.count()):
            item = sample_list.item(row)
            sample_index = item.data(Qt.ItemDataRole.UserRole)
            if (
                isinstance(sample_index, int)
                and 0 <= sample_index < len(report.samples)
                and report.samples[sample_index].relative_path == sample.relative_path
            ):
                review = self._legacy_action_review_for_sample(sample)
                status = (
                    review["decision"].replace("_", " ")
                    if review and not review["stale"]
                    else "unreviewed"
                )
                item.setText(
                    f"{sample.relative_path} — "
                    f"{'valid' if sample.usable else 'invalid'} — {sample.split} — "
                    f"{len(sample.findings)} finding(s) — {status}"
                )
                break

    def _clear_selected_legacy_action_sample(
        self, message: str = "No sample selected."
    ) -> None:
        widgets = self._legacy_action_dataset_widgets
        if not widgets:
            return
        widgets["preview"].setPixmap(QPixmap())
        widgets["preview"].setText(message)
        widgets["details"].setText("No sample selected.")
        widgets["review_status"].setText(
            "Review decisions are stored separately from source images and labels."
        )
        with QSignalBlocker(widgets["review_decision"]), QSignalBlocker(
            widgets["review_note"]
        ):
            widgets["review_decision"].setCurrentIndex(0)
            widgets["review_note"].clear()
        widgets["save_review"].setEnabled(False)
        self._legacy_action_review_original = None
        self._legacy_action_review_dirty = False

    def _developer_mode_changed(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self.developer_mode = enabled
        self.settings.setValue("developer_mode", enabled)
        self.settings.sync()
        if self.settings.status() != QSettings.NoError:
            self.statusBar().showMessage(
                "Could not persist Developer Mode setting.", 10000
            )
        self.developer_action.setVisible(enabled)
        if not enabled and self.developer_page is not None:
            if self.page_stack.currentWidget() is self.developer_page:
                self._show_page("settings")
            self._page_by_name["developer"] = None
            self.page_stack.removeWidget(self.developer_page)
            if self._developer_page_operations_active():
                self._developer_page_disposal_pending = True
                self.statusBar().showMessage(
                    "Developer Mode disabled. The page will close after its active operation finishes.",
                    10000,
                )
            else:
                self._dispose_developer_page()
                self.statusBar().showMessage("Developer Mode disabled.", 7000)
        elif enabled:
            if self.developer_page is not None:
                self._ensure_developer_page()
            self.statusBar().showMessage("Developer Mode enabled.", 7000)

    def _developer_page_operations_active(self) -> bool:
        return (
            bool(self._dataset_inspection_workers)
            or self._legacy_action_dataset_worker is not None
            or self._yolo_training_dataset_worker is not None
            or any(
                worker is not None
                for worker in (
                    self._inference_worker,
                    self._training_export_worker,
                    self._action_status_worker,
                    self._action_training_worker,
                )
            )
        )

    def _dispose_developer_page(self) -> None:
        page = self.developer_page
        if page is None:
            self._developer_page_disposal_pending = False
            return
        if self.page_stack.indexOf(page) >= 0:
            self.page_stack.removeWidget(page)
        page.deleteLater()
        self.developer_page = None
        self.developer_tabs = None
        self._legacy_dataset_status_labels = {}
        self._suggestion_widgets = {}
        self._page_by_name["developer"] = None
        self._developer_page_disposal_pending = False
        for name in (
            "export_training_button",
            "training_dataset_combo",
            "target_combo",
            "training_name",
            "epochs",
            "eligibility_combo",
            "suggestion_combo",
            "suggestion_details",
            "corrected_label",
            "corrected_bbox",
            "infer_button",
            "infer_position_button",
            "action_data_refresh_button",
            "action_data_source_combo",
            "action_training_status",
            "action_train_epochs",
            "action_train_button",
            "action_cancel_button",
            "action_candidate_combo",
            "action_candidate_details",
            "action_activate_button",
            "action_restore_button",
        ):
            setattr(self, name, None)
        self._dataset_inspection_widgets.clear()
        self._dataset_inspection_reports.clear()
        self._yolo_model_status_widgets = {}
        self._legacy_action_dataset_widgets = {}
        self._legacy_action_dataset_report = None
        self._legacy_action_reviews = {}
        self._legacy_action_review_store_ready = False
        self._legacy_action_selected_sample_path = None
        self._legacy_action_selected_row = -1
        self._legacy_action_review_original = None
        self._legacy_action_review_dirty = False
        self._legacy_action_selection_guard = False
        self._legacy_action_filter_indices = {}
        self._action_training_audit_source = None

    def _finish_developer_page_disposal(self) -> None:
        if (
            self._developer_page_disposal_pending
            and not self.developer_mode
            and not self._developer_page_operations_active()
        ):
            self._dispose_developer_page()

    def _schedule_developer_page_disposal(self) -> None:
        if self._developer_page_disposal_pending:
            QTimer.singleShot(0, self._finish_developer_page_disposal)

    def _annotation_dataset_changed(self, *_args) -> None:
        self._refresh_annotation_data()
        if self.developer_page is not None:
            self._refresh_training_datasets()
            self._refresh_suggestions()

    def _maximum_clip_duration_changed(self, index: int) -> None:
        seconds = self.maximum_duration_combo.itemData(index)
        if seconds is None:
            return
        self.maximum_clip_duration_seconds = int(seconds)
        self.settings.setValue("maximum_clip_duration_seconds", int(seconds))
        self.settings.sync()
        if self.settings.status() != QSettings.NoError:
            self.statusBar().showMessage(
                "Could not persist the maximum clip duration setting.", 10000
            )
        self.workspace.set_maximum_clip_duration(int(seconds) * 1000)
        self.statusBar().showMessage(
            f"New clips are limited to {seconds} seconds.", 7000
        )

    def _proposal_sample_interval_changed(self, index: int) -> None:
        value = self.proposal_sample_interval_combo.itemData(index)
        if value is None:
            return
        self.proposal_sample_interval_seconds = float(value)
        self.settings.setValue("proposal_sample_interval_seconds", float(value))
        self.settings.sync()
        if self.settings.status() != QSettings.NoError:
            self.statusBar().showMessage(
                "Could not persist the proposal sample interval.", 10000
            )

    def _proposal_confidence_changed(self, index: int) -> None:
        value = self.proposal_confidence_combo.itemData(index)
        if value is None:
            return
        self.proposal_minimum_confidence = float(value)
        self.settings.setValue("proposal_minimum_confidence", float(value))
        self.settings.sync()
        if self.settings.status() != QSettings.NoError:
            self.statusBar().showMessage(
                "Could not persist the proposal confidence threshold.", 10000
            )

    def _generate_ai_proposals(self) -> None:
        dataset_id = self._selected_annotation_dataset_id()
        source_id = self.source_combo.currentData()
        if not dataset_id or not source_id:
            self._report_error(
                "Could not generate AI proposals",
                ValueError("Import or select a source video first."),
            )
            return
        if self._proposal_worker is not None:
            return
        if self._inference_worker is not None:
            self.statusBar().showMessage(
                "Wait for the current model inference to finish before generating proposals.",
                8000,
            )
            return
        source = self.database.get_source_video(source_id)
        if source is None:
            self._report_error(
                "Could not generate AI proposals",
                ValueError("The selected source video is no longer available."),
            )
            return
        self._proposal_request = {
            "annotation_dataset_id": dataset_id,
            "source_video_id": str(source_id),
            "source_path": str(source["source_path"]),
            "maximum_duration_seconds": self.maximum_clip_duration_seconds,
            "sample_interval_seconds": self.proposal_sample_interval_seconds,
            "minimum_confidence": self.proposal_minimum_confidence,
        }
        self._start_proposal_generation(self._proposal_request)

    def _start_proposal_generation(
        self, request: dict, *, allow_regeneration: bool = False
    ) -> None:
        request = {
            **request,
            "generation_id": uuid.uuid4().hex,
            "allow_regeneration": allow_regeneration,
        }
        self._proposal_request = request
        cancel_event = threading.Event()
        self._proposal_cancel_event = cancel_event

        def generate_proposals(*, progress_callback):
            return run_isolated_proposal_generation(
                {
                    "database_path": str(self.database.db_path),
                    "config_path": str(
                        Path(__file__).resolve().parent / "inference.yaml"
                    ),
                    "source_video_id": request["source_video_id"],
                    "maximum_duration_seconds": request["maximum_duration_seconds"],
                    "sample_interval_seconds": request["sample_interval_seconds"],
                    "minimum_confidence": request["minimum_confidence"],
                    "allow_regeneration": allow_regeneration,
                    "generation_id": request["generation_id"],
                },
                cancel_check=cancel_event.is_set,
                progress_callback=progress_callback,
            )

        worker = FunctionWorker(
            generate_proposals,
            task_context=("proposal", request),
            with_progress=True,
        )
        worker.signals.completed.connect(self._proposal_generation_completed)
        worker.signals.failed.connect(self._background_failed)
        worker.signals.progress.connect(self._proposal_generation_progress)
        self._proposal_worker = worker
        self.workspace.set_proposal_generation_active(True)
        self.workspace.set_proposal_generation_progress(
            0, f"Preparing YOLO analysis for {Path(request['source_path']).name}"
        )
        self.statusBar().showMessage(
            f"Analyzing {Path(request['source_path']).name} in the background."
        )
        self._inference_pool.start(worker)

    def _proposal_generation_progress(self, progress: dict) -> None:
        self.workspace.set_proposal_generation_progress(
            progress.get("percent", 0), progress.get("message", "Analyzing video")
        )

    def _cancel_ai_proposals(self) -> None:
        if self._proposal_cancel_event is None:
            return
        if not self._proposal_cancel_event.is_set():
            self._proposal_cancel_event.set()
            self.workspace.cancel_proposals_button.setEnabled(False)
            self.workspace.proposal_status.setText(
                "Cancellation requested; waiting for the current decoded-frame inference."
            )

    def _proposal_generation_completed(self, result: dict) -> None:
        self._proposal_worker = None
        self._proposal_cancel_event = None
        request = self._proposal_request or {}
        self.workspace.set_proposal_generation_active(False)
        if result.get("status") == "duplicate":
            if result.get("existing_status") == "running":
                answer = QMessageBox.question(
                    self,
                    "Unfinished AI proposal run exists",
                    (
                        "A matching proposal run is still marked running. It may be "
                        "active in another application instance or left incomplete by "
                        "an earlier interruption.\n\n"
                        "The historical run and its proposals will not be changed. "
                        "Start a new proposal run anyway?"
                    ),
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if answer == QMessageBox.Yes:
                    self._start_proposal_generation(request, allow_regeneration=True)
                else:
                    self._proposal_request = None
                    self.workspace.proposal_status.setText(
                        "An unfinished historical run was kept unchanged; no new run started."
                    )
                    self.statusBar().showMessage(
                        "The unfinished proposal run was kept unchanged.", 10000
                    )
                return
            answer = QMessageBox.question(
                self,
                "Matching AI proposal run exists",
                (
                    f"A completed run already generated "
                    f"{result.get('existing_candidate_count', 0)} proposal(s) "
                    "for this source, checkpoint, and sampling configuration.\n\n"
                    "Generate again? Existing clips, review decisions, and annotations "
                    "will be preserved."
                ),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer == QMessageBox.Yes:
                self._start_proposal_generation(request, allow_regeneration=True)
            else:
                self._proposal_request = None
                self.workspace.proposal_status.setText(
                    "Existing proposals were kept; no duplicate run was created."
                )
            return

        self._proposal_request = None
        if (
            request.get("annotation_dataset_id")
            == self._selected_annotation_dataset_id()
        ):
            preferred_clip_id = (
                result.get("created_clip_ids") or [None]
            )[-1]
            self._refresh_workspace_clips(preferred_clip_id)
        count = int(result.get("candidate_count", 0))
        if result.get("status") == "cancelled":
            message = "AI proposal analysis cancelled; no partial candidate was saved."
        else:
            message = (
                f"Generated {count} unclassified proposal(s) from "
                f"{Path(result.get('source_path', 'source video')).name}; "
                f"{result.get('sampled_frame_count', 0)} sampled frames. "
                "Review confidence and estimated boundaries; no Main Tags were assigned."
            )
        self.workspace.proposal_status.setText(message)
        self.statusBar().showMessage(message, 15000)

    def _build_suggestion_tab(
        self, model_id: str, title: str, description: str
    ) -> QWidget:
        group = QGroupBox(title)
        group.setObjectName(f"{model_id}SuggestionsPanel")
        layout = QVBoxLayout(group)
        description_label = QLabel(description)
        description_label.setWordWrap(True)
        description_label.setObjectName(f"{model_id}SuggestionsHint")
        description_label.setToolTip(
            "Suggestions preserve model, checkpoint, label, and review provenance. "
            "CNN crop predictions are generated only during Clip inference."
        )
        layout.addWidget(description_label)

        if model_id == "yolo":
            infer_button = QPushButton("Generate for selected Clip")
            infer_button.setObjectName("generateYoloSuggestionsButton")
            infer_button.setToolTip(
                "Run YOLO detection and conditional CNN Action Group predictions "
                "for the selected Clip."
            )
            infer_button.clicked.connect(self._generate_suggestions)
            layout.addWidget(infer_button)
            infer_position_button = QPushButton("Generate at preview position")
            infer_position_button.setObjectName(
                "generateYoloSuggestionsAtPositionButton"
            )
            infer_position_button.setToolTip(
                "Generate suggestions at the current normal Workspace preview position."
            )
            infer_position_button.clicked.connect(
                self._generate_suggestions_at_annotation_position
            )
            layout.addWidget(infer_position_button)
        else:
            infer_button = None
            infer_position_button = None

        row = QHBoxLayout()
        suggestion_combo = QComboBox()
        suggestion_combo.setObjectName(f"{model_id}SuggestionSelector")
        suggestion_combo.currentIndexChanged.connect(
            lambda index, key=model_id: self._select_suggestion(key, index)
        )
        row.addWidget(suggestion_combo, 1)
        refresh_button = QPushButton("Refresh")
        refresh_button.clicked.connect(self._refresh_suggestions)
        row.addWidget(refresh_button)
        feedback_button = QPushButton("Feedback Summary")
        feedback_button.clicked.connect(
            lambda _checked=False, key=model_id: self._show_feedback(key)
        )
        row.addWidget(feedback_button)
        layout.addLayout(row)

        suggestion_details = QLabel("No suggestion selected.")
        suggestion_details.setObjectName(f"{model_id}SuggestionDetails")
        suggestion_details.setWordWrap(True)
        suggestion_details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        suggestion_diagnostics = QGroupBox("Model and provenance details")
        suggestion_diagnostics.setObjectName(
            f"{model_id}SuggestionDiagnostics"
        )
        suggestion_diagnostics.setCheckable(True)
        suggestion_diagnostics.setChecked(False)
        suggestion_diagnostics_layout = QVBoxLayout(suggestion_diagnostics)
        suggestion_diagnostics_layout.setContentsMargins(8, 8, 8, 6)
        suggestion_diagnostics_layout.addWidget(suggestion_details)
        layout.addWidget(suggestion_diagnostics)
        corrected_label = QLineEdit()
        corrected_label.setObjectName(f"{model_id}CorrectedLabel")
        corrected_bbox = None
        form = QFormLayout()
        form.addRow("Corrected class label", corrected_label)
        if model_id == "yolo":
            corrected_bbox = QLineEdit()
            corrected_bbox.setObjectName("yoloCorrectedBoundingBox")
            corrected_bbox.setPlaceholderText("Corrected box: [x1, y1, x2, y2]")
            form.addRow("Corrected bounding box", corrected_bbox)
        layout.addLayout(form)

        decision_row = QHBoxLayout()
        for text, decision in (
            ("Accept", "accepted"),
            ("Reject", "rejected"),
            ("Save Correction", "corrected"),
        ):
            button = QPushButton(text)
            button.clicked.connect(
                lambda _checked=False, value=decision, key=model_id:
                self._decide_suggestion(value, key)
            )
            decision_row.addWidget(button)
        if model_id == "yolo":
            verify_button = QPushButton("Verify Accepted Detection")
            verify_button.clicked.connect(self._verify_suggestion_detection)
            decision_row.addWidget(verify_button)
        layout.addLayout(decision_row)

        self._suggestion_widgets[model_id] = {
            "combo": suggestion_combo,
            "details": suggestion_details,
            "corrected_label": corrected_label,
            "corrected_bbox": corrected_bbox,
            "infer": infer_button,
            "infer_position": infer_position_button,
        }
        if model_id == "yolo":
            self.suggestion_combo = suggestion_combo
            self.suggestion_details = suggestion_details
            self.corrected_label = corrected_label
            self.corrected_bbox = corrected_bbox
            self.infer_button = infer_button
            self.infer_position_button = infer_position_button
        return group

    def _build_action_training_tab(self) -> QWidget:
        tab = QGroupBox("CNN Action training and model management")
        tab.setObjectName("cnnActionTrainingTools")
        layout = QVBoxLayout(tab)
        source_hint = QLabel("Choose one source and audit it before training.")
        source_hint.setToolTip(
            "Managed training uses verified Clip annotations. Legacy training reads "
            "the existing ImageFolder directly and preserves its Train/Validation "
            "split; it is never merged into the managed pool."
        )
        layout.addWidget(source_hint)
        controls = QFormLayout()
        self.action_data_source_combo = QComboBox()
        self.action_data_source_combo.setObjectName("actionTrainingDataSource")
        self.action_data_source_combo.addItem(
            "Managed Action Group pool", "managed"
        )
        self.action_data_source_combo.addItem(
            "Legacy Action ImageFolder (read-only)", "legacy"
        )
        self.action_data_source_combo.currentIndexChanged.connect(
            self._action_training_data_source_changed
        )
        source_row = QWidget()
        source_layout = QHBoxLayout(source_row)
        source_layout.setContentsMargins(0, 0, 0, 0)
        source_layout.addWidget(self.action_data_source_combo, 1)
        self.action_data_refresh_button = QPushButton("Audit Managed Action Data")
        self.action_data_refresh_button.setText("Audit Selected Source")
        self.action_data_refresh_button.clicked.connect(
            self._refresh_action_training_status
        )
        source_layout.addWidget(self.action_data_refresh_button)
        controls.addRow("Training source", source_row)

        training_row = QWidget()
        training_layout = QHBoxLayout(training_row)
        training_layout.setContentsMargins(0, 0, 0, 0)
        self.action_train_epochs = QSpinBox()
        self.action_train_epochs.setRange(1, 1000)
        self.action_train_epochs.setValue(25)
        training_layout.addWidget(QLabel("CPU epochs"))
        training_layout.addWidget(self.action_train_epochs)
        self.action_train_button = QPushButton("Train Candidate")
        self.action_train_button.setEnabled(False)
        self.action_train_button.clicked.connect(self._train_action_candidate)
        training_layout.addWidget(self.action_train_button)
        self.action_cancel_button = QPushButton("Cancel Training")
        self.action_cancel_button.setEnabled(False)
        self.action_cancel_button.clicked.connect(self._cancel_action_training)
        training_layout.addWidget(self.action_cancel_button)
        training_layout.addStretch(1)
        controls.addRow("Training", training_row)
        layout.addLayout(controls)
        self.action_training_status = QLabel(
            "Audit the selected source before training."
        )
        self.action_training_status.setWordWrap(True)
        layout.addWidget(self.action_training_status)

        candidate_row = QHBoxLayout()
        self.action_candidate_combo = QComboBox()
        self.action_candidate_combo.setAccessibleName("Action model candidates")
        self.action_candidate_combo.currentIndexChanged.connect(
            self._action_candidate_selected
        )
        candidate_row.addWidget(self.action_candidate_combo, 1)
        self.action_activate_button = QPushButton("Activate Selected Candidate")
        self.action_activate_button.setEnabled(False)
        self.action_activate_button.clicked.connect(self._activate_action_candidate)
        candidate_row.addWidget(self.action_activate_button)
        self.action_restore_button = QPushButton("Restore Shipped Action Model")
        self.action_restore_button.setEnabled(False)
        self.action_restore_button.clicked.connect(self._restore_shipped_action_model)
        candidate_row.addWidget(self.action_restore_button)
        layout.addLayout(candidate_row)
        self.action_candidate_details = QLabel("No Action candidate selected.")
        self.action_candidate_details.setWordWrap(True)
        self.action_candidate_details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.action_candidate_details)
        layout.addStretch(1)
        return tab

    def _build_yolo_tools_tab(self) -> QWidget:
        tab = QWidget()
        tab.setObjectName("yoloDatasetExportTools")
        layout = QVBoxLayout(tab)
        operation_note = QLabel(
            "Creating or exporting a dataset may write files or create a managed "
            "version. This is separate from the read-only sample browser."
        )
        operation_note.setWordWrap(True)
        layout.addWidget(operation_note)
        target_group = QGroupBox("Managed YOLO Dataset Export")
        target_form = QFormLayout(target_group)
        self.target_combo = QComboBox()
        for target in MODEL_TARGETS.values():
            if target.model_id == "action":
                continue
            label = target.target_id
            if not target.ready_for_export:
                label += " (blocked: contract unverified)"
            self.target_combo.addItem(label, target.target_id)
        target_form.addRow("Model Target", self.target_combo)
        self.training_name = QLineEdit("New Training Dataset")
        target_form.addRow("Training Dataset name", self.training_name)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 1000)
        self.epochs.setValue(25)
        target_form.addRow("Future training epochs (not executed)", self.epochs)
        self.eligibility_combo = QComboBox()
        self.eligibility_combo.addItem("Verified only", ["verified"])
        self.eligibility_combo.addItem("Reviewed or verified", ["reviewed", "verified"])
        self.eligibility_combo.addItem(
            "Include unverified feedback",
            ["unverified", "reviewed", "verified"],
        )
        target_form.addRow("Eligible review states", self.eligibility_combo)
        buttons = QHBoxLayout()
        create_training_button = QPushButton("Create Training Dataset")
        create_training_button.setObjectName("createTrainingDatasetButton")
        create_training_button.clicked.connect(self._create_training_dataset)
        buttons.addWidget(create_training_button)
        self.export_training_button = QPushButton("Export Selected Training Dataset")
        self.export_training_button.clicked.connect(self._export_training_dataset)
        buttons.addWidget(self.export_training_button)
        target_form.addRow(buttons)
        self.training_dataset_combo = QComboBox()
        self.training_dataset_combo.setObjectName("trainingDatasetSelector")
        target_form.addRow("Existing Training Dataset", self.training_dataset_combo)
        layout.addWidget(target_group)
        layout.addStretch(1)
        self._refresh_training_datasets()
        return tab

    def _build_yolo_model_management_panel(self) -> QGroupBox:
        panel = QGroupBox("YOLO model status")
        panel.setObjectName("yoloModelManagement")
        layout = QFormLayout(panel)
        registry_summary = QLabel("Checking the YOLO model registry…")
        registry_summary.setObjectName("yoloModelRegistrySummary")
        registry_summary.setWordWrap(True)
        layout.addRow("Model registry", registry_summary)
        checkpoint_status = QLabel("Checking checkpoint file…")
        checkpoint_status.setObjectName("yoloModelCheckpointStatus")
        checkpoint_status.setWordWrap(True)
        layout.addRow("Checkpoint", checkpoint_status)
        capabilities = QLabel(
            "Standalone YOLOModel.train accepts a data.yaml and an explicit output "
            "checkpoint path; with a separate candidate path it leaves the active "
            "checkpoint untouched. TrainerManager.train_all_models runs the CNN "
            "stage first and reads its YOLO pool from assets/yolo_data_pool. This "
            "workspace does not expose training without a guarded background "
            "progress/result flow and a passing dataset audit. YOLO activation and "
            "application-managed training history are unavailable."
        )
        capabilities.setObjectName("yoloModelCapabilities")
        capabilities.setWordWrap(True)
        layout.addRow("Training and lifecycle", capabilities)
        dataset_status = QLabel(
            "Not validated. This read-only legacy dataset is separate from managed exports."
        )
        dataset_status.setObjectName("yoloTrainingDatasetStatus")
        dataset_status.setWordWrap(True)
        layout.addRow("Training dataset", dataset_status)
        validate_dataset_button = QPushButton("Validate training dataset")
        validate_dataset_button.setObjectName("validateYoloTrainingDataset")
        validate_dataset_button.clicked.connect(
            self._refresh_yolo_training_dataset_audit
        )
        layout.addRow(validate_dataset_button)
        refresh_button = QPushButton("Refresh model status")
        refresh_button.setObjectName("refreshYoloModelStatus")
        refresh_button.clicked.connect(self._refresh_yolo_model_status)
        layout.addRow(refresh_button)
        self._yolo_model_status_widgets = {
            "registry": registry_summary,
            "checkpoint": checkpoint_status,
            "capabilities": capabilities,
            "dataset_status": dataset_status,
            "validate_dataset": validate_dataset_button,
        }
        self._refresh_yolo_model_status()
        return panel

    def _refresh_yolo_training_dataset_audit(self) -> None:
        if self._yolo_training_dataset_worker is not None:
            return
        widgets = self._yolo_model_status_widgets
        status = widgets.get("dataset_status")
        refresh = widgets.get("validate_dataset")
        if not isinstance(status, QLabel) or not isinstance(refresh, QPushButton):
            return
        data_yaml_path = (
            resolve_dataset_storage_root(self.dataset_storage_root)
            / "yolo_data"
            / "data_classes.yaml"
        )
        status.setText("Validating the read-only legacy YOLO dataset…")
        status.setToolTip(str(data_yaml_path))
        refresh.setEnabled(False)
        worker = FunctionWorker(
            audit_yolo_training_readiness,
            data_yaml_path,
            task_context=("yolo_dataset_audit", str(data_yaml_path)),
        )
        worker.signals.completed.connect(
            self._yolo_training_dataset_audit_completed
        )
        worker.signals.failed.connect(
            self._yolo_training_dataset_audit_failed
        )
        self._yolo_training_dataset_worker = worker
        self._inspection_pool.start(worker)

    def _yolo_training_dataset_audit_completed(self, report: dict[str, Any]) -> None:
        self._yolo_training_dataset_worker = None
        self._schedule_developer_page_disposal()
        widgets = self._yolo_model_status_widgets
        status = widgets.get("dataset_status")
        refresh = widgets.get("validate_dataset")
        if self._shutdown_requested or not isinstance(status, QLabel):
            return
        if isinstance(refresh, QPushButton):
            refresh.setEnabled(True)
        counts = report.get("train_validation_image_counts", {})
        train_count = counts.get("train", 0)
        val_count = counts.get("val", 0)
        blockers = report.get("training_blockers", ())
        if report.get("training_ready"):
            status.setText(
                f"Validated · {train_count:,} train / {val_count:,} validation images. "
                "This does not start training."
            )
        else:
            issue_summary = "; ".join(blockers[:2])
            if len(blockers) > 2:
                issue_summary += f"; {len(blockers) - 2} more issue(s) in details"
            status.setText(
                f"Blocked · {issue_summary} · {train_count:,} train / "
                f"{val_count:,} validation images."
            )
        status.setToolTip(
            f"Read-only audit: {report.get('config', 'configured legacy YOLO dataset')}"
            + (
                "\n" + "\n".join(blockers)
                if blockers
                else "\nDataset structure, labels, and train class coverage passed."
            )
        )

    def _yolo_training_dataset_audit_failed(self, failure: tuple) -> None:
        self._yolo_training_dataset_worker = None
        self._schedule_developer_page_disposal()
        _context, message = failure
        widgets = self._yolo_model_status_widgets
        status = widgets.get("dataset_status")
        refresh = widgets.get("validate_dataset")
        if isinstance(status, QLabel):
            status.setText("Dataset validation failed.")
            status.setToolTip(message)
        if isinstance(refresh, QPushButton):
            refresh.setEnabled(True)
        if not self._shutdown_requested:
            self.statusBar().showMessage(
                f"YOLO dataset validation failed: {message}", 10000
            )

    def _refresh_yolo_model_status(self) -> None:
        widgets = self._yolo_model_status_widgets
        if not widgets:
            return
        spec = MODEL_REGISTRY.get("yolo")
        if spec is None:
            widgets["registry"].setText("No YOLO model is registered.")
            widgets["checkpoint"].setText("Checkpoint unavailable.")
            widgets["checkpoint"].setToolTip(
                "The model registry has no YOLO entry."
            )
            return

        version = spec.checkpoint_version or "unspecified"
        class_count = (
            f"{spec.class_count} classes"
            if spec.class_count is not None
            else "class count unspecified"
        )
        widgets["registry"].setText(
            f"Registry entry · YOLO · version {version} · {class_count}"
        )
        widgets["registry"].setToolTip(
            "Registry metadata only; runtime loading and class validation are not "
            "checked by this status refresh."
        )
        checkpoint = None
        try:
            checkpoint = Path(spec.resolved_checkpoint())
            metadata = checkpoint.lstat()
        except FileNotFoundError:
            widgets["checkpoint"].setText("Checkpoint missing.")
            widgets["checkpoint"].setToolTip(
                f"Registered checkpoint path: {checkpoint or 'unresolved'}"
            )
            return
        except (OSError, TypeError, ValueError) as error:
            widgets["checkpoint"].setText("Checkpoint status unavailable.")
            widgets["checkpoint"].setToolTip(str(error))
            return

        widgets["checkpoint"].setToolTip(
            f"Registered checkpoint path: {checkpoint}"
        )
        if stat.S_ISLNK(metadata.st_mode):
            widgets["checkpoint"].setText(
                "Checkpoint path is unsafe (symbolic link)."
            )
        elif not stat.S_ISREG(metadata.st_mode):
            widgets["checkpoint"].setText("Checkpoint is not a regular file.")
        elif metadata.st_size == 0:
            widgets["checkpoint"].setText("Checkpoint file is empty.")
        else:
            widgets["checkpoint"].setText(
                f"Checkpoint file present · {metadata.st_size:,} bytes "
                "(runtime loading not checked)."
            )

    def _build_dataset_inspector_tab(
        self,
        modality: str,
        title: str,
        description: str,
    ) -> QWidget:
        tab = QWidget()
        tab.setObjectName(f"{modality}DatasetInspector")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        heading = QLabel(title)
        heading.setObjectName("pageTitle")
        layout.addWidget(heading)
        description_label = QLabel(description)
        description_label.setWordWrap(True)
        description_label.setObjectName("developerSectionHint")
        description_label.setToolTip(
            "Inspection is read-only. Dataset lifecycle and provenance are preserved."
        )
        layout.addWidget(description_label)

        toolbar = QHBoxLayout()
        refresh_button = QPushButton("Inspect shared pool")
        refresh_button.setObjectName(f"refresh_{modality}_inspection")
        refresh_button.pressed.connect(
            lambda key=modality: self._refresh_dataset_inspection(key)
        )
        toolbar.addWidget(refresh_button)
        status_label = QLabel("Not inspected")
        status_label.setObjectName(f"datasetInspectionStatus_{modality}")
        status_label.setToolTip("Dataset inspection is read-only.")
        toolbar.addWidget(status_label, 1)
        layout.addLayout(toolbar)

        summary_label = QLabel("No managed dataset has been scanned.")
        summary_label.setObjectName(f"datasetInspectionSummary_{modality}")
        summary_label.setWordWrap(True)
        summary_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(summary_label)

        browser = QSplitter(Qt.Orientation.Horizontal)
        browser.setObjectName(f"{modality}SampleBrowserSplitter")
        browser.setChildrenCollapsible(False)
        browser.setHandleWidth(5)
        left_panel = QWidget()
        left_column = QVBoxLayout(left_panel)
        left_column.setContentsMargins(0, 0, 4, 0)
        version_combo = QComboBox()
        version_combo.setObjectName(f"{modality}InspectionVersions")
        version_combo.setAccessibleName("Dataset version")
        version_combo.currentIndexChanged.connect(
            lambda index, key=modality: self._select_dataset_inspection_version(
                key, index
            )
        )
        left_column.addWidget(version_combo)
        sample_list = QListWidget()
        sample_list.setObjectName(f"{modality}InspectionSamples")
        sample_list.setAccessibleName("Dataset samples")
        sample_list.setMinimumHeight(90)
        sample_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        sample_list.currentRowChanged.connect(
            lambda row, key=modality: self._select_dataset_inspection_sample(
                key, row
            )
        )
        left_column.addWidget(sample_list, 1)
        browser.addWidget(left_panel)

        right_panel = QWidget()
        right_column = QVBoxLayout(right_panel)
        right_column.setContentsMargins(4, 0, 0, 0)
        preview = DatasetPreviewLabel()
        preview.setObjectName(f"{modality}InspectionPreview")
        preview.setAccessibleName(
            "Saved Action crop preview"
            if modality == "action_group_classifier"
            else "YOLO source frame with stored bounding boxes"
        )
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.setMinimumSize(220, 180)
        preview.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        preview.setText("Select a sample to preview its still image.")
        right_column.addWidget(preview)
        details = QLabel("Sample details and provenance will appear here.")
        details.setObjectName(f"{modality}InspectionDetails")
        details.setWordWrap(True)
        details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        details_group = QGroupBox("Sample details & provenance")
        details_group.setObjectName(f"{modality}SampleDiagnostics")
        details_layout = QVBoxLayout(details_group)
        details_layout.setContentsMargins(8, 8, 8, 6)
        details_layout.addWidget(details)
        right_column.addWidget(details_group)
        editor_group = QGroupBox("Read-only · editing unavailable")
        editor_group.setCheckable(True)
        editor_group.setChecked(False)
        editor_layout = QVBoxLayout(editor_group)
        editor_status = QLabel(
            "Action crops are immutable evidence derived from verified Clip "
            "annotations. Collecting versions accept new complete sample groups "
            "only; stored samples and labels cannot be edited in place. Correct the "
            "source Clip annotation and collect a new group instead."
            if modality == "action_group_classifier"
            else "Managed YOLO exports are validated immutable snapshots, and the "
            "dataset builder has no in-place sample update operation. Correct source "
            "frame annotations through the existing suggestion workflow and export "
            "an approved later version; this Inspector cannot edit the stored sample."
        )
        editor_status.setObjectName(f"{modality}EditorUnavailable")
        editor_status.setWordWrap(True)
        editor_layout.addWidget(editor_status)
        right_column.addWidget(editor_group)
        browser.addWidget(right_panel)
        browser.setCollapsible(0, False)
        browser.setCollapsible(1, False)
        browser.setStretchFactor(0, 1)
        browser.setStretchFactor(1, 2)
        browser.setSizes([280, 620])
        layout.addWidget(browser, 1)

        self._dataset_inspection_widgets[modality] = {
            "refresh": refresh_button,
            "status": status_label,
            "summary": summary_label,
            "versions": version_combo,
            "samples": sample_list,
            "preview": preview,
            "details": details,
            "editor_status": editor_status,
            "details_group": details_group,
        }
        return tab

    def _refresh_dataset_inspection(self, modality: str) -> None:
        widgets = self._dataset_inspection_widgets.get(modality)
        if widgets is None or modality in self._dataset_inspection_workers:
            return
        service_type = {
            "yolo_action_event": YoloActionEventInspectionService,
            "action_group_classifier": ActionGroupInspectionService,
        }.get(modality)
        if service_type is None:
            raise ValueError(f"Unknown dataset inspection modality: {modality}")

        self._remember_dataset_inspection_selection(modality)
        self._dataset_inspection_reports.pop(modality, None)
        widgets["versions"].clear()
        widgets["samples"].clear()
        widgets["preview"].set_dataset_image(QPixmap())
        widgets["preview"].setText("Scanning dataset…")
        widgets["details"].setText("Inspection is read-only and running in the background.")
        widgets["summary"].setText("Checking storage and validation…")
        widgets["summary"].setToolTip(
            f"Configured dataset root: {self.dataset_storage_root}"
        )
        widgets["status"].setText("Scanning…")
        widgets["refresh"].setEnabled(False)

        dataset_root = self.dataset_storage_root
        database_path = self.database.db_path

        def inspect_pool():
            return service_type(
                dataset_root=dataset_root,
                database_path=database_path,
            ).inspect()

        worker = FunctionWorker(
            inspect_pool,
            task_context=("dataset_inspection", modality),
        )
        worker.signals.completed.connect(
            lambda report, key=modality: self._dataset_inspection_completed(
                key, report
            )
        )
        worker.signals.failed.connect(self._dataset_inspection_failed)
        self._dataset_inspection_workers[modality] = worker
        self._inspection_pool.start(worker)

    def _remember_dataset_inspection_selection(self, modality: str) -> None:
        report = self._dataset_inspection_reports.get(modality)
        widgets = self._dataset_inspection_widgets.get(modality)
        if report is None or widgets is None:
            return
        version_index = widgets["versions"].currentData()
        version = (
            report.versions[version_index]
            if isinstance(version_index, int)
            and 0 <= version_index < len(report.versions)
            else None
        )
        row = widgets["samples"].currentRow()
        sample_id = (
            version.samples[row].sample_id
            if version is not None and 0 <= row < len(version.samples)
            else None
        )
        self._dataset_inspection_selection[modality] = (
            version.version if version is not None else None,
            sample_id,
        )

    def _dataset_inspection_completed(
        self, modality: str, report: PoolSummary
    ) -> None:
        self._dataset_inspection_workers.pop(modality, None)
        if self._shutdown_requested:
            self._schedule_developer_page_disposal()
            return
        widgets = self._dataset_inspection_widgets.get(modality)
        if widgets is None:
            self._schedule_developer_page_disposal()
            return

        self._dataset_inspection_reports[modality] = report
        status_detail = report.status.value.replace("_", " ").upper()
        if report.errors:
            status_detail += f" — {report.errors[0].message}"
        widgets["status"].setText(status_detail.split(" — ", 1)[0])
        widgets["status"].setToolTip(status_detail)
        if report.total_bytes is None:
            usage = "Usage unavailable"
        else:
            usage = (
                f"{self._format_bytes(report.total_bytes)} / "
                f"{self._format_bytes(report.cap_bytes)} "
                f"({report.usage_fraction:.1%})"
            )
        versions = (
            str(report.version_count)
            if report.version_count is not None
            else "unavailable"
        )
        samples = (
            str(report.sample_count)
            if report.sample_count is not None
            else "unavailable"
        )
        images = (
            str(report.image_count)
            if report.image_count is not None
            else "unavailable"
        )
        detail_summary = (
            f"Configured root: {report.configured_root}\n"
            f"Pool: {report.pool_root}\n"
            f"Storage: {usage} | versions: {versions} | "
            f"samples: {samples} | images: {images}"
        )
        widgets["summary"].setText(
            f"{usage} · {versions} versions · {samples} samples · {images} images"
        )
        widgets["summary"].setToolTip(detail_summary)
        widgets["refresh"].setEnabled(True)
        self._populate_dataset_inspection_versions(modality, report)
        self.statusBar().showMessage(
            f"{modality.replace('_', ' ').title()} inspection: {status_detail}.",
            10000,
        )
        self._schedule_developer_page_disposal()

    def _dataset_inspection_failed(self, failure: tuple) -> None:
        context, message = failure
        modality = context[1] if isinstance(context, tuple) and len(context) > 1 else None
        if not isinstance(modality, str):
            logger.error("Dataset inspection failed with invalid context: %r", failure)
            return
        self._dataset_inspection_workers.pop(modality, None)
        if self._shutdown_requested:
            self._schedule_developer_page_disposal()
            return
        widgets = self._dataset_inspection_widgets.get(modality)
        if widgets is not None:
            widgets["refresh"].setEnabled(True)
            widgets["status"].setText("Scan failed")
            widgets["status"].setToolTip(message)
            widgets["summary"].setText(
                "Inspection did not return a result. The dataset was not treated as empty."
            )
            widgets["versions"].clear()
            widgets["samples"].clear()
            widgets["preview"].set_dataset_image(QPixmap())
            widgets["preview"].setText("No sample preview is available.")
            widgets["details"].setText("No inspection result is available.")
        self.statusBar().showMessage(
            f"{modality.replace('_', ' ').title()} inspection failed: {message}",
            12000,
        )
        self._schedule_developer_page_disposal()

    def _populate_dataset_inspection_versions(
        self, modality: str, report: PoolSummary
    ) -> None:
        widgets = self._dataset_inspection_widgets[modality]
        version_combo = widgets["versions"]
        selected_version, _ = self._dataset_inspection_selection.get(
            modality, (None, None)
        )
        selected_index = 0
        with QSignalBlocker(version_combo):
            version_combo.clear()
            for index, version in enumerate(report.versions):
                version_combo.addItem(
                    f"{version.version} — {version.status.value.replace('_', ' ')}",
                    index,
                )
                if version.version == selected_version:
                    selected_index = index
            if report.versions:
                version_combo.setCurrentIndex(selected_index)
            else:
                version_combo.addItem("No managed versions found")
                version_combo.setEnabled(False)
        if report.versions:
            version_combo.setEnabled(True)
            self._select_dataset_inspection_version(modality, selected_index)
        else:
            widgets["samples"].clear()
            if report.status.value == "missing_root":
                empty_message = "Configured dataset root is missing; contents are unknown."
            elif report.status.value == "missing_pool":
                empty_message = (
                    "Managed pool not created yet. Collect a verified Action group."
                    if modality == "action_group_classifier"
                    else "Managed pool not created yet. Export reviewed frame annotations."
                )
            else:
                empty_message = (
                    "No managed Action samples yet. Review a Clip and collect an "
                    "eligible Action-event crop group."
                    if modality == "action_group_classifier"
                    else "No managed YOLO samples yet. Review frame boxes, then export "
                    "the approved annotations."
                )
            empty_item = QListWidgetItem(empty_message)
            empty_item.setFlags(
                empty_item.flags()
                & ~Qt.ItemFlag.ItemIsEnabled
                & ~Qt.ItemFlag.ItemIsSelectable
            )
            widgets["samples"].addItem(empty_item)
            widgets["preview"].set_dataset_image(QPixmap())
            widgets["preview"].setText(empty_message)
            self._dataset_inspection_selection[modality] = (None, None)
            if report.status.value == "missing_root":
                message = (
                    f"Configured storage root is missing: {report.configured_root}\n"
                    f"Expected managed pool: {report.pool_root}\n"
                    "Managed dataset contents cannot be determined."
                )
            elif report.status.value == "missing_pool":
                message = (
                    f"Configured storage root exists: {report.configured_root}\n"
                    f"Expected managed pool directory is absent: {report.pool_root}\n"
                    "Legacy folders are separate and are not treated as an empty "
                    "managed dataset."
                )
            else:
                message = (
                    "No managed versions were found beneath this pool root.\n"
                    + empty_message
                )
            widgets["details"].setText(message)

    def _select_dataset_inspection_version(self, modality: str, index: int) -> None:
        report = self._dataset_inspection_reports.get(modality)
        widgets = self._dataset_inspection_widgets.get(modality)
        if report is None or widgets is None or index < 0:
            return
        version_index = widgets["versions"].itemData(index)
        if not isinstance(version_index, int) or version_index >= len(report.versions):
            return
        version = report.versions[version_index]
        previous_version, previous_sample = self._dataset_inspection_selection.get(
            modality, (None, None)
        )
        pool_storage = (
            self._format_bytes(report.total_bytes)
            if report.total_bytes is not None
            else "unavailable"
        )
        version_storage = (
            self._format_bytes(version.physical_bytes)
            if version.physical_bytes is not None
            else "unavailable"
        )
        class_distribution = ", ".join(
            f"{name}: {count}"
            for name, count in version.class_distribution.items()
            if count
        ) or "none"
        split_distribution = ", ".join(
            f"{name}: {count}"
            for name, count in version.split_distribution.items()
        ) or "unavailable"
        findings = (
            f"\nVersion findings: {len(version.issues)}"
            + (
                f" ({version.issues[0].code}: {version.issues[0].message})"
                if version.issues
                else ""
            )
        )
        detail_summary = (
            f"Configured root: {report.configured_root}\n"
            f"Pool: {report.pool_root}\n"
            f"Storage: {pool_storage} / "
            f"{self._format_bytes(report.cap_bytes)} | "
            f"versions: {report.version_count} | samples: {report.sample_count} | "
            f"images: {report.image_count}\n"
            f"Selected version: {version.version} — {version.status.value} | "
            f"{version_storage} | "
            f"{version.image_count} images / {version.label_count} labels | "
            f"splits: {split_distribution} | classes: {class_distribution}"
            f"{findings}"
        )
        widgets["summary"].setText(
            f"{version.version} · {version.status.value.replace('_', ' ')} · "
            f"{version.image_count} images · {version_storage}"
        )
        widgets["summary"].setToolTip(detail_summary)
        sample_list = widgets["samples"]
        with QSignalBlocker(sample_list):
            sample_list.clear()
            selected_sample_index = -1
            for sample_index, sample in enumerate(version.samples):
                compact_id = (
                    sample.sample_id
                    if len(sample.sample_id) <= 38
                    else f"{sample.sample_id[:17]}…{sample.sample_id[-17:]}"
                )
                label = f"{compact_id} — {sample.status.value.replace('_', ' ')}"
                if sample.split:
                    label += f" — {sample.split}"
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, sample_index)
                item.setToolTip(
                    f"{sample.sample_id}\n"
                    f"Status: {sample.status.value}\n"
                    f"Split: {sample.split or 'unavailable'}\n"
                    f"Source: {sample.provenance.source_path or 'unavailable'}"
                )
                sample_list.addItem(item)
                if (
                    previous_version == version.version
                    and sample.sample_id == previous_sample
                ):
                    selected_sample_index = sample_index
            if version.samples:
                sample_list.setCurrentRow(
                    selected_sample_index if selected_sample_index >= 0 else 0
                )
            else:
                empty_item = QListWidgetItem(
                    "No samples in this version. Check validation findings."
                )
                empty_item.setFlags(
                    empty_item.flags()
                    & ~Qt.ItemFlag.ItemIsEnabled
                    & ~Qt.ItemFlag.ItemIsSelectable
                )
                sample_list.addItem(empty_item)
                widgets["preview"].set_dataset_image(QPixmap())
                widgets["preview"].setText("No sample image is available.")
                widgets["details"].setText(
                    "This version contains no listed samples. Check its validation findings."
                )
        self._dataset_inspection_selection[modality] = (
            version.version,
            version.samples[
                sample_list.currentRow()
            ].sample_id
            if version.samples and sample_list.currentRow() >= 0
            else None,
        )
        if version.samples:
            self._select_dataset_inspection_sample(
                modality, sample_list.currentRow()
            )

    def _select_dataset_inspection_sample(self, modality: str, row: int) -> None:
        report = self._dataset_inspection_reports.get(modality)
        widgets = self._dataset_inspection_widgets.get(modality)
        if report is None or widgets is None:
            return
        if row < 0:
            widgets["preview"].set_dataset_image(QPixmap())
            widgets["preview"].setText("Select a sample to preview its still image.")
            widgets["details"].setText("No sample selected.")
            return
        version_index = widgets["versions"].currentData()
        version = (
            report.versions[version_index]
            if isinstance(version_index, int)
            and 0 <= version_index < len(report.versions)
            else None
        )
        if version is None or row >= len(version.samples):
            return
        sample = version.samples[row]
        self._dataset_inspection_selection[modality] = (
            version.version,
            sample.sample_id,
        )
        provenance = sample.provenance
        class_map = (
            {class_id: label for label, class_id in ACTION_CLASSES.items()}
            if modality == "action_group_classifier"
            else YOLO_CLASSES
        )
        class_labels = tuple(
            class_map[class_id]
            for class_id in sample.class_ids
            if class_id in class_map
        )
        if modality == "action_group_classifier":
            label_line = (
                f"Action Group label: {class_labels[0]}"
                if len(class_labels) == 1
                else "Action Group label: unavailable or invalid"
            )
        else:
            label_line = (
                "Stored box classes: " + ", ".join(class_labels)
                if class_labels
                else "Stored box classes: none"
            )
        detail_lines = [
            f"Sample: {sample.sample_id}",
            f"Image file: {sample.image_path or 'unavailable'}",
            f"Dataset version: {version.version}",
            f"Version lifecycle: {version.lifecycle.value}",
            f"Version validation status: {version.status.value}",
            f"Status: {sample.status.value}",
            f"Split: {sample.split or 'unavailable'}",
            label_line,
            f"Class IDs: {', '.join(map(str, sample.class_ids)) or 'none'}",
            f"Stored boxes: {sample.bbox_count}",
            f"Label kind: {sample.label_kind}",
            f"Training eligibility: {sample.eligibility}",
            f"Provenance: {provenance.availability}",
            f"Annotation dataset: {provenance.annotation_dataset_id or 'unavailable'}",
            f"Source video: {provenance.source_video_id or 'unavailable'}",
            f"Source path: {provenance.source_path or 'unavailable'}",
            f"Clip: {provenance.clip_id or 'unavailable'}",
            f"Clip revision: {provenance.clip_revision if provenance.clip_revision is not None else 'unavailable'}",
            f"Timestamp / frame: {provenance.timestamp_ms if provenance.timestamp_ms is not None else 'unavailable'} ms / {provenance.frame_index if provenance.frame_index is not None else 'unavailable'}",
            f"Frame annotations: {', '.join(provenance.frame_annotation_ids) or 'unavailable'}",
            f"Annotation origin / review: {provenance.annotation_origin or 'unavailable'} / {provenance.annotation_review_status or 'unavailable'}",
            f"Label files: {', '.join(sample.label_paths) or 'none'}",
        ]
        if sample.issues:
            detail_lines.append("Validation findings:")
            detail_lines.extend(
                f"- {issue.severity.upper()} {issue.code}: {issue.message}"
                for issue in sample.issues
            )
        widgets["details"].setText("\n".join(detail_lines))

        preview = widgets["preview"]
        pixmap = QPixmap(sample.image_path) if sample.image_path else QPixmap()
        if pixmap.isNull():
            preview.set_dataset_image(QPixmap())
            preview.setText("Preview unavailable; see validation findings.")
        else:
            preview.setText("")
            boxes, box_issue = (
                self._read_yolo_preview_boxes(sample)
                if modality == "yolo_action_event"
                else ((), None)
            )
            preview.set_dataset_image(pixmap, boxes)
            if box_issue:
                detail_lines.append(f"Bounding-box overlay unavailable: {box_issue}")
                widgets["details"].setText("\n".join(detail_lines))

    @staticmethod
    def _read_yolo_preview_boxes(
        sample: SampleSummary,
    ) -> tuple[tuple[tuple[str, float, float, float, float], ...], str | None]:
        if not sample.label_paths:
            if sample.bbox_count:
                return (), "stored label file is missing"
            return (), None
        boxes: list[tuple[str, float, float, float, float]] = []
        invalid_rows = 0
        try:
            for label_path in sample.label_paths:
                for line in Path(label_path).read_text(encoding="utf-8").splitlines():
                    fields = line.split()
                    if len(fields) != 5:
                        invalid_rows += 1
                        continue
                    try:
                        class_id = int(fields[0])
                        center_x, center_y, width, height = (
                            float(value) for value in fields[1:]
                        )
                    except ValueError:
                        invalid_rows += 1
                        continue
                    if (
                        class_id not in YOLO_CLASSES
                        or not all(
                            math.isfinite(value)
                            for value in (center_x, center_y, width, height)
                        )
                        or not (0 <= center_x <= 1 and 0 <= center_y <= 1)
                        or not (0 < width <= 1 and 0 < height <= 1)
                        or center_x - width / 2 < 0
                        or center_y - height / 2 < 0
                        or center_x + width / 2 > 1
                        or center_y + height / 2 > 1
                    ):
                        invalid_rows += 1
                        continue
                    boxes.append(
                        (
                            YOLO_CLASSES[class_id],
                            center_x,
                            center_y,
                            width,
                            height,
                        )
                    )
        except (OSError, UnicodeError) as error:
            return (), str(error)
        if invalid_rows:
            return tuple(boxes), f"{invalid_rows} invalid label row(s) were skipped"
        return tuple(boxes), None

    def _selected_annotation_dataset_id(self) -> str | None:
        return self.annotation_dataset_combo.currentData()

    def _selected_clip_id(self) -> str | None:
        return self.workspace.selected_clip_id

    def _selected_suggestion_id(self, model_id: str = "yolo") -> str | None:
        widgets = self._suggestion_widgets.get(model_id)
        if widgets is None:
            return None
        return widgets["combo"].currentData()

    def _report_error(self, title: str, error: Exception) -> None:
        QMessageBox.critical(self, title, str(error))
        self.statusBar().showMessage(f"{title}: {error}", 10000)

    def _load_annotation_datasets(self) -> None:
        datasets = self.database.list_annotation_datasets()
        if not datasets:
            dataset_id = uuid.uuid4().hex
            self.database.create_annotation_dataset(
                dataset_id,
                "Default Annotation Dataset",
                self.taxonomy_version_id,
                status="active",
            )
            datasets = self.database.list_annotation_datasets()
        self.annotation_dataset_combo.blockSignals(True)
        self.annotation_dataset_combo.clear()
        for dataset in datasets:
            self.annotation_dataset_combo.addItem(dataset["name"], dataset["id"])
        default_index = self.annotation_dataset_combo.findText(
            "Default Annotation Dataset"
        )
        if default_index < 0:
            default_index = next(
                (
                    index
                    for index, dataset in enumerate(datasets)
                    if dataset["status"] == "active"
                ),
                0,
            )
        self.annotation_dataset_combo.setCurrentIndex(
            default_index if datasets else -1
        )
        self.annotation_dataset_combo.blockSignals(False)
        self._refresh_annotation_data()

    def _create_annotation_dataset(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        name, accepted = QInputDialog.getText(self, "New Annotation Dataset", "Name")
        if not accepted or not name.strip():
            return
        try:
            dataset_id = uuid.uuid4().hex
            self.database.create_annotation_dataset(
                dataset_id, name.strip(), self.taxonomy_version_id, status="active"
            )
            self._load_annotation_datasets()
            index = self.annotation_dataset_combo.findData(dataset_id)
            self.annotation_dataset_combo.setCurrentIndex(index)
        except (ValueError, sqlite3.Error) as error:
            self._report_error("Could not create Annotation Dataset", error)

    def _refresh_annotation_data(self, *_args) -> None:
        dataset_id = self._selected_annotation_dataset_id()
        clean_startup = self._clean_startup_pending
        previous_source_id = (
            None if clean_startup else self.source_combo.currentData()
        )
        previous_clip_id = None if clean_startup else self._selected_clip_id()
        if not dataset_id:
            self.workspace.set_sources([], select_first=not clean_startup)
            self._refresh_workspace_action_group_assistance(None)
            self._clean_startup_pending = False
            return
        sources = self.database.connection.execute(
            """
            SELECT id, source_path, metadata_json FROM source_videos
            WHERE annotation_dataset_id = ? ORDER BY created_at, id
            """,
            (dataset_id,),
        ).fetchall()
        self._source_metadata = {}
        for source in sources:
            self._source_metadata[source["id"]] = json.loads(source["metadata_json"])
        self.workspace.set_sources(
            [
                {"id": source["id"], "source_path": source["source_path"]}
                for source in sources
            ],
            previous_source_id,
            select_first=not clean_startup,
        )
        self._refresh_workspace_clips(previous_clip_id)
        self._clean_startup_pending = False

    def _source_selected(self, source_id: str) -> None:
        source = self.database.get_source_video(source_id)
        if source is None:
            self._report_error("Could not load source video", ValueError("Source no longer exists."))
            return
        metadata = self._source_metadata.get(source_id)
        if metadata is None:
            metadata = json.loads(source["metadata_json"])
            self._source_metadata[source_id] = metadata
        self.workspace.load_video(source["source_path"], metadata)
        self._refresh_workspace_clips()

    def _refresh_workspace_clips(self, preferred_clip_id: str | None = None) -> None:
        dataset_id = self._selected_annotation_dataset_id()
        source_id = self.source_combo.currentData()
        if not dataset_id or not source_id:
            self.workspace.set_clips([], None, None, 0)
            self._refresh_workspace_action_group_assistance(None)
            return
        source_clips = [
            clip for clip in self.database.list_clips(dataset_id)
            if clip["source_video_id"] == source_id
        ]
        selected_id = preferred_clip_id or self._selected_clip_id()
        if selected_id not in {clip["id"] for clip in source_clips}:
            selected_id = None
        metadata = self._source_metadata.get(source_id, {})
        duration_ms = int(metadata.get("duration_ms") or self.workspace.preview.duration_ms)
        annotation = self.database.latest_annotation(selected_id) if selected_id else None
        self.workspace.set_clips(source_clips, selected_id, annotation, duration_ms)
        self._refresh_workspace_action_group_assistance(selected_id)

    def _thumbnail_for_clip(self, clip: dict) -> Path | None:
        revision = int(clip.get("clip_revision") or 1)
        target = self.thumbnail_directory / f"{clip['id']}-{revision}.jpg"
        return target if target.is_file() else None

    def _queue_thumbnail(self, clip: dict) -> None:
        clip_id = str(clip["id"])
        revision = int(clip.get("clip_revision") or 1)
        key = (clip_id, revision)
        target = self.thumbnail_directory / f"{clip_id}-{revision}.jpg"
        if target.is_file():
            self.workspace.browser.thumbnail_ready(clip_id, revision, target)
            return
        try:
            source = self.database.get_source_video(clip["source_video_id"])
            if source is None:
                raise ValueError(f"Clip {clip_id} has no source video.")
            source_path = Path(source["source_path"]).resolve()
            if not source_path.is_file():
                self.workspace.browser.thumbnail_ready(
                    clip_id, revision, None, error=True
                )
                return
            metadata = self._source_metadata.get(clip["source_video_id"])
            if metadata is None:
                metadata = json.loads(source["metadata_json"])
                self._source_metadata[clip["source_video_id"]] = metadata
            timestamp = (int(clip["start_ms"]) + int(clip["end_ms"])) // 2
            duration_ms = metadata.get("duration_ms")
            source_metadata = metadata
            metadata_path = Path(str(metadata.get("path", ""))).resolve()
            if (
                isinstance(duration_ms, int)
                and duration_ms > 0
                and metadata_path == source_path
                and isinstance(metadata.get("sha256"), str)
            ):
                if timestamp >= duration_ms:
                    timestamp = duration_ms - 1
            else:
                source_metadata = None

            def extract_thumbnail():
                result = self.media.extract_frame(
                    source_path,
                    timestamp,
                    target,
                    source_metadata=source_metadata,
                )
                return {
                    "clip_id": clip_id,
                    "revision": revision,
                    "path": result["output_path"],
                }

            worker = FunctionWorker(
                extract_thumbnail,
                task_context=("thumbnail", clip_id, revision),
            )
            worker.signals.completed.connect(self._thumbnail_completed)
            worker.signals.failed.connect(self._background_failed)
            self._thumbnail_workers[key] = worker
            self._thumbnail_pool.start(worker)
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
            self.workspace.browser.thumbnail_ready(
                clip_id, revision, None, error=True
            )
            self.statusBar().showMessage(
                f"Could not queue thumbnail for clip {clip_id}: {error}", 10000
            )

    def _thumbnail_completed(self, result: dict) -> None:
        clip_id, revision = result["clip_id"], int(result["revision"])
        self._thumbnail_workers.pop((clip_id, revision), None)
        self.workspace.browser.thumbnail_ready(
            clip_id, revision, Path(result["path"])
        )

    def _background_failed(self, failure: tuple) -> None:
        self._schedule_developer_page_disposal()
        context, message = failure
        if self._shutdown_requested:
            if context and context[0] == "proposal" and len(context) > 1:
                generation_id = context[1].get("generation_id")
                if generation_id:
                    try:
                        self._mark_proposal_generation_failed(generation_id, message)
                    except (ValueError, sqlite3.Error):
                        logger.exception(
                            "Could not finalize proposal generation %s during shutdown.",
                            generation_id,
                        )
            if context and context[0] == "thumbnail":
                self._thumbnail_workers.pop((context[1], context[2]), None)
            elif context and context[0] == "inference":
                self._inference_worker = None
            elif context and context[0] == "proposal":
                self._proposal_worker = None
                self._proposal_cancel_event = None
            elif context and context[0] == "import":
                self._import_worker = None
            elif context and context[0] == "clip_export":
                self._export_worker = None
            elif context and context[0] == "training_export":
                self._training_export_worker = None
            elif context and context[0] == "action_collection":
                self._action_collection_worker = None
            elif context and context[0] == "action_status":
                self._action_status_worker = None
            elif context and context[0] == "action_training":
                self._action_training_worker = None
                self._action_training_cancel_event = None
            logger.error(
                "Background task failed during shutdown context=%r: %s",
                context,
                message,
            )
            return
        if context and context[0] == "thumbnail":
            _, clip_id, revision = context
            self._thumbnail_workers.pop((clip_id, revision), None)
            self.workspace.browser.thumbnail_ready(
                clip_id, revision, None, error=True
            )
            self.statusBar().showMessage(
                f"Could not decode thumbnail for clip {clip_id}: {message}", 10000
            )
        elif context and context[0] == "inference":
            self._inference_worker = None
            self.infer_button.setEnabled(True)
            self.infer_position_button.setEnabled(True)
            self._report_error("Could not generate model suggestions", RuntimeError(message))
        elif context and context[0] == "action_collection":
            self._action_collection_worker = None
            clip_id = context[1] if len(context) > 1 else "unknown"
            self._report_error(
                "Could not collect reviewed Action samples",
                RuntimeError(f"Clip {clip_id}: {message}"),
            )
            self._drain_action_collection_queue()
        elif context and context[0] == "action_status":
            self._action_status_worker = None
            self.action_data_refresh_button.setEnabled(True)
            self.action_data_source_combo.setEnabled(True)
            self._action_training_audit_source = None
            self.action_train_button.setEnabled(False)
            self.action_training_status.setText(
                f"Action dataset audit failed: {message}"
            )
            self._report_error("Could not audit Action training data", RuntimeError(message))
            self._drain_action_collection_queue()
        elif context and context[0] == "action_training":
            self._action_training_worker = None
            self._action_training_cancel_event = None
            self.action_cancel_button.setEnabled(False)
            self.action_data_refresh_button.setEnabled(True)
            self.action_data_source_combo.setEnabled(True)
            self.action_train_button.setEnabled(False)
            self._action_training_audit_source = None
            if message.startswith("InterruptedError:"):
                self.action_training_status.setText(
                    "Action candidate training cancelled; no candidate was published."
                )
                self._drain_action_collection_queue()
            else:
                self.action_training_status.setText(
                    f"Action candidate training failed: {message}"
                )
                self._report_error(
                    "Action candidate training failed", RuntimeError(message)
                )
                self._drain_action_collection_queue()
        elif context and context[0] == "proposal":
            request = context[1] if len(context) > 1 else {}
            generation_id = request.get("generation_id")
            if generation_id:
                try:
                    self._mark_proposal_generation_failed(generation_id, message)
                except (ValueError, sqlite3.Error):
                    logger.exception(
                        "Could not mark proposal generation %s as failed.",
                        generation_id,
                    )
            self._proposal_worker = None
            self._proposal_cancel_event = None
            self._proposal_request = None
            self.workspace.set_proposal_generation_active(False)
            self._refresh_workspace_clips()
            self._report_error("AI proposal generation failed", RuntimeError(message))
        elif context and context[0] == "import":
            self._import_worker = None
            self.workspace.import_button.setEnabled(True)
            self._report_error("Could not import video", RuntimeError(message))
        elif context and context[0] in {"clip_export", "training_export"}:
            if context[0] == "clip_export":
                self._export_worker = None
                title = "WebM Clip Export failed"
                if len(context) > 1 and str(context[1]).startswith("batch:"):
                    self.workspace.set_batch_export_state(
                        active=False,
                        message=f"Batch export failed: {message}",
                        failed=True,
                    )
                else:
                    self.workspace.set_save_status(
                        f"Clip export failed: {message}"
                    )
            else:
                self._training_export_worker = None
                title = "Model-specific Dataset Export failed"
            self._set_export_buttons_enabled(True)
            self._report_error(title, RuntimeError(message))

    def _mark_proposal_generation_failed(
        self, generation_id: str, message: str
    ) -> None:
        row = self.database.connection.execute(
            "SELECT status FROM proposal_generation_runs WHERE id = ?",
            (generation_id,),
        ).fetchone()
        if row is None or row["status"] != "running":
            return
        candidate_count = self.database.connection.execute(
            "SELECT COUNT(*) FROM clip_proposal_provenance WHERE generation_id = ?",
            (generation_id,),
        ).fetchone()[0]
        self.database.finish_proposal_generation(
            generation_id,
            "failed",
            int(candidate_count),
            error_message=message,
        )

    def _import_video(self) -> None:
        sample_directory = samples_root()
        if not sample_directory.is_dir():
            sample_directory = sample_directory.parent
        video_filter = "Video files (" + " ".join(
            f"*{suffix}" for suffix in SUPPORTED_VIDEO_SUFFIXES
        ) + ")"
        source_path, _ = QFileDialog.getOpenFileName(
            self, "Import Source Video", str(sample_directory), video_filter
        )
        if not source_path:
            return
        dataset_id = self._selected_annotation_dataset_id()
        if not dataset_id:
            self._report_error(
                "Could not import video", ValueError("Select an Annotation Dataset first.")
            )
            return
        if self._import_worker is not None:
            return

        def import_source():
            worker_database = DatasetDatabase(self.database.db_path)
            try:
                service = AnnotationService(worker_database, self.taxonomy, self.media)
                return service.import_video(dataset_id, source_path)
            finally:
                worker_database.close()

        try:
            worker = FunctionWorker(import_source, task_context=("import",))
            worker.signals.completed.connect(self._video_import_completed)
            worker.signals.failed.connect(self._background_failed)
            self._import_worker = worker
            self.workspace.import_button.setEnabled(False)
            self.statusBar().showMessage(
                f"Reading metadata and hashing {Path(source_path).name} in the background."
            )
            self._media_pool.start(worker)
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
            self._import_worker = None
            self.workspace.import_button.setEnabled(True)
            self._report_error("Could not import video", error)

    def _video_import_completed(self, imported: dict) -> None:
        self._import_worker = None
        self.workspace.import_button.setEnabled(True)
        self._refresh_annotation_data()
        index = self.source_combo.findData(imported["id"])
        if index >= 0:
            self.source_combo.setCurrentIndex(index)
        self.statusBar().showMessage(
            f"Imported {Path(imported['source_path']).name}; source SHA-256 recorded.",
            8000,
        )

    def _confirm_unsaved_draft(self, action: str) -> bool:
        if not self.workspace.inspector.has_unsaved_changes:
            return True
        answer = QMessageBox.question(
            self,
            "Unsaved Clip changes",
            f"There are unsaved changes for this Clip. Save them before {action}?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Cancel,
        )
        if answer == QMessageBox.Cancel:
            return False
        if answer == QMessageBox.Discard:
            self.workspace.inspector.discard_unsaved_changes()
            return True
        if not self.workspace.inspector.save_unsaved_changes():
            self._report_error(
                "Could not save unsaved Clip changes",
                ValueError("The current Clip changes could not be saved."),
            )
            return False
        return True

    def _workspace_clip(self, clip_id: str) -> dict | None:
        dataset_id = self._selected_annotation_dataset_id()
        if not dataset_id:
            return None
        return next(
            (clip for clip in self.database.list_clips(dataset_id) if clip["id"] == clip_id),
            None,
        )

    def _workspace_clip_selected(self, clip_id: str) -> None:
        clip = self._workspace_clip(clip_id)
        if clip is None:
            return
        annotation = self.database.latest_annotation(clip_id)
        duration = self.workspace.preview.duration_ms
        self.workspace.inspector.set_clip(
            clip,
            annotation,
            duration,
            self.maximum_clip_duration_seconds * 1000,
        )
        self.workspace.set_annotation_context(clip, annotation)
        self.workspace.preview.seek_to(int(clip["start_ms"]))
        self._refresh_workspace_action_group_assistance(clip_id)

    def _create_manual_proposal(self, start_ms: int, end_ms: int) -> None:
        try:
            dataset_id = self._selected_annotation_dataset_id()
            source_id = self.source_combo.currentData()
            if not dataset_id or not source_id:
                raise ValueError("Import or select a source video first.")
            from .ui.video_workspace import validate_clip_interval

            validate_clip_interval(
                start_ms,
                end_ms,
                self.workspace.preview.duration_ms,
                self.maximum_clip_duration_seconds * 1000,
            )
            clip = self.annotations.create_clip(
                dataset_id, source_id, start_ms, end_ms
            )
            self._refresh_workspace_clips(clip["id"])
            self.statusBar().showMessage(
                "Manual clip proposal saved; no AI proposal was generated.", 8000
            )
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
            self._report_error("Could not create clip proposal", error)

    def _adjust_workspace_clip(self, clip_id: str, start_ms: int, end_ms: int) -> None:
        try:
            from .ui.video_workspace import validate_clip_interval

            validate_clip_interval(
                start_ms,
                end_ms,
                self.workspace.preview.duration_ms,
                self.maximum_clip_duration_seconds * 1000,
            )
            self.annotations.revise_clip(clip_id, start_ms, end_ms)
            self._refresh_workspace_clips(clip_id)
            self.statusBar().showMessage("Clip boundaries saved as a new revision.", 8000)
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
            self._report_error("Could not adjust clip", error)

    def _set_clip_workflow_status(self, clip_id: str, status: str) -> None:
        try:
            self.database.set_clip_workflow_status(clip_id, status)
            self._refresh_workspace_clips(clip_id)
            self.statusBar().showMessage(f"Clip marked {status}.", 7000)
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
            self._report_error("Could not update clip status", error)

    def _save_workspace_annotation(
        self,
        clip_id: str,
        main_tags: list[dict],
        sub_tags: list[dict],
        modifier_metadata: dict,
    ) -> None:
        try:
            annotation = self.annotations.save_annotation(
                clip_id,
                main_tags,
                sub_tags,
                actor="local_user",
                modifier_metadata=modifier_metadata,
            )
            self._refresh_workspace_clips(clip_id)
            self.workspace.set_save_status(
                f"Saved annotation revision {annotation['revision']} (unverified)."
            )
            self.statusBar().showMessage(
                f"Saved annotation revision {annotation['revision']} (unverified).",
                8000,
            )
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
            self._report_error("Could not save annotation", error)

    def _review_workspace_annotation(self, annotation_id: str, review_status: str) -> None:
        try:
            revised = self.annotations.review_annotation(
                annotation_id, review_status, actor="local_user"
            )
            self._refresh_workspace_clips(revised["clip_id"])
            self.workspace.set_save_status(
                f"Saved revision {revised['revision']} ({revised['review_status']})."
            )
            self.statusBar().showMessage(
                f"Appended {revised['review_status']} annotation revision "
                f"{revised['revision']}.",
                8000,
            )
            if review_status == "verified":
                self._queue_action_sample_collection(revised["clip_id"])
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
            self._report_error("Could not review annotation", error)

    def _refresh_suggestions(
        self, *_args, preferred_suggestion_id: str | None = None
    ) -> None:
        if not self._suggestion_widgets:
            return
        dataset_id = self._selected_annotation_dataset_id()
        suggestions = (
            self.suggestions.list_suggestions(dataset_id) if dataset_id else []
        )
        for model_id, widgets in self._suggestion_widgets.items():
            combo = widgets["combo"]
            matching_suggestions = [
                suggestion
                for suggestion in suggestions
                if suggestion["model_id"] == model_id
            ]
            with QSignalBlocker(combo):
                combo.clear()
                for suggestion in matching_suggestions:
                    decision = suggestion["latest_decision"] or "pending"
                    combo.addItem(
                        f"{suggestion['predicted_label']} "
                        f"({suggestion['confidence']:.3f}) — {decision}",
                        suggestion["id"],
                    )
                if preferred_suggestion_id:
                    preferred_index = combo.findData(preferred_suggestion_id)
                    if preferred_index >= 0:
                        combo.setCurrentIndex(preferred_index)
            self._select_suggestion(model_id, combo.currentIndex())

    def _generate_suggestions(self) -> None:
        self._generate_suggestions_for_timestamp(None)

    def _generate_suggestions_at_annotation_position(self) -> None:
        clip_id = self._selected_clip_id()
        clip = self._workspace_clip(clip_id) if clip_id else None
        if clip is None:
            self._report_error(
                "Could not generate model suggestions",
                ValueError("Select a Clip before sampling the current preview position."),
            )
            return
        if clip["source_video_id"] != self.source_combo.currentData():
            self._report_error(
                "Could not generate model suggestions",
                ValueError(
                    "Select the Clip's source in the Workspace preview before sampling it."
                ),
            )
            return
        timestamp_ms = int(self.workspace.preview.player.position())
        if timestamp_ms < clip["start_ms"] or timestamp_ms >= clip["end_ms"]:
            self._report_error(
                "Could not generate model suggestions",
                ValueError("The Annotation preview position must be inside the selected Clip."),
            )
            return
        self._generate_suggestions_for_timestamp(timestamp_ms)

    def _generate_suggestions_for_timestamp(
        self, timestamp_ms: int | None
    ) -> None:
        try:
            if self.developer_page is None or self.infer_button is None:
                raise ValueError("Enable Developer Mode to generate model suggestions.")
            clip_id = self._selected_clip_id()
            if not clip_id:
                raise ValueError("Select a Clip before generating suggestions.")
            if self._inference_worker is not None:
                return

            def infer():
                from .inference import ModelInferenceService

                worker_database = DatasetDatabase(self.database.db_path)
                try:
                    return ModelInferenceService(
                        worker_database, self.media
                    ).suggest_clip(clip_id, timestamp_ms=timestamp_ms)
                finally:
                    worker_database.close()

            worker = FunctionWorker(infer, task_context=("inference",))
            worker.signals.completed.connect(self._inference_completed)
            worker.signals.failed.connect(self._background_failed)
            self._inference_worker = worker
            self.infer_button.setEnabled(False)
            self.infer_position_button.setEnabled(False)
            self.statusBar().showMessage(
                "Running inference in the background; playback remains available."
            )
            self._inference_pool.start(worker)
        except (ValueError, OSError, RuntimeError, ImportError, sqlite3.Error) as error:
            self._report_error("Could not generate model suggestions", error)

    def _inference_completed(self, result: dict) -> None:
        self._inference_worker = None
        self.infer_button.setEnabled(True)
        self.infer_position_button.setEnabled(True)
        self._refresh_suggestions()
        self._refresh_workspace_action_group_assistance(self._selected_clip_id())
        action_status = ", ".join(
            item["status"] for item in result["action_results"]
        ) or result["action_classifier_mode"]
        self.statusBar().showMessage(
            f"Recorded {result['detection_count']} YOLO detections; "
            f"Action status: {action_status}. Suggestions are unreviewed.",
            12000,
        )
        self._schedule_developer_page_disposal()

    def _action_training_data_source_changed(self, *_args) -> None:
        if self._action_status_worker is not None or self._action_training_worker is not None:
            return
        self._action_training_audit_source = None
        self.action_train_button.setEnabled(False)
        self.action_training_status.setText(
            "Audit the selected source before training."
        )

    def _refresh_action_training_status(self) -> None:
        if self._action_status_worker is not None or self._action_training_worker is not None:
            return
        data_source = self.action_data_source_combo.currentData()
        if data_source not in {"managed", "legacy"}:
            raise ValueError(f"Unknown Action training source: {data_source!r}")
        database_path = self.database.db_path
        dataset_root = self.dataset_storage_root
        quotas = self.config.dataset_quotas

        def audit_action_data():
            worker_database = DatasetDatabase(database_path)
            try:
                report = ActionCNNTrainingService(
                    worker_database,
                    dataset_root,
                    quotas,
                ).validate_training_data(data_source=data_source)
                activation = ActionModelActivationService()
                candidates = activation.list_candidates()
                return {
                    "report": report,
                    "data_source": data_source,
                    "candidates": candidates,
                    "active_state": activation.active_state(),
                }
            finally:
                worker_database.close()

        worker = FunctionWorker(
            audit_action_data,
            task_context=("action_status",),
        )
        worker.signals.completed.connect(self._action_training_status_completed)
        worker.signals.failed.connect(self._background_failed)
        self._action_status_worker = worker
        self.action_data_refresh_button.setEnabled(False)
        self.action_data_source_combo.setEnabled(False)
        source_label = (
            "managed Action manifests and provenance"
            if data_source == "managed"
            else "legacy ImageFolder files, labels, and splits"
        )
        self.action_training_status.setText(f"Auditing {source_label}…")
        self._action_pool.start(worker)

    def _action_training_status_completed(self, result: dict) -> None:
        self._action_status_worker = None
        self.action_data_refresh_button.setEnabled(True)
        self.action_data_source_combo.setEnabled(True)
        report = result["report"]
        data_source = result["data_source"]
        self._action_training_audit_source = data_source
        counts = "; ".join(
            f"{label}: {counts['train']} train / {counts['validation']} validation"
            for label, counts in report["class_counts"].items()
        )
        reasons = report["training_readiness_reasons"]
        if data_source == "legacy":
            status = (
                f"Legacy ImageFolder: {report['sample_count']} usable sample(s); "
                "Train/Validation split preserved. Source-video provenance is "
                f"{'available' if report['source_video_provenance_available'] else 'unavailable'}. "
                f"{counts}"
            )
        else:
            status = (
                f"{report['sample_count']} current samples across "
                f"{report['source_split_count']} source videos. {counts}"
            )
        if data_source == "managed" and report["stale_sample_count"]:
            status += (
                f" {report['stale_sample_count']} historical sample(s) are excluded "
                "because their Clip/annotation revision is no longer current."
            )
        if reasons:
            status += " Training blocked: " + " ".join(reasons)
        else:
            status += " Training data is ready."
        self.action_training_status.setText(status)
        self.action_train_button.setEnabled(report["training_ready"])
        self._populate_action_candidates(
            result["candidates"], result["active_state"]
        )
        self._drain_action_collection_queue()
        self._schedule_developer_page_disposal()

    def _populate_action_candidates(
        self, candidates: list[dict], active_state: dict | None
    ) -> None:
        with QSignalBlocker(self.action_candidate_combo):
            self.action_candidate_combo.clear()
            for candidate in candidates:
                validation = candidate.get("validation", {})
                metrics = validation.get("metrics", {})
                accuracy = metrics.get("validation_accuracy")
                label = candidate["candidate_id"][:12]
                if isinstance(accuracy, (int, float)):
                    label += f" | validation accuracy {accuracy:.1%}"
                self.action_candidate_combo.addItem(label, candidate["candidate_id"])
        self._action_candidates = {
            candidate["candidate_id"]: candidate for candidate in candidates
        }
        self._action_active_candidate_id = (
            active_state.get("candidate_id")
            if active_state and active_state.get("active_model") == "candidate"
            else None
        )
        self.action_restore_button.setEnabled(
            self._action_active_candidate_id is not None
        )
        self._action_candidate_selected(self.action_candidate_combo.currentIndex())

    def _action_candidate_selected(self, index: int) -> None:
        candidate_id = self.action_candidate_combo.itemData(index) if index >= 0 else None
        candidate = getattr(self, "_action_candidates", {}).get(candidate_id)
        if candidate is None:
            self.action_candidate_details.setText("No Action candidate selected.")
            self.action_activate_button.setEnabled(False)
            return
        validation = candidate.get("validation", {})
        metrics = validation.get("metrics", {})
        data_source = candidate.get("dataset_source", "managed")
        source_details = (
            "Legacy ImageFolder (source-video provenance unavailable)"
            if data_source == "legacy"
            else f"{candidate.get('source_group_count', 0)} source group(s)"
        )
        self.action_candidate_details.setText(
            f"Created: {candidate.get('created_at', 'unknown')} | "
            f"Samples: {candidate.get('sample_count', 0)} | "
            f"Data source: {source_details} | "
            f"Validation accuracy: {metrics.get('validation_accuracy', 'n/a')} | "
            f"ECE: {validation.get('calibration', {}).get('expected_calibration_error_10_bins', 'n/a')} | "
            f"Candidate: {candidate_id}"
        )
        self.action_activate_button.setEnabled(
            validation.get("status") == "completed"
            and validation.get("all_classes_train_and_validation") is True
            and candidate_id != getattr(self, "_action_active_candidate_id", None)
        )

    def _train_action_candidate(self) -> None:
        if self._action_training_worker is not None or self._action_status_worker is not None:
            return
        data_source = self.action_data_source_combo.currentData()
        if data_source != self._action_training_audit_source:
            self._report_error(
                "Could not train Action candidate",
                ValueError("Audit the selected data source before training."),
            )
            return
        epochs = self.action_train_epochs.value()
        database_path = self.database.db_path
        dataset_root = self.dataset_storage_root
        quotas = self.config.dataset_quotas
        cancel_event = threading.Event()
        self._action_training_cancel_event = cancel_event

        def train_action_candidate(*, progress_callback):
            worker_database = DatasetDatabase(database_path)
            try:
                service = ActionCNNTrainingService(
                    worker_database,
                    dataset_root,
                    quotas,
                )
                return service.train_candidate(
                    data_source=data_source,
                    epochs=epochs,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                )
            finally:
                worker_database.close()

        worker = FunctionWorker(
            train_action_candidate,
            task_context=("action_training",),
            with_progress=True,
        )
        worker.signals.completed.connect(self._action_candidate_training_completed)
        worker.signals.failed.connect(self._background_failed)
        worker.signals.progress.connect(self._action_candidate_training_progress)
        self._action_training_worker = worker
        self.action_train_button.setEnabled(False)
        self.action_data_source_combo.setEnabled(False)
        self.action_cancel_button.setEnabled(True)
        self.action_data_refresh_button.setEnabled(False)
        self.action_training_status.setText("Training a candidate on CPU; the active model is unchanged.")
        self._action_pool.start(worker)

    def _cancel_action_training(self) -> None:
        if self._action_training_cancel_event is not None:
            self._action_training_cancel_event.set()
            self.action_cancel_button.setEnabled(False)
            self.action_training_status.setText(
                "Cancellation requested; the current CPU epoch will finish before stopping."
            )

    def _action_candidate_training_progress(self, progress: dict) -> None:
        self.action_training_status.setText(
            f"Training epoch {progress['epoch']}: "
            f"train accuracy {progress['train_accuracy']:.1%}; "
            f"validation accuracy {progress['validation_accuracy']:.1%}."
        )

    def _action_candidate_training_completed(self, result: dict) -> None:
        self._action_training_worker = None
        self._action_training_cancel_event = None
        self.action_data_source_combo.setEnabled(True)
        self.action_cancel_button.setEnabled(False)
        self.action_data_refresh_button.setEnabled(True)
        self.action_training_status.setText(
            f"Candidate {result['candidate_id']} created; "
            f"validation accuracy {result['metrics']['validation_accuracy']:.1%}. "
            "The active model was not changed."
        )
        self._refresh_action_training_status()
        self._drain_action_collection_queue()
        self._schedule_developer_page_disposal()

    def _activate_action_candidate(self) -> None:
        candidate_id = self.action_candidate_combo.currentData()
        if not candidate_id:
            self._report_error(
                "Could not activate Action candidate",
                ValueError("Select a validated Action candidate first."),
            )
            return
        candidate = getattr(self, "_action_candidates", {}).get(candidate_id, {})
        metrics = candidate.get("validation", {}).get("metrics", {})
        answer = QMessageBox.question(
            self,
            "Activate Action CNN candidate",
            (
                f"Activate candidate {candidate_id}?\n\n"
                f"Source-level validation accuracy: "
                f"{metrics.get('validation_accuracy', 'n/a')}\n\n"
                "The candidate checkpoint and class map are immutable. The existing "
                "checkpoint is retained and recorded in activation history."
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        try:
            state = ActionModelActivationService().activate(candidate_id)
            self.action_training_status.setText(
                f"Activated Action candidate {state['candidate_id']}. "
                "The previous checkpoint remains preserved."
            )
            self.statusBar().showMessage(
                f"Activated Action CNN candidate {state['candidate_id']}.", 10000
            )
        except (OSError, ValueError, RuntimeError) as error:
            self._report_error("Could not activate Action candidate", error)
            return
        self._refresh_action_training_status()

    def _restore_shipped_action_model(self) -> None:
        answer = QMessageBox.question(
            self,
            "Restore shipped Action model",
            (
                "Stop using the activated candidate and restore the shipped Action "
                "checkpoint and class map? The candidate files will be retained and "
                "the activation change will be recorded."
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        try:
            ActionModelActivationService().deactivate()
            self.action_training_status.setText(
                "Restored the shipped Action model; candidate artifacts and activation "
                "history remain preserved."
            )
            self.statusBar().showMessage("Restored the shipped Action model.", 10000)
        except (OSError, ValueError, RuntimeError) as error:
            self._report_error("Could not restore the shipped Action model", error)
            return
        self._refresh_action_training_status()

    def _select_suggestion(self, model_id: str, *_args) -> None:
        widgets = self._suggestion_widgets.get(model_id)
        if widgets is None:
            return
        suggestion_id = self._selected_suggestion_id(model_id)
        if not suggestion_id:
            widgets["details"].setText("No suggestion selected.")
            widgets["corrected_label"].clear()
            corrected_bbox = widgets["corrected_bbox"]
            if corrected_bbox is not None:
                corrected_bbox.clear()
            if model_id == "action":
                self._apply_action_group_candidates(None)
            return
        row = self.database.connection.execute(
            """
            SELECT s.*, d.decision AS latest_decision,
                   d.final_label AS latest_final_label
            FROM model_suggestions AS s
            LEFT JOIN model_suggestion_decisions AS d
              ON d.suggestion_id = s.id
             AND d.revision = (
                 SELECT MAX(revision) FROM model_suggestion_decisions
                 WHERE suggestion_id = s.id
             )
            WHERE s.id = ?
            """,
            (suggestion_id,),
        ).fetchone()
        if row is None:
            widgets["details"].setText("Suggestion no longer exists.")
            if model_id == "action":
                self._apply_action_group_candidates(None)
            return
        suggestion = dict(row)
        if suggestion["model_id"] != model_id:
            widgets["details"].setText(
                "The selected suggestion belongs to a different model workspace."
            )
            return
        decision = suggestion["latest_decision"] or "pending"
        widgets["details"].setText(
            f"Model: {suggestion['model_id']} / {suggestion['model_version']}\n"
            f"Checkpoint: {suggestion['checkpoint_ref']}\n"
            f"Source: {suggestion['source_video_id']} at {suggestion['timestamp_ms']} ms\n"
            f"Task: {suggestion['task']}; predicted: {suggestion['predicted_label']}; "
            f"confidence: {suggestion['confidence']:.3f}\n"
            f"Inference mode: {suggestion['inference_mode']}; decision: {decision}\n"
            f"Crop provenance: {suggestion['crop_metadata_json']}"
        )
        widgets["corrected_label"].setText(
            suggestion["latest_final_label"] or suggestion["predicted_label"]
        )
        corrected_bbox = widgets["corrected_bbox"]
        if corrected_bbox is not None:
            corrected_bbox.setText(suggestion["bbox_json"] or "")
        if model_id == "action":
            self._apply_action_group_candidates(suggestion)

    def _refresh_workspace_action_group_assistance(
        self, clip_id: str | None
    ) -> None:
        dataset_id = self._selected_annotation_dataset_id()
        if not dataset_id or not clip_id:
            self._apply_action_group_candidates(None)
            return
        suggestion = next(
            (
                item
                for item in reversed(self.suggestions.list_suggestions(dataset_id))
                if item["clip_id"] == clip_id
                and item["model_id"] == "action"
                and item["task"] == "action_group"
            ),
            None,
        )
        self._apply_action_group_candidates(suggestion)

    def _apply_action_group_candidates(
        self, suggestion: dict | None
    ) -> None:
        editor = self.workspace.inspector.annotation_editor
        if (
            suggestion is None
            or suggestion["model_id"] != "action"
            or suggestion["task"] != "action_group"
        ):
            editor.set_action_group_candidates(None)
            return
        if suggestion["clip_id"] != self._selected_clip_id():
            editor.set_action_group_candidates(
                None,
                message=(
                    "Select this suggestion's Clip to filter its Main Tag candidates; "
                    "all Main Tags remain available."
                ),
            )
            return
        decision = suggestion["latest_decision"] or "pending"
        if decision == "rejected":
            editor.set_action_group_candidates(
                None,
                message="Action Group suggestion rejected; all Main Tags remain available.",
            )
            return
        model_class = (
            suggestion["latest_final_label"]
            if decision == "corrected"
            else suggestion["predicted_label"]
        )
        try:
            if self._action_group_candidates is None:
                self._action_group_candidates = (
                    load_action_group_main_tag_candidates(self.taxonomy)
                )
            candidates = self._action_group_candidates.get(model_class)
        except (OSError, ValueError):
            logger.exception("Could not load Action Group candidate mapping.")
            editor.set_action_group_candidates(
                None,
                message=(
                    "Action Group candidates are unavailable because the owner-supplied "
                    "mapping could not be validated. All Main Tags remain available."
                ),
            )
            return
        if candidates is None:
            editor.set_action_group_candidates(
                None,
                message=(
                    f"No approved Main Tag mapping exists for {model_class!r}; "
                    "all Main Tags remain available."
                ),
            )
            return
        editor.set_action_group_candidates(
            model_class,
            candidates,
            confidence=float(suggestion["confidence"]),
            decision=decision,
        )

    def _decide_suggestion(self, decision: str, model_id: str = "action") -> None:
        try:
            widgets = self._suggestion_widgets.get(model_id)
            if widgets is None:
                raise ValueError(f"{model_id} suggestions are not available.")
            suggestion_id = self._selected_suggestion_id(model_id)
            if not suggestion_id:
                raise ValueError("Select a model suggestion first.")
            corrected_bbox = widgets["corrected_bbox"]
            result = self.suggestions.decide(
                suggestion_id,
                decision,
                actor="local_user",
                corrected_label=(
                    widgets["corrected_label"].text().strip() or None
                ),
                corrected_bbox_xyxy=(
                    json.loads(corrected_bbox.text())
                    if corrected_bbox is not None
                    and corrected_bbox.text().strip()
                    else None
                ),
            )
            self._refresh_suggestions(preferred_suggestion_id=suggestion_id)
            if model_id == "action":
                self._refresh_workspace_action_group_assistance(
                    self._selected_clip_id()
                )
            self.statusBar().showMessage(
                f"Recorded {result['decision']} suggestion decision.", 8000
            )
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
            self._report_error("Could not record suggestion decision", error)

    def _accept_suggestion(self, model_id: str = "action") -> None:
        self._decide_suggestion("accepted", model_id)

    def _reject_suggestion(self, model_id: str = "action") -> None:
        self._decide_suggestion("rejected", model_id)

    def _correct_suggestion(self, model_id: str = "action") -> None:
        self._decide_suggestion("corrected", model_id)

    def _verify_suggestion_detection(self) -> None:
        try:
            suggestion_id = self._selected_suggestion_id("yolo")
            if not suggestion_id:
                raise ValueError("Select a model suggestion first.")
            annotation = self.database.connection.execute(
                """
                SELECT fa.id, fa.review_status, fa.clip_id, fa.class_code
                FROM frame_annotations AS fa
                WHERE fa.source_suggestion_id = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM frame_annotations AS child
                      WHERE child.supersedes_id = fa.id
                  )
                ORDER BY fa.created_at DESC LIMIT 1
                """,
                (suggestion_id,),
            ).fetchone()
            if annotation is None:
                raise ValueError("This suggestion has no accepted or corrected detection to verify.")
            revised = self.suggestions.review_frame_annotation(
                annotation["id"], "verified", actor="local_user"
            )
            self.statusBar().showMessage(
                f"Appended verified frame-label revision {revised['id']}.", 8000
            )
            if annotation["class_code"] == "action_event":
                self._queue_action_sample_collection(annotation["clip_id"])
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
            self._report_error("Could not verify detection", error)

    def _queue_action_sample_collection(self, clip_id: str) -> None:
        self._action_collection_pending.add(clip_id)
        self._drain_action_collection_queue()

    def _drain_action_collection_queue(self) -> None:
        if (
            self._action_collection_worker is not None
            or self._action_status_worker is not None
            or self._action_training_worker is not None
            or not self._action_collection_pending
        ):
            return
        clip_id = self._action_collection_pending.pop()
        database_path = self.database.db_path
        dataset_root = self.dataset_storage_root
        quotas = self.config.dataset_quotas

        def collect_action_samples():
            worker_database = DatasetDatabase(database_path)
            try:
                return ActionSampleCollectionService(
                    worker_database,
                    MediaService(),
                    dataset_root,
                    quotas,
                ).collect_clip(clip_id)
            finally:
                worker_database.close()

        worker = FunctionWorker(
            collect_action_samples,
            task_context=("action_collection", clip_id),
        )
        worker.signals.completed.connect(self._action_sample_collection_completed)
        worker.signals.failed.connect(self._background_failed)
        self._action_collection_worker = worker
        self.statusBar().showMessage(
            "Checking verified Action Event frames for a complete training evidence group."
        )
        self._action_pool.start(worker)

    def _set_export_buttons_enabled(self, enabled: bool) -> None:
        self.export_clip_button.setEnabled(enabled)
        if self.export_training_button is not None:
            self.export_training_button.setEnabled(enabled)

    def _action_sample_collection_completed(self, result: dict) -> None:
        self._action_collection_worker = None
        status = result.get("status")
        if status == "collected":
            message = (
                f"Collected {result['sample_count']} reviewed Action crops "
                f"for {result['action_class']} in "
                f"{', '.join(result['versions'])}."
            )
            if self.developer_mode and self.developer_page is not None:
                self.action_training_status.setText(message)
                self._refresh_action_training_status()
            else:
                self.statusBar().showMessage(message, 10000)
        elif status == "already_collected":
            message = "Verified Action evidence is already collected."
            self.statusBar().showMessage(message, 10000)
        elif status == "quota_limited":
            message = (
                "Action training evidence was not collected: "
                f"{result.get('reason', 'dataset quota reached')}."
            )
            self.statusBar().showMessage(message, 10000)
        else:
            message = (
                "Action training evidence not collected: "
                f"{result.get('reason', 'unknown reason')}."
            )
            self.statusBar().showMessage(message, 10000)
        if status in {"collected", "already_collected"}:
            self._refresh_managed_action_dataset_views()
        self._drain_action_collection_queue()

    def _refresh_managed_action_dataset_views(self) -> None:
        if self.developer_mode and self.developer_page is not None:
            self._refresh_action_training_status()
        if "action_group_classifier" in self._dataset_inspection_widgets:
            self._refresh_dataset_inspection("action_group_classifier")

    def _export_selected_clips(self, clip_ids: list[str]) -> None:
        if self._export_worker is not None or self._training_export_worker is not None:
            return
        if not self._confirm_unsaved_draft("batch export"):
            return
        if not clip_ids:
            self._report_error(
                "Could not export Clips",
                ValueError("Select one or more Clips for batch export."),
            )
            return
        destination = QFileDialog.getExistingDirectory(
            self,
            f"Select export folder for {len(clip_ids)} selected Clips",
            str(Path.home()),
        )
        if not destination:
            return
        feeds_destination = str(Path(destination) / "feeds")
        database_path = self.database.db_path

        def export_selected_clips(*, progress_callback):
            worker_database = DatasetDatabase(database_path)
            try:
                def collect_action_snapshot(snapshot):
                    return ActionSampleCollectionService(
                        worker_database,
                        MediaService(),
                        dataset_root=self.dataset_storage_root,
                        quotas=self.config.dataset_quotas,
                    ).collect_clip(snapshot.clip_id, snapshot=snapshot)
                return ClipWebMExportService(
                    worker_database,
                    MediaService(),
                    action_collection_callback=collect_action_snapshot,
                ).export_many(
                    clip_ids,
                    destination,
                    progress_callback=progress_callback,
                )
            finally:
                worker_database.close()

        worker = FunctionWorker(
            export_selected_clips,
            task_context=("clip_export", f"batch:{','.join(clip_ids[:8])}"),
            with_progress=True,
        )
        worker.signals.completed.connect(self._batch_export_completed)
        worker.signals.failed.connect(self._background_failed)
        worker.signals.progress.connect(
            self.workspace.set_batch_export_progress
        )
        self._export_worker = worker
        self._set_export_buttons_enabled(False)
        self.workspace.set_batch_export_state(
            active=True,
            message=(
                f"Exporting {len(clip_ids)} selected Clips to {feeds_destination}..."
            ),
        )
        self.statusBar().showMessage(
            f"Exporting {len(clip_ids)} selected Clips to {feeds_destination} in the background."
        )
        self._export_pool.start(worker)

    def _export_clip(self) -> None:
        if self._export_worker is not None or self._training_export_worker is not None:
            return
        if not self._confirm_unsaved_draft("export"):
            return
        clip_id = self._selected_clip_id()
        if not clip_id:
            self._report_error("Could not export Clip", ValueError("Select a Clip first."))
            return
        destination = QFileDialog.getExistingDirectory(
            self, "Select export folder for the selected Clip", str(Path.home())
        )
        if not destination:
            return
        feeds_destination = str(Path(destination) / "feeds")
        database_path = self.database.db_path

        def export_clip():
            worker_database = DatasetDatabase(database_path)
            try:
                def collect_action_snapshot(snapshot):
                    return ActionSampleCollectionService(
                        worker_database,
                        MediaService(),
                        dataset_root=self.dataset_storage_root,
                        quotas=self.config.dataset_quotas,
                    ).collect_clip(snapshot.clip_id, snapshot=snapshot)
                return ClipWebMExportService(
                    worker_database,
                    MediaService(),
                    action_collection_callback=collect_action_snapshot,
                ).export_many([clip_id], destination)
            finally:
                worker_database.close()

        worker = FunctionWorker(
            export_clip, task_context=("clip_export", clip_id)
        )
        worker.signals.completed.connect(self._clip_export_completed)
        worker.signals.failed.connect(self._background_failed)
        self._export_worker = worker
        self._set_export_buttons_enabled(False)
        self.statusBar().showMessage(
            f"Exporting the selected Clip to {feeds_destination} in the background."
        )
        self._export_pool.start(worker)

    def _batch_export_completed(self, result: dict) -> None:
        self._export_worker = None
        self._set_export_buttons_enabled(True)
        failure_count = int(result.get("failure_count", 0))
        success_count = int(result.get("success_count", 0))
        manifest_path = result.get("manifest_path")
        message = (
            f"Batch export complete: {success_count} exported, {failure_count} failed. "
            f"Manifest: {manifest_path}"
            if manifest_path
            else f"Batch export complete: {success_count} exported, {failure_count} failed."
        )
        if failure_count:
            failures = result.get("failures", [])
            failure_summary = "; ".join(
                f"{item.get('clip_id')}: {item.get('reason')}"
                for item in failures
            )
            message += f" Failures: {failure_summary}"
        if result.get("results"):
            message += " Per-model collection details are shown in the results dialog."
        self.workspace.set_batch_export_state(
            active=False,
            message=message,
            failed=bool(failure_count),
        )
        self.statusBar().showMessage(message, 12000)
        exported_results = result.get("results", [])
        if any(
            (exported.get("collection") or {}).get("status")
            in {"collected", "already_collected"}
            and (exported.get("collection") or {}).get("persistence_verified") is True
            for exported in exported_results
        ):
            self._refresh_managed_action_dataset_views()
        self._show_export_collection_results(
            exported_results,
            export_success_count=success_count,
            export_failure_count=failure_count,
            manifest_path=manifest_path,
        )

    def _clip_export_completed(self, result: dict) -> None:
        self._export_worker = None
        self._set_export_buttons_enabled(True)
        if int(result.get("success_count", 0)) != 1:
            failures = result.get("failures", [])
            reason = failures[0].get("reason") if failures else "No export result was returned."
            message = f"Clip export failed: {reason}"
            self.workspace.set_save_status(message)
            self.statusBar().showMessage(message, 15000)
            return
        exported = result["results"][0]
        collection = exported.get("collection") or {}
        collection_status = collection.get("status", "not_attempted")
        persistence_verified = collection.get("persistence_verified") is True
        if collection_status == "collected" and persistence_verified:
            collection_message = f" CNN collected {collection.get('sample_count', 0)} crops."
        elif collection_status == "already_collected" and persistence_verified:
            collection_message = " CNN evidence was already collected."
        elif collection_status in {"collected", "already_collected"}:
            collection_message = (
                " CNN collection could not be verified; no sample count is reported."
            )
        elif collection_status in {"waiting", "ineligible"}:
            collection_message = (
                f" CNN collection skipped: "
                f"{collection.get('reason', collection_status)}."
            )
        elif collection_status == "failed":
            collection_message = (
                f" CNN collection failed: {collection.get('reason', 'unknown reason')}."
            )
        elif collection_status == "quota_limited":
            collection_message = (
                " CNN collection limited by dataset quota: "
                f"{collection.get('reason', 'quota reached')}."
            )
        else:
            collection_message = ""
        message = (
            f"Clip exported: {exported['path']} "
            f"(manifest: {result['manifest_path']})"
            f"{collection_message}"
        )
        self.workspace.set_save_status(message)
        self.statusBar().showMessage(message, 12000)
        if collection_status in {"collected", "already_collected"} and persistence_verified:
            self._refresh_managed_action_dataset_views()
        self._show_export_collection_results(
            [exported],
            export_success_count=1,
            export_failure_count=0,
            manifest_path=result.get("manifest_path"),
        )

    @staticmethod
    def _format_export_collection_results(
        exported_results: list[dict[str, Any]],
        *,
        export_success_count: int,
        export_failure_count: int,
        manifest_path: str | None,
    ) -> tuple[str, str]:
        collections = [
            item.get("collection")
            if isinstance(item.get("collection"), dict)
            else {"status": "not_attempted"}
            for item in exported_results
        ]
        attempted = [
            item for item in collections
            if item.get("status") != "not_attempted"
        ]
        lines = [
            f"Video export: {export_success_count} succeeded, "
            f"{export_failure_count} failed."
        ]
        if manifest_path:
            lines.append(f"Manifest: {manifest_path}")
        lines.extend(("", "YOLO"))
        lines.append(
            "Collection not attempted. Exporting clips does not add YOLO samples; "
            "use the reviewed-frame YOLO dataset export."
        )
        lines.extend(("", "CNN Action"))
        if not attempted:
            lines.append(
                "Collection not attempted; sample counts are unavailable."
            )
        else:
            added = sum(
                int(item.get("sample_count", 0) or 0)
                for item in attempted
                if item.get("status") == "collected"
                and item.get("persistence_verified") is True
            )
            already = sum(
                int(
                    item.get(
                        "already_present_count",
                        item.get("sample_count", 0),
                    ) or 0
                )
                for item in attempted
                if item.get("status") == "already_collected"
                and item.get("persistence_verified") is True
            )
            already += sum(
                int(item.get("already_present_count", 0) or 0)
                for item in attempted
                if item.get("status") == "collected"
                and item.get("persistence_verified") is True
            )
            waiting = sum(
                item.get("status") == "waiting" for item in attempted
            )
            ineligible = sum(
                item.get("status") == "ineligible" for item in attempted
            )
            failed = sum(
                item.get("status") == "failed" for item in attempted
            )
            quota_limited = sum(
                item.get("status") == "quota_limited" for item in attempted
            )
            persistence_unverified = sum(
                item.get("status") in {"collected", "already_collected"}
                and item.get("persistence_verified") is not True
                for item in attempted
            )
            lines.append(f"Samples added: {added}")
            lines.append(f"Samples already present: {already}")
            if waiting:
                lines.append(
                    f"Waiting for completion: {waiting} clip(s); no samples committed."
                )
            if ineligible:
                lines.append(f"Rejected as ineligible: {ineligible} clip(s).")
            if failed:
                lines.append(f"Collection failed: {failed} clip(s).")
            if quota_limited:
                lines.append(f"Quota-limited: {quota_limited} clip(s).")
            if persistence_unverified:
                lines.append(
                    "Persistence unverified: "
                    f"{persistence_unverified} clip(s); not counted as collected."
                )
            reasons = sorted({
                str(item.get("reason"))
                for item in attempted
                if item.get("reason")
            })
            if reasons:
                lines.append("Reason: " + "; ".join(reasons))
        lines.extend(
            (
                "",
                "Corruption State",
                "Automatic collection is not supported: person/face/crop association "
                "is not implemented.",
            )
        )
        diagnostics = json.dumps(
            [
                {
                    "clip_id": exported.get("clip_id"),
                    "final_tag": exported.get("final_tag"),
                    "collection": collection,
                }
                for exported, collection in zip(exported_results, collections)
            ],
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        return "\n".join(lines), diagnostics

    def _show_export_collection_results(
        self,
        exported_results: list[dict[str, Any]],
        *,
        export_success_count: int,
        export_failure_count: int,
        manifest_path: str | None,
    ) -> None:
        summary, diagnostics = self._format_export_collection_results(
            exported_results,
            export_success_count=export_success_count,
            export_failure_count=export_failure_count,
            manifest_path=manifest_path,
        )
        dialog = QMessageBox(
            QMessageBox.Icon.Information,
            "Export and training collection results",
            summary,
            QMessageBox.StandardButton.Ok,
            self,
        )
        dialog.setDetailedText(diagnostics)
        dialog.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._export_results_dialog = dialog
        dialog.finished.connect(
            lambda _result, current=dialog: (
                setattr(self, "_export_results_dialog", None)
                if self._export_results_dialog is current
                else None
            )
        )
        dialog.open()

    def _create_training_dataset(self) -> None:
        try:
            dataset_id = self._selected_annotation_dataset_id()
            target_id = self.target_combo.currentData()
            if not dataset_id or not target_id:
                raise ValueError("Select an Annotation Dataset and Model Target.")
            training_id = uuid.uuid4().hex
            created = self.training_exporter.create_dataset(
                training_id,
                self.training_name.text().strip() or "Training Dataset",
                target_id,
                dataset_id,
                training_config={"epochs": self.epochs.value(), "split_ratio": 0.8},
            )
            self._refresh_training_datasets()
            if self.training_dataset_combo is not None:
                self.training_dataset_combo.setCurrentIndex(
                    self.training_dataset_combo.findData(created["id"])
                )
            self.statusBar().showMessage(
                "Training Dataset created separately; no model was trained.", 8000
            )
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
            self._report_error("Could not create Training Dataset", error)

    def _list_training_datasets(self) -> list[dict]:
        dataset_id = self._selected_annotation_dataset_id()
        if not dataset_id:
            return []
        return [
            dataset
            for dataset in self.database.list_training_datasets()
            if dataset["annotation_dataset_id"] == dataset_id
        ]

    def _refresh_training_datasets(self) -> None:
        combo = self.training_dataset_combo
        if combo is None:
            return
        combo.clear()
        for dataset in self._list_training_datasets():
            combo.addItem(dataset["name"], dataset["id"])

    def _export_training_dataset(self) -> None:
        if self._export_worker is not None or self._training_export_worker is not None:
            return
        if self.training_dataset_combo is None:
            self.statusBar().showMessage(
                "Open the Developer YOLO Tools page to select a Training Dataset.",
                8000,
            )
            return
        training_id = self.training_dataset_combo.currentData()
        if not training_id:
            self._report_error(
                "Could not export Training Dataset",
                ValueError("Create or select a Training Dataset first."),
            )
            return
        try:
            plan = self.training_exporter.managed_export_plan(
                str(training_id), self.dataset_storage_root
            )
            approve_version = False
            if plan["approval_required"]:
                answer = QMessageBox.question(
                    self,
                    "Create next dataset version?",
                    f"{plan['task']}/{plan['version']} does not exist. Create it now? "
                    "Existing versions will remain unchanged.",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if answer != QMessageBox.Yes:
                    return
                approve_version = True
            eligibility = {
                "origins": [
                    "user_created", "user_corrected", "ai_accepted_by_user"
                ],
                "review_statuses": self.eligibility_combo.currentData(),
            }
            database_path = self.database.db_path
            dataset_root = self.dataset_storage_root
            quota = DatasetQuota.from_mapping(
                self.config.dataset_quotas[plan["task"]]
            )

            def export_training_dataset():
                worker_database = DatasetDatabase(database_path)
                try:
                    return TrainingDatasetService(
                        worker_database, self.taxonomy, MediaService()
                    ).export_managed(
                        training_id,
                        dataset_root,
                        quota=quota,
                        version_approved=approve_version,
                        eligibility=eligibility,
                    )
                finally:
                    worker_database.close()

            worker = FunctionWorker(
                export_training_dataset,
                task_context=("training_export", str(plan["destination"])),
            )
            worker.signals.completed.connect(self._training_export_completed)
            worker.signals.failed.connect(self._background_failed)
            self._training_export_worker = worker
            self._set_export_buttons_enabled(False)
            self.statusBar().showMessage(
                f"Preparing {plan['task']}/{plan['version']} in the background."
            )
            self._export_pool.start(worker)
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
            self._report_error("Model-specific Dataset Export failed", error)

    def _training_export_completed(self, result: object) -> None:
        try:
            if not isinstance(result, dict):
                raise ValueError("The export worker returned a non-object result.")
            path = result.get("path")
            if not isinstance(path, str) or not path.strip():
                raise ValueError(
                    "The export worker result is missing a valid destination path."
                )
            example_count = result.get("example_count")
            if (
                isinstance(example_count, bool)
                or not isinstance(example_count, int)
                or example_count < 0
            ):
                raise ValueError(
                    "The export worker result is missing a valid example count."
                )
            task = result.get("task")
            if task is not None and (not isinstance(task, str) or not task):
                raise ValueError("The export worker result has an invalid task value.")
            warning = result.get("warning", False)
            if not isinstance(warning, bool):
                raise ValueError("The export worker result has an invalid warning value.")
        except ValueError as error:
            message = f"Training dataset export failed: {error}"
            self.statusBar().showMessage(message, 12000)
            self._report_error("Model-specific Dataset Export failed", error)
        else:
            message = (
                f"YOLO dataset export succeeded: {example_count} frame "
                f"sample(s) persisted to {path}; no training was run."
                if task
                else (
                    f"Training dataset export succeeded: {example_count} "
                    f"frame sample(s) persisted to {path}; no training was run."
                )
            )
            if warning:
                message += " Dataset quota warning threshold reached."
            self.statusBar().showMessage(message, 12000)
            if task == "yolo_action_event":
                self._refresh_dataset_inspection("yolo_action_event")
            self._show_dataset_export_result(result, message)
        finally:
            self._training_export_worker = None
            self._set_export_buttons_enabled(True)
            self._schedule_developer_page_disposal()

    def _show_dataset_export_result(self, result: dict, summary: str) -> None:
        diagnostics = json.dumps(
            {
                "version_id": result.get("version_id"),
                "version_number": result.get("version_number"),
                "task": result.get("task"),
                "version": result.get("version"),
                "source_count": result.get("source_count"),
                "split_counts": result.get("split_counts"),
                "manifest_sha256": result.get("manifest_sha256"),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        dialog = QMessageBox(
            QMessageBox.Icon.Information,
            "Dataset export complete",
            summary,
            QMessageBox.StandardButton.Ok,
            self,
        )
        dialog.setDetailedText(diagnostics)
        dialog.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._dataset_export_results_dialog = dialog
        dialog.finished.connect(
            lambda _result, current=dialog: (
                setattr(self, "_dataset_export_results_dialog", None)
                if self._dataset_export_results_dialog is current
                else None
            )
        )
        dialog.open()

    def _show_feedback(self, model_id: str = "action") -> None:
        dataset_id = self._selected_annotation_dataset_id()
        if not dataset_id:
            self._report_error(
                "Feedback report unavailable", ValueError("Select an Annotation Dataset.")
            )
            return
        report = self.suggestions.feedback_report(dataset_id)
        report["groups"] = [
            group
            for group in report["groups"]
            if group["model_id"] == model_id
        ]
        QMessageBox.information(
            self,
            f"{model_id.title()} Suggestion Feedback (not accuracy)",
            json.dumps(report, ensure_ascii=False, indent=2),
        )

    def closeEvent(self, event) -> None:
        if self._shutdown_complete:
            event.accept()
            return
        if self.workspace.inspector.has_unsaved_changes:
            answer = QMessageBox.question(
                self,
                "Unsaved Clip changes",
                "There are unsaved Clip edits. Save them before closing?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            if answer == QMessageBox.Cancel:
                event.ignore()
                return
            if answer == QMessageBox.Discard:
                self.workspace.inspector.discard_unsaved_changes()
            elif not self.workspace.inspector.save_unsaved_changes():
                event.ignore()
                return
        if self._background_work_pending():
            event.ignore()
            if not self._shutdown_requested:
                self._shutdown_requested = True
                if self._proposal_cancel_event is not None:
                    self._proposal_cancel_event.set()
                if self._action_training_cancel_event is not None:
                    self._action_training_cancel_event.set()
                self.setEnabled(False)
                logger.info("Deferring application shutdown until background tasks finish.")
            QTimer.singleShot(100, self._finish_close_when_workers_idle)
            return
        self._shutdown_complete = True
        self.workspace.preview.player.pause()
        self.database.close()
        cleanup_temporary_directory(self.thumbnail_directory)
        super().closeEvent(event)

    def _background_work_pending(self) -> bool:
        pools = (
            self._thumbnail_pool,
            self._media_pool,
            self._inference_pool,
            self._export_pool,
            self._action_pool,
            self._inspection_pool,
        )
        return (
            any(pool.activeThreadCount() for pool in pools)
            or bool(self._dataset_inspection_workers)
            or bool(self._thumbnail_workers)
            or self._import_worker is not None
            or self._inference_worker is not None
            or self._proposal_worker is not None
            or self._export_worker is not None
            or self._training_export_worker is not None
            or self._action_collection_worker is not None
            or self._action_status_worker is not None
            or self._action_training_worker is not None
        )

    def _finish_close_when_workers_idle(self) -> None:
        if self._background_work_pending():
            QTimer.singleShot(100, self._finish_close_when_workers_idle)
            return
        self.close()


def main(argv: list[str] | None = None) -> int:
    application = QApplication.instance() or QApplication(argv or [])
    window = ClipLabelerWindow()
    window.show()
    return application.exec()
