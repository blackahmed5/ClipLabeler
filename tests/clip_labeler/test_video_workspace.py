import json
import os
import shutil
import subprocess
import sys
import threading
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, Qt, QTimer
from PySide6.QtGui import QColor, QWheelEvent
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QGroupBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QWidget,
)
from PIL import Image

from clip_labeler.support.model_registry import ACTION_CLASSES, YOLO_CLASSES
from clip_labeler.app import ClipLabelerWindow, audit_yolo_training_readiness
from clip_labeler.db import DatasetDatabase
from clip_labeler.dataset_inspection import (
    DatasetLifecycle,
    DatasetSchema,
    InspectionStatus,
    PoolSummary,
    SampleSummary,
    VersionSummary,
    YoloActionEventInspectionService,
)
from clip_labeler.media import MediaError, MediaService
from clip_labeler.exports import ClipWebMExportService, TrainingDatasetService
from clip_labeler.runtime_paths import canonical_database_path
from clip_labeler.taxonomy import TaxonomyEngine
from clip_labeler.ui.workers import FunctionWorker
from clip_labeler.ui.video_workspace import (
    ClipBrowser,
    ClipInspector,
    TimelineWidget,
    VideoPreview,
    VideoWorkspace,
    validate_clip_interval,
)


ROOT = Path(__file__).resolve().parents[2]
SAMPLE_VIDEO = ROOT / "samples" / (
    "Hot Teacher Fuckes Petite Intern - Macy Meadows, Lilly Hall - "
    "GirlfriendsFilms - Pornhub.com.mp4"
)


class VideoWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt_app = QApplication.instance() or QApplication([])
        cls._original_sample_video = SAMPLE_VIDEO
        cls._synthetic_sample_dir = None
        try:
            cls.media = MediaService()
        except MediaError as exc:
            raise unittest.SkipTest(
                f"FFmpeg and FFprobe are required for video workspace tests: {exc}"
            ) from exc

        if not SAMPLE_VIDEO.is_file():
            cls._synthetic_sample_dir = tempfile.TemporaryDirectory(
                prefix="clip-labeler-video-tests-"
            )
            synthetic_video = (
                Path(cls._synthetic_sample_dir.name) / SAMPLE_VIDEO.name
            )
            try:
                subprocess.run(
                    [
                        cls.media.ffmpeg_path,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "testsrc2=size=160x90:rate=10",
                        "-t",
                        "30",
                        "-threads",
                        "1",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        str(synthetic_video),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                cls._synthetic_sample_dir.cleanup()
                cls._synthetic_sample_dir = None
                raise unittest.SkipTest(
                    f"Could not create the disposable synthetic video fixture: {exc}"
                ) from exc
            globals()["SAMPLE_VIDEO"] = synthetic_video

    @classmethod
    def tearDownClass(cls):
        if cls._synthetic_sample_dir is not None:
            globals()["SAMPLE_VIDEO"] = cls._original_sample_video
            cls._synthetic_sample_dir.cleanup()

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        self.windows = []
        app_data = self.temp_path / "app-data"
        self._app_data_patch = patch.dict(
            os.environ,
            {
                "LOCALAPPDATA": str(app_data),
                "CLIP_LABELER_HOME": str(app_data / "ClipLabeler"),
            },
        )
        self._app_data_patch.start()

    def tearDown(self):
        try:
            for window in self.windows:
                window.workspace.inspector.discard_unsaved_changes()
                window.close()
                deadline = time.monotonic() + 15
                while not window._shutdown_complete and time.monotonic() < deadline:
                    self.qt_app.processEvents()
                    QTest.qWait(20)
                self.assertTrue(
                    window._shutdown_complete,
                    "Clip Labeler window did not finish background shutdown.",
                )
                window.deleteLater()
            self.qt_app.sendPostedEvents(None, QEvent.DeferredDelete)
            self.qt_app.processEvents()
        finally:
            self.temp_dir.cleanup()
            self._app_data_patch.stop()

    def create_window(self):
        app_data = self.temp_path / "app-data"
        environment = {
            "LOCALAPPDATA": str(app_data),
            "CLIP_LABELER_HOME": str(app_data / "ClipLabeler"),
        }
        with patch.dict(os.environ, environment):
            window = ClipLabelerWindow(
                database_path=self.temp_path / "annotations.sqlite3",
                settings_path=self.temp_path / "settings.ini",
            )
        self.assertNotEqual(window.database.db_path, canonical_database_path())
        self.assertEqual(
            window.database.db_path,
            (self.temp_path / "annotations.sqlite3").resolve(),
        )
        self.windows.append(window)
        return window

    @patch("clip_labeler.app.QFileDialog.getOpenFileName", return_value=("", ""))
    def test_import_dialog_starts_in_project_samples(self, open_file_dialog):
        window = self.create_window()
        window._import_video()

        self.assertEqual(open_file_dialog.call_args.args[2], str(ROOT / "samples"))
        self.assertIn("*.mp4", open_file_dialog.call_args.args[3])

    def assert_workspace_fits(self, window):
        central = window.centralWidget()
        header = window.findChild(QWidget, "workspaceHeader")
        page_stack = window.page_stack
        workspace = window.workspace
        columns = workspace.findChild(QSplitter, "clipWorkspaceColumns")
        footer = workspace.footer
        if not workspace.browser._clips:
            workspace.browser.set_clips(
                [
                    {
                        "id": "layout-test-clip",
                        "source_video_id": "missing-layout-source",
                        "source_path": "Readable layout test clip.mp4",
                        "start_ms": 0,
                        "end_ms": 1000,
                        "workflow_status": "approved",
                        "clip_revision": 1,
                    }
                ]
            )
            workspace.browser._cards[
                ("layout-test-clip", 1)
            ].export_checkbox.setChecked(True)
        workspace.inspector.set_clip(
            {
                "id": "layout-test-clip",
                "source_path": "Readable layout test clip.mp4",
                "start_ms": 0,
                "end_ms": 1000,
                "workflow_status": "approved",
                "clip_revision": 1,
            },
            None,
            1000,
        )
        workspace.inspector.discard_unsaved_changes()
        self.assertFalse(workspace.inspector.has_unsaved_changes)
        self.qt_app.processEvents()

        for parent, child in (
            (central, header),
            (central, page_stack),
            (page_stack.currentWidget(), workspace),
            (workspace, columns),
            (workspace, footer),
        ):
            child_rect = QRect(
                child.mapTo(parent, QPoint(0, 0)),
                child.size(),
            )
            self.assertTrue(
                parent.rect().contains(child_rect),
                f"{child.objectName()} exceeds {parent.objectName()} at "
                f"{window.width()}x{window.height()}: {child_rect}",
            )
            self.assertGreater(child.width(), 0)
            self.assertGreater(child.height(), 0)
        self.assertLessEqual(header.height(), 48)
        self.assertLessEqual(footer.height(), 42)
        self.assertFalse(header.geometry().intersects(page_stack.geometry()))

        browser = workspace.browser
        preview_panel = workspace.findChild(QWidget, "clipPreviewPanel")
        inspector_scroll = workspace.inspector_scroll
        column_widgets = (browser, preview_panel, inspector_scroll)
        column_rects = []
        for child in column_widgets:
            rect = QRect(child.mapTo(columns, QPoint(0, 0)), child.size())
            self.assertTrue(columns.rect().contains(rect))
            self.assertGreater(child.width(), 0)
            self.assertGreater(child.height(), 0)
            column_rects.append(rect)
        for index, rect in enumerate(column_rects):
            for other in column_rects[index + 1:]:
                self.assertFalse(rect.intersects(other))
        self.assertGreater(preview_panel.width(), browser.width())
        self.assertGreater(preview_panel.width(), inspector_scroll.width())

        for child in (
            workspace.preview.video,
            workspace.preview.play_button,
            workspace.preview.seek_slider,
            workspace.timeline,
        ):
            rect = QRect(child.mapTo(preview_panel, QPoint(0, 0)), child.size())
            self.assertTrue(preview_panel.rect().contains(rect))
            self.assertGreater(child.width(), 0)
            self.assertGreater(child.height(), 0)
        self.assertLessEqual(
            inspector_scroll.widget().width(),
            inspector_scroll.viewport().width(),
        )
        for child in (
            workspace.workspace_status_label,
            workspace.export_eligibility_label,
            workspace.batch_export_button,
        ):
            rect = QRect(child.mapTo(footer, QPoint(0, 0)), child.size())
            self.assertTrue(footer.rect().contains(rect))
            self.assertGreater(child.width(), 0)
            self.assertGreater(child.height(), 0)
        self.assertTrue(workspace.batch_export_button.isVisible())
        self.assertTrue(workspace.batch_export_button.isEnabled())
        card = browser._cards[("layout-test-clip", 1)]
        clip_name = card.findChild(QLabel, "clipName")
        self.assertEqual(clip_name.text(), "Readable layout test clip.mp4")
        editor = workspace.inspector.annotation_editor
        main_codes = [
            code
            for code, definition in window.taxonomy.main_definitions.items()
            if definition.get("status") == "active"
        ]
        editor.main_tag_1.setCurrentIndex(
            editor.main_tag_1.findData(main_codes[0])
        )
        editor._main_tag_2_requested = True
        editor._update_main_tag_visibility()
        editor.main_tag_2.setCurrentIndex(
            editor.main_tag_2.findData(main_codes[1])
        )
        self.qt_app.processEvents()
        visible_sections = {
            group.title(): group
            for group in editor.findChildren(QGroupBox)
            if group.isVisible()
        }
        self.assertEqual(
            set(visible_sections),
            {
                "Main Tags",
                "General Sub Tags",
                "Attributes for "
                + window.taxonomy.main_definitions[main_codes[0]]["display_name"],
                "Attributes for "
                + window.taxonomy.main_definitions[main_codes[1]]["display_name"],
            },
        )
        for section in visible_sections.values():
            self.assertTrue(section.isVisible())
            rect = QRect(section.mapTo(editor, QPoint(0, 0)), section.size())
            self.assertTrue(editor.rect().contains(rect))
        section_controls = {
            "Main Tags": (
                editor.main_tag_1,
                editor.main_tag_2,
            ),
            visible_sections[
                "Attributes for "
                + window.taxonomy.main_definitions[main_codes[0]]["display_name"]
            ].title(): (editor.attributes_1.selection_list,),
            visible_sections[
                "Attributes for "
                + window.taxonomy.main_definitions[main_codes[1]]["display_name"]
            ].title(): (editor.attributes_2.selection_list,),
            "General Sub Tags": (
                editor.subtags.selection_list,
                editor.add_sub_tag_button,
            ),
        }
        for section_name, controls in section_controls.items():
            section = visible_sections[section_name]
            for control in controls:
                rect = QRect(control.mapTo(section, QPoint(0, 0)), control.size())
                self.assertTrue(
                    section.rect().contains(rect),
                    f"{control.objectName()} does not fit in {section_name}",
                )
        sub_tag_groups = {
            editor.subtags.selection_list.topLevelItem(index).text(0)
            for index in range(editor.subtags.selection_list.topLevelItemCount())
        }
        self.assertNotIn("Ignore Tags", sub_tag_groups)
        self.assertNotIn("br_i", editor.subtags._items)
        self.assertIn("br_i", editor.taxonomy.legacy_ignore_sub_tag_codes)
        footer_rects = [
            QRect(child.mapTo(footer, QPoint(0, 0)), child.size())
            for child in (
                workspace.workspace_status_label,
                workspace.export_eligibility_label,
                workspace.batch_export_button,
            )
        ]
        for index, rect in enumerate(footer_rects):
            for other in footer_rects[index + 1:]:
                self.assertFalse(rect.intersects(other))
        self.assertGreater(
            inspector_scroll.verticalScrollBar().maximum(),
            0,
            "The tagging inspector must scroll independently.",
        )

    def test_main_window_opens_the_unified_clip_workspace(self):
        window = self.create_window()
        window.show()
        self.qt_app.processEvents()
        self.assertEqual(window.page_stack.currentIndex(), 0)
        self.assertEqual(window.page_stack.count(), 2)
        self.assertEqual(
            window.page_stack.currentWidget().objectName(),
            "clipWorkspacePage",
        )
        self.assertIs(
            window.page_stack.currentWidget().findChild(
                QWidget, "clipWorkspace"
            ),
            window.workspace,
        )
        self.assertIsNotNone(window.findChild(QWidget, "workspaceHeader"))
        self.assertEqual(
            window.findChild(QLabel, "brand").text(),
            "Clip Labeler",
        )
        self.assertEqual(
            window.findChild(QLabel, "datasetContext").text(),
            "Annotation Dataset",
        )
        self.assertEqual(
            window.findChildren(QPushButton, "navigationButton"),
            [],
        )
        self.assertEqual(
            [action.text() for action in window.tools_menu.actions()],
            [
                "Settings",
                "Developer",
            ],
        )
        self.assertFalse(window.developer_action.isVisible())
        self.assertIsNotNone(window.workspace.preview.player)
        self.assertEqual(window.workspace.browser.filter_combo.count(), 5)
        self.assertIsNotNone(
            window.workspace.findChild(QWidget, "clipBrowser")
        )
        self.assertIsNotNone(
            window.workspace.findChild(QWidget, "clipPreviewPanel")
        )
        self.assertEqual(window.page_stack.count(), 2)
        self.assertFalse(window.developer_action.isVisible())
        self.assertFalse(window.developer_mode_checkbox.isChecked())
        self.assertIsNone(window.developer_page)
        self.assertIsNone(window.developer_tabs)
        self.assertIsNone(window.training_dataset_combo)
        self.assertIsNone(window.export_training_button)
        self.assertIsNone(window.suggestion_combo)
        self.assertIsNone(window.action_training_status)
        self.assertTrue(window.export_clip_button.isVisible())
        self.assertTrue(window.export_clip_button.isEnabled())
        self.assertEqual(len(window.findChildren(VideoPreview)), 1)

    def test_developer_mode_navigation_persistence_and_fallback(self):
        window = self.create_window()
        window.show()
        self.qt_app.processEvents()
        self.assertFalse(window.developer_mode)
        self.assertFalse(window.developer_action.isVisible())
        self.assertIsNone(window.developer_page)
        export_pool = window._export_pool
        inference_pool = window._inference_pool
        action_pool = window._action_pool
        dataset_id = window._selected_annotation_dataset_id()
        existing_training = window.training_exporter.create_dataset(
            "developer-navigation-existing",
            "Developer Navigation Existing",
            "yolo_detection_v1",
            dataset_id,
        )

        window.developer_mode_checkbox.setChecked(True)
        self.assertTrue(window.developer_mode)
        self.assertTrue(window.developer_action.isVisible())
        window._show_page("developer")
        self.qt_app.processEvents()
        self.assertIs(window.page_stack.currentWidget(), window.developer_page)
        self.assertEqual(
            [window.developer_tabs.tabText(index)
             for index in range(window.developer_tabs.count())],
            ["CNN Dataset", "YOLO Dataset"],
        )
        self.assertEqual(window.developer_tabs.count(), 2)
        stylesheet = window.styleSheet()
        self.assertIn("QTabWidget#developerTabs QTabBar::tab:selected", stylesheet)
        self.assertIn("background: #315783; color: #ffffff", stylesheet)
        self.assertIsNone(
            window.findChild(QScrollArea, "developerWorkflowScroll")
        )
        cnn_workspace = window.developer_tabs.widget(0)
        yolo_workspace = window.developer_tabs.widget(1)
        self.assertEqual(cnn_workspace.objectName(), "cnnDatasetWorkspace")
        self.assertEqual(yolo_workspace.objectName(), "yoloDatasetWorkspace")
        cnn_sections = cnn_workspace.findChild(QTabWidget, "developerSectionTabs")
        yolo_sections = yolo_workspace.findChild(QTabWidget, "developerSectionTabs")
        self.assertEqual(
            [cnn_sections.tabText(index) for index in range(cnn_sections.count())],
            ["Managed samples", "Legacy samples", "Suggestions", "Training & models"],
        )
        self.assertEqual(
            [yolo_sections.tabText(index) for index in range(yolo_sections.count())],
            ["Managed samples", "Detection review", "Dataset export"],
        )
        self.assertEqual(window.developer_tabs.count(), 2)
        self.assertIsNotNone(
            cnn_workspace.findChild(QWidget, "action_group_classifierDatasetInspector")
        )
        self.assertIsNotNone(
            cnn_workspace.findChild(QWidget, "cnnActionTrainingTools")
        )
        self.assertIsNotNone(
            cnn_workspace.findChild(QGroupBox, "actionSuggestionsPanel")
        )
        self.assertIsNotNone(
            yolo_workspace.findChild(QWidget, "yolo_action_eventDatasetInspector")
        )
        self.assertIsNotNone(
            yolo_workspace.findChild(QWidget, "yoloDatasetExportTools")
        )
        self.assertIsNotNone(
            yolo_workspace.findChild(QGroupBox, "yoloSuggestionsPanel")
        )
        action_suggestions = window._suggestion_widgets["action"]
        yolo_suggestions = window._suggestion_widgets["yolo"]
        self.assertIsNot(action_suggestions["combo"], yolo_suggestions["combo"])
        self.assertIsNone(action_suggestions["infer"])
        self.assertIs(yolo_suggestions["infer"], window.infer_button)
        self.assertIsNone(action_suggestions["corrected_bbox"])
        self.assertIsNotNone(yolo_suggestions["corrected_bbox"])
        self.assertIn(
            "CNN crop predictions are generated only during Clip inference",
            cnn_workspace.findChild(QLabel, "actionSuggestionsHint").toolTip(),
        )
        yolo_model_panel = yolo_workspace.findChild(
            QGroupBox, "yoloModelManagement"
        )
        self.assertIsNotNone(yolo_model_panel)
        self.assertIn(
            "Standalone YOLOModel.train",
            yolo_model_panel.findChild(QLabel, "yoloModelCapabilities").text(),
        )
        for object_name in (
            "legacyActionAuditDetails",
            "legacyActionSampleDetails",
            "actionSuggestionDiagnostics",
            "yoloSuggestionDiagnostics",
        ):
            self.assertFalse(
                window.findChild(QGroupBox, object_name).isChecked(),
                object_name,
            )
        for workspace in (cnn_workspace, yolo_workspace):
            workspace_splitter = workspace.findChild(QSplitter)
            self.assertEqual(len(workspace_splitter.sizes()), 2)
            self.assertFalse(workspace_splitter.isCollapsible(0))
            self.assertFalse(workspace_splitter.isCollapsible(1))
        export_view = yolo_workspace.findChild(QWidget, "yoloDatasetExportTools")
        self.assertIn(
            "Managed YOLO Dataset Export",
            {
                group.title()
                for group in export_view.findChildren(QGroupBox)
            },
        )
        self.assertIn(
            "separate from the read-only sample browser",
            export_view.findChild(QLabel).text(),
        )
        self.assertEqual(window.target_combo.count(), 1)
        self.assertIsNotNone(window.training_dataset_combo)
        self.assertEqual(window.training_dataset_combo.count(), 1)
        self.assertEqual(
            window.training_dataset_combo.currentData(), existing_training["id"]
        )
        self.assertIs(window._export_pool, export_pool)
        self.assertIs(window._inference_pool, inference_pool)
        self.assertIs(window._action_pool, action_pool)
        training = window.training_exporter.create_dataset(
            "developer-navigation-refreshed",
            "Developer Navigation Refreshed",
            "yolo_detection_v1",
            dataset_id,
        )
        window._refresh_training_datasets()
        self.assertEqual(window.training_dataset_combo.count(), 2)
        self.assertGreaterEqual(
            window.training_dataset_combo.findData(training["id"]), 0
        )

        window.developer_mode_checkbox.setChecked(False)
        self.assertFalse(window.developer_mode)
        self.assertFalse(window.developer_action.isVisible())
        self.assertIs(window.page_stack.currentWidget(), window._page_by_name["settings"])
        self.assertIsNone(window.developer_page)
        self.qt_app.sendPostedEvents(None, QEvent.DeferredDelete)
        self.qt_app.processEvents()

        window.developer_mode_checkbox.setChecked(True)
        window._show_page("developer")
        self.assertEqual(
            len(window.findChildren(QWidget, "developerPage")), 1
        )
        training_count = len(window.database.list_training_datasets())
        create_training_button = window.findChild(
            QPushButton, "createTrainingDatasetButton"
        )
        self.assertIsNotNone(create_training_button)
        create_training_button.click()
        self.assertEqual(
            len(window.database.list_training_datasets()), training_count + 1
        )
        reopened = self.create_window()
        self.assertTrue(reopened.developer_mode)
        reopened._show_page("developer")
        self.assertIsNotNone(reopened.developer_page)
        self.assertIsNotNone(
            window.workspace.findChild(QWidget, "taggingInspector")
        )
        self.assertFalse(window.workspace.batch_export_button.isHidden())
        window._show_page("workspace")
        window.workspace.inspector.set_clip(
            {
                "id": "ui-hierarchy-clip",
                "source_path": "source.mp4",
                "start_ms": 0,
                "end_ms": 1000,
                "workflow_status": "approved",
                "clip_revision": 1,
            },
            None,
            1000,
        )
        editor = window.workspace.inspector.annotation_editor
        self.assertTrue(editor.isVisible())
        self.assertTrue(editor.subtags.isVisible())
        self.assertTrue(
            {
                group.title()
                for group in window.workspace.inspector.annotation_editor.findChildren(
                    QGroupBox
                )
            }.issuperset({"Main Tags", "General Sub Tags"})
        )
        editor = window.workspace.inspector.annotation_editor
        self.assertFalse(editor.attributes_1.isVisible())
        self.assertFalse(editor.main_tag_2_container.isVisible())
        self.assertFalse(editor.attributes_2.isVisible())
        self.assertFalse(editor.add_main_tag_button.isVisible())
        first_code = next(
            code for code, definition in window.taxonomy.main_definitions.items()
            if definition.get("status") == "active"
        )
        editor.main_tag_1.setCurrentIndex(editor.main_tag_1.findData(first_code))
        self.assertTrue(editor.attributes_1.isVisible())
        self.assertEqual(
            editor.attributes_1.title(),
            "Attributes for "
            + window.taxonomy.main_definitions[first_code]["display_name"],
        )
        self.assertTrue(editor.add_main_tag_button.isVisible())
        with patch(
            "clip_labeler.ui.taxonomy_widgets.MainTagSelectionDialog.exec",
            return_value=QDialog.Rejected,
        ):
            editor.add_main_tag_button.click()
        self.assertTrue(editor.main_tag_2_container.isVisible())
        self.assertTrue(editor.attributes_2.isVisible())
        self.assertFalse(editor.attributes_2.isEnabled())
        second_code = next(
            code for code, definition in window.taxonomy.main_definitions.items()
            if definition.get("status") == "active" and code != first_code
        )
        editor.main_tag_2.setCurrentIndex(
            editor.main_tag_2.findData(second_code)
        )
        self.assertTrue(editor.attributes_2.isVisible())
        self.assertEqual(
            editor.attributes_2.title(),
            "Attributes for "
            + window.taxonomy.main_definitions[second_code]["display_name"],
        )
        self.assertIsNotNone(
            window.workspace.inspector.annotation_editor.subtags
        )
        splitters = window.workspace.findChildren(QSplitter)
        self.assertEqual(len(splitters), 1)
        self.assertGreaterEqual(splitters[0].width(), splitters[0].minimumWidth())
        self.assertGreaterEqual(
            window.workspace.browser.height(),
            window.workspace.browser.minimumHeight(),
        )

    def test_yolo_model_status_uses_registry_and_reports_missing_capabilities(self):
        checkpoint = self.temp_path / "fake-yolo-checkpoint.pt"
        spec = SimpleNamespace(
            checkpoint_version="test-version",
            class_count=32,
            resolved_checkpoint=lambda: checkpoint,
        )
        with patch("clip_labeler.app.MODEL_REGISTRY", {"yolo": spec}):
            window = self.create_window()
            window.developer_mode_checkbox.setChecked(True)
            window._show_page("developer")
            self.assertEqual(window.developer_tabs.count(), 2)

            registry = window.findChild(QLabel, "yoloModelRegistrySummary")
            checkpoint_status = window.findChild(
                QLabel, "yoloModelCheckpointStatus"
            )
            capabilities = window.findChild(QLabel, "yoloModelCapabilities")
            self.assertIn("version test-version", registry.text())
            self.assertIn("32 classes", registry.text())
            self.assertEqual(checkpoint_status.text(), "Checkpoint missing.")
            self.assertIn("Standalone YOLOModel.train", capabilities.text())
            self.assertIn(
                "TrainerManager.train_all_models runs the CNN stage first",
                capabilities.text(),
            )
            self.assertIn(
                "activation and application-managed training history are unavailable",
                capabilities.text(),
            )
            self.assertIn(
                "Not validated",
                window.findChild(QLabel, "yoloTrainingDatasetStatus").text(),
            )
            self.assertIsNone(
                window.findChild(QPushButton, "trainYoloButton")
            )
            self.assertIsNone(
                window.findChild(QPushButton, "activateYoloButton")
            )

            checkpoint.write_bytes(b"fixture")
            window.findChild(
                QPushButton, "refreshYoloModelStatus"
            ).click()
            self.assertIn("7 bytes", checkpoint_status.text())
            self.assertIn("runtime loading not checked", checkpoint_status.text())
            self.assertIn(str(checkpoint), checkpoint_status.toolTip())

            def unavailable_checkpoint():
                raise PermissionError("fixture permission denied")

            spec.resolved_checkpoint = unavailable_checkpoint
            window.findChild(
                QPushButton, "refreshYoloModelStatus"
            ).click()
            self.assertEqual(
                checkpoint_status.text(),
                "Checkpoint status unavailable.",
            )
            self.assertIn(
                "fixture permission denied",
                checkpoint_status.toolTip(),
            )

    def test_yolo_training_dataset_audit_reports_blockers_before_any_training(self):
        report = {
            "status": "audited",
            "training_ready": False,
            "training_blockers": [
                "Invalid annotation at sample.txt:8: invalid normalized box.",
                "Training split has no examples for 16:location_bar.",
            ],
            "train_validation_image_counts": {"train": 402, "val": 251},
            "config": str(self.temp_path / "yolo_data" / "data_classes.yaml"),
        }
        with patch(
            "clip_labeler.app.audit_yolo_training_readiness",
            return_value=report,
        ) as audit:
            window = self.create_window()
            window.developer_mode_checkbox.setChecked(True)
            window._show_page("developer")
            status = window.findChild(QLabel, "yoloTrainingDatasetStatus")
            validate = window.findChild(
                QPushButton, "validateYoloTrainingDataset"
            )
            validate.click()
            deadline = time.monotonic() + 5
            while (
                window._yolo_training_dataset_worker is not None
                and time.monotonic() < deadline
            ):
                self.qt_app.processEvents()
                QTest.qWait(10)
            self.qt_app.processEvents()

        self.assertIsNone(window._yolo_training_dataset_worker)
        self.assertIn("Blocked ·", status.text())
        self.assertIn("402 train / 251 validation images", status.text())
        self.assertIn("invalid normalized box", status.text())
        self.assertIn("16:location_bar", status.text())
        self.assertIn("invalid normalized box", status.toolTip())
        self.assertIn("16:location_bar", status.toolTip())
        audit.assert_called_once()
        self.assertEqual(
            audit.call_args.args[0],
            Path(window.dataset_storage_root).resolve()
            / "yolo_data"
            / "data_classes.yaml",
        )
        self.assertIsNone(window.findChild(QPushButton, "trainYoloButton"))

    def test_yolo_training_readiness_audit_checks_temp_annotations_and_mapping(self):
        root = self.temp_path / "legacy-yolo"
        data_yaml = root / "data_classes.yaml"
        names = "\n".join(
            f"  {index}: {class_name}"
            for index, class_name in YOLO_CLASSES.items()
        )
        data_yaml.parent.mkdir()
        data_yaml.write_text(
            "path: .\n"
            "train: images/train\n"
            "val: images/val\n"
            f"nc: {len(YOLO_CLASSES)}\n"
            f"names:\n{names}\n",
            encoding="utf-8",
        )
        label_rows = [
            f"{class_id} 0.5 0.5 0.05 0.05"
            for class_id in YOLO_CLASSES
        ]
        label_rows[0] = "0 0.5 0.5 0 0.05"
        for split, color in (("train", "red"), ("val", "blue")):
            image_dir = root / "images" / split
            label_dir = root / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            Image.new("RGB", (4, 4), color).save(image_dir / "sample.png")
            (label_dir / "sample.txt").write_text(
                "\n".join(label_rows) + "\n",
                encoding="utf-8",
            )

        report = audit_yolo_training_readiness(data_yaml)

        self.assertEqual(report["status"], "audited")
        self.assertFalse(report["training_ready"])
        self.assertTrue(
            any("invalid normalized box" in issue for issue in report["training_blockers"])
        )
        self.assertEqual(
            report["train_validation_image_counts"],
            {"train": 1, "val": 1},
        )

    def test_normal_startup_selects_default_dataset_without_reopening_work(self):
        project_root_patch = patch(
            "clip_labeler.runtime_paths.REPOSITORY_ROOT", self.temp_path
        )
        project_root_patch.start()
        self.addCleanup(project_root_patch.stop)
        database_path = self.temp_path / "annotations.sqlite3"
        settings_path = self.temp_path / "user-settings.ini"
        taxonomy = TaxonomyEngine()
        taxonomy_version_id = (
            f"{taxonomy.taxonomy_id}:v{taxonomy.taxonomy_version}"
        )
        database = DatasetDatabase(database_path)
        database.register_taxonomy_version(
            taxonomy_version_id,
            taxonomy.taxonomy_id,
            f"v{taxonomy.taxonomy_version}",
            taxonomy.schema_version,
            taxonomy.taxonomy_snapshot(),
        )
        database.create_annotation_dataset(
            "default-dataset",
            "Default Annotation Dataset",
            taxonomy_version_id,
            status="active",
        )
        database.create_annotation_dataset(
            "unfinished-project",
            "Unfinished Project",
            taxonomy_version_id,
            status="active",
        )
        for dataset_id in ("default-dataset", "unfinished-project"):
            source_id = f"{dataset_id}-source"
            clip_id = f"{dataset_id}-clip"
            database.create_source_video(
                source_id,
                dataset_id,
                str(self.temp_path / f"{source_id}.mp4"),
                metadata={"duration_ms": 2000, "width": 640, "height": 360},
            )
            database.create_clip(clip_id, dataset_id, source_id, 0, 1000)
            database.create_annotation(
                f"{dataset_id}-annotation",
                clip_id,
                1,
                taxonomy_version_id,
                [{"code": "fuck_pussy", "attributes": []}],
                [],
            )
        database.close()

        from PySide6.QtCore import QSettings

        saved_settings = QSettings(str(settings_path), QSettings.IniFormat)
        saved_settings.setValue("developer_mode", False)
        saved_settings.setValue(
            "dataset_storage_root", str(self.temp_path / "datasets")
        )
        saved_settings.setValue("maximum_clip_duration_seconds", 12)
        saved_settings.sync()

        app_data = self.temp_path / "app-data"
        environment = {
            "LOCALAPPDATA": str(app_data),
            "CLIP_LABELER_HOME": str(app_data / "ClipLabeler"),
        }
        with patch.dict(os.environ, environment):
            window = ClipLabelerWindow(
                database_path=database_path,
                settings_path=settings_path,
            )
        self.windows.append(window)

        self.assertFalse(window.developer_mode)
        self.assertEqual(
            window._selected_annotation_dataset_id(), "default-dataset"
        )
        self.assertIsNone(window.source_combo.currentData())
        self.assertEqual(window.source_combo.currentIndex(), -1)
        self.assertIsNone(window.workspace.selected_clip_id)
        self.assertIs(
            window.page_stack.currentWidget(),
            window._page_by_name["workspace"],
        )
        self.assertEqual(window.settings.value("developer_mode"), False)
        self.assertEqual(
            window.settings.value("dataset_storage_root"),
            str(self.temp_path / "datasets"),
        )
        self.assertEqual(window.maximum_clip_duration_seconds, 12)
        self.assertEqual(
            window.database.connection.execute(
                "SELECT COUNT(*) FROM clips"
            ).fetchone()[0],
            2,
        )
        self.assertEqual(
            window.database.connection.execute(
                "SELECT COUNT(*) FROM clip_annotations"
            ).fetchone()[0],
            2,
        )
        self.assertEqual(
            window.database.get_clip("unfinished-project-clip")["id"],
            "unfinished-project-clip",
        )

    def test_collection_views_refresh_only_after_verified_persistence(self):
        window = self.create_window()
        with patch.object(
            window, "_show_export_collection_results"
        ), patch.object(
            window, "_refresh_managed_action_dataset_views"
        ) as refresh:
            window._clip_export_completed({
                "success_count": 1,
                "manifest_path": "manifest.json",
                "results": [{
                    "path": "clip.webm",
                    "collection": {
                        "status": "collected",
                        "sample_count": 3,
                        "persistence_verified": False,
                    },
                }],
            })
            refresh.assert_not_called()
            self.assertNotIn(
                "CNN collected",
                window.statusBar().currentMessage(),
            )

            window._clip_export_completed({
                "success_count": 1,
                "manifest_path": "manifest.json",
                "results": [{
                    "path": "clip-2.webm",
                    "collection": {
                        "status": "collected",
                        "sample_count": 3,
                        "persistence_verified": True,
                    },
                }],
            })
            refresh.assert_called_once_with()
            self.assertIn(
                "CNN collected 3 crops",
                window.statusBar().currentMessage(),
            )

        with patch.object(
            window, "_refresh_dataset_inspection"
        ) as refresh_inspection, patch.object(
            window, "_show_dataset_export_result"
        ) as show_result:
            window._training_export_completed({
                "example_count": 1,
                "task": "yolo_action_event",
                "version": "v1",
                "path": str(self.temp_path / "yolo_action_event" / "v1"),
            })
            refresh_inspection.assert_called_once_with("yolo_action_event")
            show_result.assert_called_once()
            self.assertIn(
                "1 frame sample(s) persisted",
                window.statusBar().currentMessage(),
            )

        summary, _ = window._format_export_collection_results(
            [{
                "clip_id": "unverified-collection",
                "collection": {
                    "status": "collected",
                    "sample_count": 3,
                    "persistence_verified": False,
                },
            }],
            export_success_count=1,
            export_failure_count=0,
            manifest_path=None,
        )
        self.assertIn(
            "Persistence unverified: 1 clip(s); not counted as collected.",
            summary,
        )

    def test_dataset_inspectors_report_missing_root_without_creating_it(self):
        window = self.create_window()
        window.developer_mode_checkbox.setChecked(True)
        window._show_page("developer")
        missing_root = self.temp_path / "not-created-dataset-root"
        window.dataset_storage_root = str(missing_root)

        yolo_refresh = window.findChild(
            QPushButton, "refresh_yolo_action_event_inspection"
        )
        action_refresh = window.findChild(
            QPushButton, "refresh_action_group_classifier_inspection"
        )
        self.assertIsNotNone(yolo_refresh)
        self.assertIsNotNone(action_refresh)
        yolo_refresh.click()
        action_refresh.click()

        deadline = time.monotonic() + 5
        while window._dataset_inspection_workers and time.monotonic() < deadline:
            self.qt_app.processEvents()
            QTest.qWait(10)
        self.qt_app.processEvents()
        self.assertFalse(window._dataset_inspection_workers)
        self.assertFalse(missing_root.exists())
        self.assertIn(
            "MISSING ROOT",
            window.findChild(
                QLabel, "datasetInspectionStatus_yolo_action_event"
            ).text(),
        )
        self.assertIn(
            "MISSING ROOT",
            window.findChild(
                QLabel, "datasetInspectionStatus_action_group_classifier"
            ).text(),
        )
        self.assertIn(
            "cannot be determined",
            window.findChild(
                QLabel, "action_group_classifierInspectionDetails"
            ).text(),
        )
        self.assertIn(
            "Usage unavailable",
            window.findChild(
                QLabel, "datasetInspectionSummary_yolo_action_event"
            ).text(),
        )
        self.assertEqual(
            window._dataset_inspection_reports[
                "yolo_action_event"
            ].configured_root,
            str(missing_root.resolve()),
        )
        self.assertEqual(
            window._dataset_inspection_reports[
                "action_group_classifier"
            ].configured_root,
            str(missing_root.resolve()),
        )

    def test_persisted_dataset_root_override_is_restored_and_passed_to_both_inspectors(self):
        project_root_patch = patch(
            "clip_labeler.runtime_paths.REPOSITORY_ROOT", self.temp_path
        )
        project_root_patch.start()
        self.addCleanup(project_root_patch.stop)
        from PySide6.QtCore import QSettings

        configured_root = self.temp_path / "configured-datasets"
        configured_root.mkdir()
        settings_path = self.temp_path / "settings.ini"
        settings = QSettings(str(settings_path), QSettings.IniFormat)
        settings.setValue("dataset_storage_root", str(configured_root))
        settings.setValue("developer_mode", True)
        settings.sync()

        app_data = self.temp_path / "app-data"
        environment = {
            "LOCALAPPDATA": str(app_data),
            "CLIP_LABELER_HOME": str(app_data / "ClipLabeler"),
        }
        with patch.dict(os.environ, environment):
            window = ClipLabelerWindow(
                database_path=self.temp_path / "persisted-root.sqlite3",
                settings_path=settings_path,
            )
        self.windows.append(window)
        self.assertEqual(
            Path(window.dataset_storage_root).resolve(),
            configured_root.resolve(),
        )
        self.assertNotEqual(
            window.config.dataset_root.resolve(),
            configured_root.resolve(),
        )
        window._show_page("developer")
        window.findChild(
            QPushButton, "refresh_yolo_action_event_inspection"
        ).click()
        window.findChild(
            QPushButton, "refresh_action_group_classifier_inspection"
        ).click()
        deadline = time.monotonic() + 5
        while window._dataset_inspection_workers and time.monotonic() < deadline:
            self.qt_app.processEvents()
            QTest.qWait(10)
        self.qt_app.processEvents()
        self.assertFalse(window._dataset_inspection_workers)
        self.assertEqual(
            window._dataset_inspection_reports[
                "yolo_action_event"
            ].configured_root,
            str(configured_root.resolve()),
        )
        self.assertEqual(
            window._dataset_inspection_reports[
                "action_group_classifier"
            ].configured_root,
            str(configured_root.resolve()),
        )
        self.assertEqual(
            window._dataset_inspection_reports[
                "yolo_action_event"
            ].status.value,
            "missing_pool",
        )
        self.assertEqual(
            window._dataset_inspection_reports[
                "action_group_classifier"
            ].status.value,
            "missing_pool",
        )
        yolo_details = window.findChild(
            QLabel, "yolo_action_eventInspectionDetails"
        ).text()
        action_details = window.findChild(
            QLabel, "action_group_classifierInspectionDetails"
        ).text()
        self.assertIn(str(configured_root.resolve()), yolo_details)
        self.assertIn(
            str((configured_root / "yolo_action_event").resolve()), yolo_details
        )
        self.assertIn(str(configured_root.resolve()), action_details)
        self.assertIn(
            str((configured_root / "action_group_classifier").resolve()),
            action_details,
        )
        persisted = QSettings(str(settings_path), QSettings.IniFormat)
        self.assertEqual(
            Path(persisted.value("dataset_storage_root")).resolve(),
            configured_root.resolve(),
        )

    def test_missing_managed_pools_and_legacy_indicators_are_distinct(self):
        window = self.create_window()
        window.developer_mode_checkbox.setChecked(True)
        window._show_page("developer")
        configured_root = self.temp_path / "configured-datasets"
        configured_root.mkdir()
        (configured_root / "yolo_data").mkdir()
        (configured_root / "action_classifier_data").mkdir()
        window.dataset_storage_root = str(configured_root)
        window._refresh_legacy_dataset_indicators()

        for modality in ("yolo_action_event", "action_group_classifier"):
            window._refresh_dataset_inspection(modality)
        deadline = time.monotonic() + 5
        while window._dataset_inspection_workers and time.monotonic() < deadline:
            self.qt_app.processEvents()
            QTest.qWait(10)
        self.qt_app.processEvents()

        for modality, pool_name in (
            ("yolo_action_event", "yolo_action_event"),
            ("action_group_classifier", "action_group_classifier"),
        ):
            report = window._dataset_inspection_reports[modality]
            self.assertEqual(report.status.value, "missing_pool")
            details = window.findChild(
                QLabel, f"{modality}InspectionDetails"
            ).text()
            preview = window.findChild(
                QLabel, f"{modality}InspectionPreview"
            )
            samples = window.findChild(
                QListWidget, f"{modality}InspectionSamples"
            )
            self.assertIn(str(configured_root.resolve()), details)
            self.assertIn(str((configured_root / pool_name).resolve()), details)
            self.assertIn("Legacy folders are separate", details)
            self.assertIn("Managed pool not created yet", preview.text())
            self.assertFalse(samples.item(0).flags() & Qt.ItemFlag.ItemIsEnabled)

        for object_name, path in (
            ("legacyYoloDatasetStatus", configured_root / "yolo_data"),
            (
                "legacyActionDatasetStatus",
                configured_root / "action_classifier_data",
            ),
        ):
            label = window.findChild(QLabel, object_name)
            text = label.text()
            self.assertIn(str(path), label.toolTip())
            self.assertIn("informational only", text.casefold())
            self.assertIn(
                "does not establish current training eligibility",
                label.toolTip().casefold(),
            )
            self.assertTrue(path.is_dir())

    def test_inspector_preview_shows_labels_lifecycle_and_editor_blocker(self):
        from PIL import Image

        window = self.create_window()
        window.developer_mode_checkbox.setChecked(True)
        window._show_page("developer")
        modalities = (
            (
                "action_group_classifier",
                DatasetSchema.ACTION_CROPS,
                DatasetLifecycle.COLLECTING,
                next(
                    class_id
                    for label, class_id in ACTION_CLASSES.items()
                    if label == "action_group_cumshot"
                ),
                "Action Group label: action_group_cumshot",
                "cannot be edited in place",
            ),
            (
                "yolo_action_event",
                DatasetSchema.YOLO_EXPORTER,
                DatasetLifecycle.VALIDATED,
                next(iter(YOLO_CLASSES)),
                f"Stored box classes: {YOLO_CLASSES[next(iter(YOLO_CLASSES))]}",
                "no in-place sample update operation",
            ),
        )
        for modality, schema, lifecycle, class_id, expected_label, blocker in modalities:
            image_path = self.temp_path / f"{modality}-sample.jpg"
            Image.new("RGB", (20, 12), "white").save(image_path, format="JPEG")
            label_paths = ()
            if modality == "yolo_action_event":
                label_path = self.temp_path / "yolo-sample.txt"
                label_path.write_text(
                    f"{class_id} 0.5 0.5 0.5 0.5\n",
                    encoding="utf-8",
                )
                label_paths = (str(label_path),)
            sample = SampleSummary(
                sample_id=f"{modality}-sample",
                status=InspectionStatus.VALID,
                image_path=str(image_path),
                label_paths=label_paths,
                split="train",
                class_ids=(class_id,),
                bbox_count=1 if modality == "yolo_action_event" else 0,
                eligibility=(
                    "current"
                    if modality == "action_group_classifier"
                    else "manifest_validated"
                ),
            )
            version = VersionSummary(
                version="v7",
                schema=schema,
                lifecycle=lifecycle,
                status=InspectionStatus.VALID,
                physical_bytes=image_path.stat().st_size,
                sample_count=1,
                image_count=1,
                label_count=sample.bbox_count,
                samples=(sample,),
            )
            report = PoolSummary(
                modality=modality,
                configured_root=str(self.temp_path),
                pool_root=str(self.temp_path / modality),
                cap_bytes=1024,
                status=InspectionStatus.VALID,
                total_bytes=image_path.stat().st_size,
                usage_fraction=image_path.stat().st_size / 1024,
                version_count=1,
                sample_count=1,
                image_count=1,
                versions=(version,),
            )
            window._dataset_inspection_reports[modality] = report
            window._populate_dataset_inspection_versions(modality, report)

            preview = window.findChild(
                QLabel, f"{modality}InspectionPreview"
            )
            details = window.findChild(
                QLabel, f"{modality}InspectionDetails"
            )
            editor_status = window.findChild(
                QLabel, f"{modality}EditorUnavailable"
            )
            self.assertFalse(preview.pixmap().isNull())
            if modality == "yolo_action_event":
                self.assertEqual(
                    preview._boxes,
                    ((YOLO_CLASSES[class_id], 0.5, 0.5, 0.5, 0.5),),
                )
                preview.resize(300, 180)
                self.qt_app.processEvents()
                rendered = preview.pixmap().toImage()
                self.assertEqual(
                    rendered.pixelColor(
                        round(rendered.width() * 0.25),
                        round(rendered.height() * 0.5),
                    ),
                    QColor("#63d6ff"),
                )
            self.assertIn(expected_label, details.text())
            self.assertIn("Dataset version: v7", details.text())
            self.assertIn(f"Version lifecycle: {lifecycle.value}", details.text())
            self.assertIn(blocker, editor_status.text())

            window._select_dataset_inspection_sample(modality, -1)
            self.assertEqual(details.text(), "No sample selected.")
            self.assertTrue(preview.pixmap().isNull())

    def test_dataset_inspector_refresh_preserves_version_and_sample_selection(self):
        window = self.create_window()
        window.developer_mode_checkbox.setChecked(True)
        window._show_page("developer")
        modality = "action_group_classifier"

        def make_sample(sample_id):
            return SampleSummary(
                sample_id=sample_id,
                status=InspectionStatus.VALID,
                class_ids=(next(iter(ACTION_CLASSES.values())),),
            )

        def make_report(samples):
            version = VersionSummary(
                version="v1",
                schema=DatasetSchema.ACTION_CROPS,
                lifecycle=DatasetLifecycle.COLLECTING,
                status=InspectionStatus.VALID,
                physical_bytes=0,
                sample_count=len(samples),
                image_count=len(samples),
                label_count=0,
                samples=tuple(samples),
            )
            return PoolSummary(
                modality=modality,
                configured_root=str(self.temp_path),
                pool_root=str(self.temp_path / modality),
                cap_bytes=1024,
                status=InspectionStatus.VALID,
                total_bytes=0,
                usage_fraction=0,
                version_count=1,
                sample_count=len(samples),
                image_count=len(samples),
                versions=(version,),
            )

        first_report = make_report(
            [make_sample("first"), make_sample("keep-this-sample")]
        )
        window._dataset_inspection_reports[modality] = first_report
        window._populate_dataset_inspection_versions(modality, first_report)
        widgets = window._dataset_inspection_widgets[modality]
        widgets["samples"].setCurrentRow(1)
        window._remember_dataset_inspection_selection(modality)

        refreshed_report = make_report(
            [make_sample("new-sample"), make_sample("keep-this-sample")]
        )
        window._dataset_inspection_reports[modality] = refreshed_report
        window._populate_dataset_inspection_versions(modality, refreshed_report)
        self.assertEqual(widgets["versions"].currentText().split(" — ", 1)[0], "v1")
        self.assertEqual(widgets["samples"].currentRow(), 1)
        self.assertIn("Sample: keep-this-sample", widgets["details"].text())

        window._remember_dataset_inspection_selection(modality)
        sample_removed_report = make_report([make_sample("fallback-sample")])
        window._dataset_inspection_reports[modality] = sample_removed_report
        window._populate_dataset_inspection_versions(
            modality, sample_removed_report
        )
        self.assertEqual(widgets["samples"].currentRow(), 0)
        self.assertIn("Sample: fallback-sample", widgets["details"].text())

    def test_legacy_action_browser_preserves_split_and_previews_read_only_samples(self):
        from PIL import Image

        dataset_root = self.temp_path / "configured-datasets"
        legacy_root = dataset_root / "action_classifier_data"
        label = next(iter(ACTION_CLASSES))
        (legacy_root / "train" / label).mkdir(parents=True)
        (legacy_root / "val" / label).mkdir(parents=True)
        (legacy_root / "action_class_map.json").write_text(
            json.dumps(ACTION_CLASSES), encoding="utf-8"
        )
        train_image = legacy_root / "train" / label / "train-sample.jpg"
        validation_image = legacy_root / "val" / label / "validation-sample.jpg"
        Image.new("RGB", (20, 12), "red").save(train_image, format="JPEG")
        Image.new("RGB", (20, 12), "blue").save(
            validation_image, format="JPEG"
        )
        original_bytes = {
            path: path.read_bytes()
            for path in legacy_root.rglob("*")
            if path.is_file()
        }

        window = self.create_window()
        window.dataset_storage_root = dataset_root
        window.developer_mode_checkbox.setChecked(True)
        window._show_page("developer")
        self.assertEqual(window.developer_tabs.count(), 2)
        self.assertIsNotNone(
            window.findChild(QWidget, "legacyActionDatasetBrowser")
        )
        source_combo = window.findChild(QComboBox, "actionTrainingDataSource")
        self.assertIsNotNone(source_combo)
        self.assertEqual(
            [source_combo.itemData(index) for index in range(source_combo.count())],
            ["managed", "legacy"],
        )

        window._refresh_legacy_action_dataset()
        deadline = time.monotonic() + 10
        while (
            window._legacy_action_dataset_worker is not None
            and time.monotonic() < deadline
        ):
            self.qt_app.processEvents()
            QTest.qWait(10)
        self.assertIsNone(window._legacy_action_dataset_worker)
        status = window.findChild(
            QLabel, "legacyActionDatasetInspectionStatus"
        ).text()
        self.assertIn("Review required", status)

        split_filter = window.findChild(
            QComboBox, "legacyActionDatasetSplitFilter"
        )
        split_filter.setCurrentIndex(split_filter.findData("val"))
        class_filter = window.findChild(
            QComboBox, "legacyActionDatasetClassFilter"
        )
        class_filter.setCurrentIndex(class_filter.findData(label))
        samples = window.findChild(QListWidget, "legacyActionDatasetSamples")
        self.assertEqual(samples.count(), 1)
        self.assertIn("validation-sample.jpg", samples.item(0).text())
        details = window.findChild(QLabel, "legacyActionDatasetDetails")
        self.assertIn("Split: val", details.text())
        self.assertIn(f"Canonical Action Group label: {label}", details.text())
        self.assertIn("provenance: unavailable", details.text().casefold())
        preview = window.findChild(QLabel, "legacyActionDatasetPreview")
        self.assertFalse(preview.pixmap().isNull())
        finding_filter = window.findChild(
            QComboBox, "legacyActionDatasetFindingFilter"
        )
        review_filter = window.findChild(
            QComboBox, "legacyActionDatasetReviewFilter"
        )
        self.assertIsNotNone(finding_filter)
        self.assertIsNotNone(review_filter)
        decision = window.findChild(
            QComboBox, "legacyActionDatasetReviewDecision"
        )
        decision.setCurrentIndex(decision.findData("label_correct"))
        window.findChild(
            QLineEdit, "legacyActionDatasetReviewNote"
        ).setText("Human review completed.")
        window.findChild(
            QPushButton, "saveLegacyActionDatasetReview"
        ).click()
        stored_review = window.database.latest_legacy_action_sample_reviews(
            str(legacy_root.resolve())
        )["val/" + label + "/validation-sample.jpg"]
        self.assertEqual(stored_review["decision"], "label_correct")
        self.assertEqual(stored_review["note"], "Human review completed.")
        self.assertIn("Saved review", window.findChild(
            QLabel, "legacyActionDatasetReviewStatus"
        ).text())

        window._refresh_legacy_action_dataset()
        deadline = time.monotonic() + 10
        while (
            window._legacy_action_dataset_worker is not None
            and time.monotonic() < deadline
        ):
            self.qt_app.processEvents()
            QTest.qWait(10)
        self.assertIsNone(window._legacy_action_dataset_worker)
        self.assertIn(
            "Saved review",
            window.findChild(
                QLabel, "legacyActionDatasetReviewStatus"
            ).text(),
        )
        self.assertEqual(
            {
                path: path.read_bytes()
                for path in legacy_root.rglob("*")
                if path.is_file()
            },
            original_bytes,
        )

    def test_inspector_wheel_routes_to_nested_tag_list_or_inspector(self):
        def send_wheel(widget, angle_delta):
            position = QPoint(5, 5)
            event = QWheelEvent(
                QPointF(position),
                QPointF(widget.mapToGlobal(position)),
                QPoint(0, 0),
                QPoint(0, angle_delta),
                Qt.NoButton,
                Qt.NoModifier,
                Qt.ScrollPhase.ScrollUpdate,
                False,
            )
            self.qt_app.sendEvent(widget, event)

        window = self.create_window()
        window.resize(960, 600)
        window.show()
        self.qt_app.processEvents()
        editor = window.workspace.inspector.annotation_editor
        window.workspace.inspector.set_clip(
            {
                "id": "wheel-routing-clip",
                "source_path": "source.mp4",
                "start_ms": 0,
                "end_ms": 1000,
                "workflow_status": "approved",
                "clip_revision": 1,
            },
            None,
            1000,
        )
        self.qt_app.processEvents()
        tag_list = editor.subtags.selection_list
        list_bar = tag_list.verticalScrollBar()
        inspector_bar = window.workspace.inspector_scroll.verticalScrollBar()
        self.assertGreater(list_bar.maximum(), 0)
        self.assertGreater(inspector_bar.maximum(), 0)

        list_bar.setValue(list_bar.maximum())
        inspector_bar.setValue(0)
        list_before = list_bar.value()
        inspector_before = inspector_bar.value()
        list_viewport = tag_list.viewport()
        send_wheel(list_viewport, 120)
        self.assertLess(list_bar.value(), list_before)
        self.assertEqual(inspector_bar.value(), inspector_before)

        outside = editor.annotation_summary
        send_wheel(outside, -120)
        self.assertGreater(inspector_bar.value(), inspector_before)

        from clip_labeler.ui.taxonomy_widgets import MainTagSelectionDialog

        dialog = MainTagSelectionDialog(editor.taxonomy, parent=editor)
        dialog.show()
        self.qt_app.processEvents()
        group_tree = dialog.selection_tree
        group_bar = group_tree.verticalScrollBar()
        clothing_group = next(
            group_tree.topLevelItem(index)
            for index in range(group_tree.topLevelItemCount())
            if group_tree.topLevelItem(index).text(0) == "Clothing Actions"
        )
        clothing_group.setExpanded(True)
        clothing_group.child(0).setExpanded(True)
        self.qt_app.processEvents()
        self.assertGreater(group_bar.maximum(), 0)
        group_bar.setValue(group_bar.maximum())
        inspector_bar.setValue(0)
        group_before = group_bar.value()
        send_wheel(group_tree.viewport(), 120)
        self.assertLess(group_bar.value(), group_before)
        self.assertEqual(inspector_bar.value(), 0)
        dialog.close()
        self.qt_app.processEvents()

    def test_main_tag_two_is_on_demand_and_owns_independent_attributes(self):
        from clip_labeler.ui.taxonomy_widgets import AnnotationEditor

        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        source_id = "per-main-attribute-source"
        window.database.create_source_video(
            source_id,
            dataset_id,
            str(self.temp_path / "per-main-attributes.mp4"),
            metadata={"duration_ms": 10_000},
        )
        clip = window.database.create_clip(
            "per-main-attribute-clip", dataset_id, source_id, 0, 1000
        )
        editor = AnnotationEditor(window.taxonomy)
        saved = []
        editor.saveRequested.connect(
            lambda mains, subs, metadata: saved.append(
                window.annotations.save_annotation(
                    clip["id"], mains, subs, modifier_metadata=metadata
                )
            )
        )
        editor.set_clip(clip, None)
        editor.show()
        self.qt_app.processEvents()
        self.assertTrue(editor.main_tag_1.isVisible())
        self.assertFalse(editor.attributes_1.isVisible())
        self.assertFalse(editor.main_tag_2_container.isVisible())
        self.assertFalse(editor.attributes_2.isVisible())
        self.assertFalse(editor.add_main_tag_button.isVisible())

        editor.main_tag_1.setCurrentIndex(
            editor.main_tag_1.findData("fuck_pussy")
        )
        self.assertTrue(editor.attributes_1.isVisible())
        self.assertTrue(editor.add_main_tag_button.isVisible())
        editor.attributes_1.items["orgasm"].setSelected(True)
        with patch(
            "clip_labeler.ui.taxonomy_widgets.MainTagSelectionDialog.exec",
            return_value=QDialog.Rejected,
        ):
            editor.add_main_tag_button.click()
        self.assertTrue(editor.main_tag_2_container.isVisible())
        self.assertTrue(editor.attributes_2.isVisible())
        self.assertFalse(editor.attributes_2.isEnabled())
        editor.main_tag_2.setCurrentIndex(
            editor.main_tag_2.findData("slap_ass")
        )
        self.assertTrue(editor.attributes_2.isVisible())
        self.assertFalse(editor.add_main_tag_button.isVisible())
        editor.attributes_2.items["female_"].setSelected(True)
        editor.attributes_1.modifier_combo.setCurrentIndex(
            editor.attributes_1.modifier_combo.findData("not")
        )
        editor.attributes_1.modifier_combo.setCurrentIndex(
            editor.attributes_1.modifier_combo.findData("only")
        )
        editor.attributes_2.modifier_combo.setCurrentIndex(
            editor.attributes_2.modifier_combo.findData("ignore")
        )
        self.assertEqual(
            editor.attributes_1.items["female_"].text(),
            "female_",
        )
        self.assertEqual(
            editor.attributes_1.selected_values(),
            ["orgasm"],
        )
        self.assertEqual(
            editor.attributes_2.selected_values(),
            ["female_"],
        )
        editor.save_button.click()
        self.assertEqual(len(saved), 1)
        self.assertEqual(
            json.loads(saved[0]["main_tags_json"]),
            [
                {
                    "code": "fuck_pussy",
                    "attributes": ["orgasm"],
                    "modifier": "only",
                },
                {
                    "code": "slap_ass",
                    "attributes": ["female_"],
                    "modifier": "ignore",
                },
            ],
        )
        editor.set_clip(clip, saved[0])
        self.assertEqual(editor.main_tag_1.currentData(), "fuck_pussy")
        self.assertEqual(editor.main_tag_2.currentData(), "slap_ass")
        self.assertEqual(editor.attributes_1.selected_values(), ["orgasm"])
        self.assertEqual(editor.attributes_2.selected_values(), ["female_"])
        self.assertEqual(editor.attributes_1.selected_modifier(), "only")
        self.assertEqual(editor.attributes_2.selected_modifier(), "ignore")

        editor.main_tag_2.setCurrentIndex(
            editor.main_tag_2.findData("fuck_pussy")
        )
        self.assertFalse(editor.main_tag_2_container.isVisible())
        self.assertEqual(editor.attributes_1.selected_values(), ["orgasm"])
        self.assertEqual(editor.attributes_2.selected_values(), [])
        self.assertTrue(editor.add_main_tag_button.isVisible())
        editor.close()

    def test_legacy_modifier_conflicts_are_visible_and_preserved_on_edit(self):
        from clip_labeler.ui.taxonomy_widgets import AnnotationEditor

        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        source_id = "legacy-modifier-source"
        window.database.create_source_video(
            source_id,
            dataset_id,
            str(self.temp_path / "legacy-modifier.mp4"),
            metadata={"duration_ms": 10_000},
        )
        clip = window.database.create_clip(
            "legacy-modifier-clip", dataset_id, source_id, 0, 1000
        )
        window.database.create_annotation(
            "legacy-modifier-revision-1",
            clip["id"],
            1,
            window.taxonomy_version_id,
            [{"code": "fuck_pussy", "attributes": ["not_", "orgasm"]}],
            [
                {"code": "bedroom", "only": True},
                {"code": "br_i", "only": False},
                {"code": "legacy_ignore_i", "only": False},
            ],
            review_state="needs_review",
        )
        previous = window.database.latest_annotation(clip["id"])
        editor = AnnotationEditor(window.taxonomy)
        saved = []
        editor.saveRequested.connect(
            lambda mains, subs, metadata: saved.append(
                window.annotations.save_annotation(
                    clip["id"], mains, subs, modifier_metadata=metadata
                )
            )
        )
        editor.set_clip(clip, previous)
        editor.show()
        self.qt_app.processEvents()
        self.assertIsNone(editor.attributes_1.selected_modifier())
        self.assertIn("conflict", editor.legacy_modifier_status.text().lower())
        self.assertIn("not", editor.attributes_1.legacy_modifier_label.text())
        self.assertNotIn("br_i", editor.subtags._items)
        self.assertIn(
            "legacy_ignore_i", editor.subtags.legacy_values_label.text()
        )
        self.assertEqual(
            editor.subtags.selected_values(),
            [
                {"code": "bedroom", "only": False},
                {"code": "legacy_ignore_i", "only": False},
            ],
        )
        self.assertFalse(editor.has_unsaved_changes)
        self.assertFalse(editor.save_button.isEnabled())
        editor.save_button.click()
        self.assertEqual(saved, [])

        additional_subtag = next(
            code
            for code, definition in window.taxonomy.sub_definitions.items()
            if code not in {"bedroom", "legacy_ignore_i"}
            and window.taxonomy.sub_group_rules.get(
                definition["id"].partition(".")[0], {}
            ).get("max_values") is None
        )
        additional_item = editor.subtags._items[additional_subtag]
        parent_item = additional_item.parent()
        while parent_item is not None:
            parent_item.setExpanded(True)
            parent_item = parent_item.parent()
        editor.subtags.selection_list.scrollToItem(additional_item)
        self.qt_app.processEvents()
        additional_rect = editor.subtags.selection_list.visualItemRect(
            additional_item
        )
        QTest.mouseClick(
            editor.subtags.selection_list.viewport(),
            Qt.LeftButton,
            pos=QPoint(
                additional_rect.left() + 10,
                additional_rect.center().y(),
            ),
        )
        self.assertTrue(editor.has_unsaved_changes)
        self.assertTrue(editor.save_button.isEnabled())
        editor.save_button.click()
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["revision"], 2)
        historical = window.database.get_annotation(previous["id"])
        for field in (
            "revision",
            "main_tags_json",
            "sub_tags_json",
            "modifier_metadata_json",
            "review_state",
        ):
            self.assertEqual(historical[field], previous[field])
        self.assertEqual(
            json.loads(saved[0]["main_tags_json"]),
            [{"code": "fuck_pussy", "attributes": ["orgasm"]}],
        )
        saved_subtags = json.loads(saved[0]["sub_tags_json"])
        self.assertEqual(
            {tag["code"] for tag in saved_subtags},
            {"bedroom", "legacy_ignore_i", additional_subtag},
        )
        self.assertTrue(all(not tag["only"] for tag in saved_subtags))
        modifier_metadata = json.loads(saved[0]["modifier_metadata_json"])
        self.assertEqual(modifier_metadata["status"], "conflict")
        self.assertEqual(
            {item["modifier"] for item in modifier_metadata["evidence"]},
            {"not", "only", "ignore"},
        )
        self.assertTrue(
            any(
                item["original_value"] == {"code": "bedroom", "only": True}
                for item in modifier_metadata["evidence"]
            )
        )
        self.assertTrue(
            any(
                item["original_value"] == {"code": "br_i", "only": False}
                for item in modifier_metadata["evidence"]
            )
        )
        historical_after_edit = window.database.get_annotation(previous["id"])
        for field in (
            "revision",
            "main_tags_json",
            "sub_tags_json",
            "modifier_metadata_json",
            "review_state",
        ):
            self.assertEqual(
                historical_after_edit[field],
                previous[field],
                "Modifier migration must append a revision without rewriting history.",
            )
        editor.attributes_1.modifier_combo.setCurrentIndex(
            editor.attributes_1.modifier_combo.findData("only")
        )
        editor.save_button.click()
        resolved = saved[-1]
        self.assertEqual(
            json.loads(resolved["main_tags_json"]),
            [{
                "code": "fuck_pussy",
                "attributes": ["orgasm"],
                "modifier": "only",
            }],
        )
        resolved_metadata = json.loads(resolved["modifier_metadata_json"])
        self.assertEqual(resolved_metadata["status"], "migrated")
        self.assertEqual(resolved_metadata["conflicts"], [])
        self.assertEqual(len(resolved_metadata["resolutions"]), 3)
        new_clip = window.database.create_clip(
            "new-not-modifier-clip", dataset_id, source_id, 1000, 2000
        )
        new_annotation = window.annotations.save_annotation(
            new_clip["id"],
            [{"code": "fuck_pussy", "attributes": [], "modifier": "not"}],
            [],
        )
        self.assertEqual(
            json.loads(new_annotation["main_tags_json"]),
            [{"code": "fuck_pussy", "attributes": [], "modifier": "not"}],
        )
        editor.close()

    def test_noop_annotation_save_does_not_create_revision(self):
        from clip_labeler.ui.taxonomy_widgets import AnnotationEditor

        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        window.database.create_source_video(
            "noop-save-source",
            dataset_id,
            str(self.temp_path / "noop-save.mp4"),
            metadata={"duration_ms": 10_000},
        )
        clip = window.database.create_clip(
            "noop-save-clip", dataset_id, "noop-save-source", 0, 1000
        )
        window.database.create_annotation(
            "noop-save-revision-1",
            clip["id"],
            1,
            window.taxonomy_version_id,
            [{"code": "fuck_pussy", "attributes": ["orgasm"]}],
            [{"code": "bedroom", "only": False}],
        )
        previous = window.database.latest_annotation(clip["id"])
        editor = AnnotationEditor(window.taxonomy)
        saved = []
        editor.saveRequested.connect(
            lambda mains, subs, metadata: saved.append(
                window.annotations.save_annotation(
                    clip["id"], mains, subs, modifier_metadata=metadata
                )
            )
        )
        editor.set_clip(clip, previous)
        self.assertFalse(editor.has_unsaved_changes)
        self.assertFalse(editor.save_button.isEnabled())
        editor.save_button.click()

        self.assertEqual(saved, [])
        self.assertEqual(window.database.latest_annotation(clip["id"]), previous)
        self.assertEqual(
            window.database.connection.execute(
                "SELECT COUNT(*) FROM clip_annotations WHERE clip_id = ?",
                (clip["id"],),
            ).fetchone()[0],
            1,
        )
        editor.close()

    def test_generic_clothing_tags_are_visually_subgrouped_without_new_codes(self):
        from clip_labeler.ui.taxonomy_widgets import GeneralSubTagPicker

        taxonomy = TaxonomyEngine()
        picker = GeneralSubTagPicker(taxonomy)
        self.assertEqual(
            set(picker._items),
            {
                definition["code"]
                for definition in taxonomy.definitions["general_sub_tags"]
                if definition.get("status") == "active"
                and definition.get("group") != "Ignore Tags"
            },
        )
        default_state = next(
            picker.selection_list.topLevelItem(index)
            for index in range(picker.selection_list.topLevelItemCount())
            if picker.selection_list.topLevelItem(index).text(0)
            == "Default Clothing States"
        )
        specific = next(
            picker.selection_list.topLevelItem(index)
            for index in range(picker.selection_list.topLevelItemCount())
            if picker.selection_list.topLevelItem(index).text(0)
            == "Specific Clothing"
        )
        default_codes = {
            default_state.child(index).data(0, Qt.UserRole)
            for index in range(default_state.childCount())
        }
        specific_codes = {
            specific.child(index).data(0, Qt.UserRole)
            for index in range(specific.childCount())
        }
        self.assertEqual(
            default_codes,
            {
                "bare", "clothed", "bot", "nobot", "top", "notop",
                "bra", "nobra", "panty", "nopanty",
            },
        )
        self.assertIn("lingerie", specific_codes)
        self.assertNotIn("buttplug", specific_codes)
        self.assertFalse(specific.isExpanded())
        specific.setExpanded(True)
        self.assertTrue(specific.isExpanded())
        specific.setExpanded(False)
        self.assertFalse(specific.isExpanded())
        self.assertFalse(default_codes & specific_codes)
        self.assertNotIn("heels", picker._items)
        self.assertTrue({"hoodie", "jacket", "corset", "dress"} <= specific_codes)
        self.assertEqual(
            {
                picker.selection_list.topLevelItem(index).text(0)
                for index in range(picker.selection_list.topLevelItemCount())
                if picker.selection_list.topLevelItem(index).text(0)
                in {"corruption_level", "participants", "location_tags", "thirdparty_tags"}
            },
            {"corruption_level", "participants", "location_tags", "thirdparty_tags"},
        )
        self.assertTrue(taxonomy.is_main_tag("remove_heels"))
        self.assertFalse(taxonomy.is_sub_tag("heels"))

    def test_batch_export_button_exports_only_checked_clip_ids(self):
        window = self.create_window()
        window.show()
        self.qt_app.processEvents()
        browser = window.workspace.browser
        clips = [
            {
                "id": f"clip-{index}",
                "source_video_id": "missing-source",
                "source_path": f"source-{index}.mp4",
                "start_ms": 0,
                "end_ms": 1000,
                "workflow_status": "approved",
                "clip_revision": 1,
            }
            for index in range(3)
        ]
        browser.set_clips(clips)
        browser._cards[("clip-0", 1)].export_checkbox.setChecked(True)
        browser._cards[("clip-2", 1)].export_checkbox.setChecked(True)
        self.assertEqual(browser.visible_clip_ids(), ["clip-0", "clip-1", "clip-2"])
        self.assertEqual(
            browser.selected_clip_ids(), ["clip-0", "clip-2"]
        )
        self.assertEqual(
            window.workspace.batch_export_button.text(),
            "Batch Export Selected (2)",
        )

        spy = QSignalSpy(window.workspace.batchExportRequested)
        with patch(
            "clip_labeler.app.QFileDialog.getExistingDirectory",
            return_value="",
        ) as choose_directory:
            window.workspace.batch_export_button.click()
            self.qt_app.processEvents()

        self.assertEqual(spy.count(), 1)
        self.assertEqual(spy.at(0), [["clip-0", "clip-2"]])
        choose_directory.assert_called_once()
        self.assertEqual(
            choose_directory.call_args.args[1],
            "Select export folder for 2 selected Clips",
        )
        window.workspace.set_batch_export_state(
            active=True,
            message="Exporting 2 selected Clips...",
        )
        window.workspace.set_batch_export_progress(
            {
                "completed": 1,
                "total": 2,
                "success_count": 1,
                "failure_count": 0,
            }
        )
        self.assertEqual(window.workspace.batch_export_progress.maximum(), 2)
        self.assertEqual(window.workspace.batch_export_progress.value(), 1)
        self.assertIn("1/2 complete", window.workspace.workspace_status_label.text())
        window.workspace.set_batch_export_state(
            active=False,
            message="Batch export complete.",
        )

    def test_batch_export_status_shows_feeds_destination_before_worker_starts(self):
        window = self.create_window()
        output_root = Path(self.temp_dir.name) / "normal-video-export"
        with patch(
            "clip_labeler.app.QFileDialog.getExistingDirectory",
            return_value=str(output_root),
        ), patch.object(window._export_pool, "start") as start_worker:
            window._export_selected_clips(["clip-id"])

        self.assertIn(str(output_root / "feeds"), window.workspace.workspace_status_label.text())
        self.assertIn(str(output_root / "feeds"), window.statusBar().currentMessage())
        self.assertTrue(start_worker.called)
        window._export_worker = None

    def test_single_export_uses_directory_picker_and_previews_feeds_destination(self):
        window = self.create_window()
        self.assertFalse(window.developer_mode)
        self.assertIsNone(window.developer_page)
        self.assertIsNone(window.export_training_button)
        self.assertTrue(window.export_clip_button.isEnabled())
        output_root = Path(self.temp_dir.name) / "single-video-export"
        window._selected_clip_id = lambda: "clip-id"
        with patch(
            "clip_labeler.app.QFileDialog.getExistingDirectory",
            return_value=str(output_root),
        ) as choose_directory, patch.object(window._export_pool, "start") as start_worker:
            window._export_clip()

        choose_directory.assert_called_once()
        self.assertIn(str(output_root / "feeds"), window.statusBar().currentMessage())
        self.assertTrue(start_worker.called)
        window._export_worker = None

    def test_single_export_quota_limited_collection_is_reported_separately(self):
        window = self.create_window()
        window._export_worker = None
        window._clip_export_completed(
            {
                "success_count": 1,
                "manifest_path": "synthetic-manifest.json",
                "results": [{
                    "path": "synthetic-export.webm",
                    "collection": {
                        "status": "quota_limited",
                        "reason": "dataset quota reached",
                    },
                }],
            }
        )

        self.assertIn(
            "CNN collection limited by dataset quota",
            window.workspace.workspace_status_label.text(),
        )
        self.assertIn(
            "CNN collection limited by dataset quota",
            window.statusBar().currentMessage(),
        )

    def test_single_export_failure_is_reported_without_success_fallback(self):
        window = self.create_window()
        window._clip_export_completed(
            {
                "success_count": 0,
                "failures": [{"reason": "synthetic decoder failure"}],
            }
        )

        self.assertIn(
            "Clip export failed",
            window.workspace.workspace_status_label.text(),
        )

    def test_all_pages_fit_target_and_minimum_window_sizes(self):
        window = self.create_window()
        self.assertEqual(
            (window.width(), window.height()),
            (1366, 768),
        )
        self.assertEqual(
            (window.minimumWidth(), window.minimumHeight()),
            (960, 600),
        )
        window.show()
        self.qt_app.processEvents()
        for width, height in ((1366, 768), (960, 600)):
            window.resize(width, height)
            self.qt_app.processEvents()
            self.assertEqual((window.width(), window.height()), (width, height))
            window._show_page("workspace")
            self.assert_workspace_fits(window)

    def test_tag_selection_dialog_fits_available_geometry(self):
        from clip_labeler.ui.taxonomy_widgets import MainTagSelectionDialog

        dialog = MainTagSelectionDialog(TaxonomyEngine())
        dialog.show()
        self.qt_app.processEvents()
        self.assertTrue(dialog.group_combo.isHidden())
        self.assertGreater(dialog.selection_tree.topLevelItemCount(), 0)
        for available in (QRect(0, 0, 1366, 768), QRect(0, 0, 960, 600)):
            dialog.fit_to_available_geometry(available)
            self.qt_app.processEvents()
            self.assertTrue(available.contains(dialog.geometry()))
            children = (
                dialog.selection_tree,
                dialog.summary,
                dialog.findChild(QWidget, "tagSelectionDialogButtons"),
            )
            for child in children:
                self.assertIsNotNone(child)
                rect = QRect(child.mapTo(dialog, QPoint(0, 0)), child.size())
                self.assertTrue(dialog.rect().contains(rect))
            self.assertFalse(
                dialog.selection_tree.geometry().intersects(
                    dialog.summary.geometry()
                )
            )
        dialog.close()
        self.qt_app.processEvents()

    def test_main_tag_groups_cover_canonical_tags_once_and_expand(self):
        from clip_labeler.ui.taxonomy_widgets import (
            MAIN_TAG_UI_GROUP_HIERARCHY,
            MAIN_TAG_UI_GROUP_ORDER,
            MAIN_TAG_UI_SECTION_ORDER,
            MainTagSelectionDialog,
            main_tag_selection_groups,
        )

        taxonomy = TaxonomyEngine()
        original_taxonomy = taxonomy.taxonomy_snapshot()
        groups = main_tag_selection_groups(taxonomy)
        expected_hierarchy = {
            "Oral Actions & Contact": (
                "Player Oral Actions",
                "Girl Oral Actions",
                "Oral & Body Contact",
            ),
            "Manual Actions & Contact": (
                "Manual Stimulation",
                "Groping & Touching",
            ),
            "Clothing Actions": (
                "Player Removes Clothing",
                "Girl Self-Removes Clothing",
                "Player Tears Clothing",
            ),
        }
        self.assertEqual(MAIN_TAG_UI_GROUP_HIERARCHY, expected_hierarchy)
        self.assertEqual(tuple(groups), MAIN_TAG_UI_SECTION_ORDER)
        self.assertIn("Girl Stimulation & Orgasm", groups)
        self.assertNotIn("Girl Stimulation", groups)
        self.assertEqual(
            tuple(groups).index("Girl Stimulation & Orgasm"),
            MAIN_TAG_UI_SECTION_ORDER.index("Girl Stimulation & Orgasm"),
        )
        expected_parent_groups = (
            "Other / General",
            "Oral Actions & Contact",
            "Player Sexual Acts",
            "Manual Actions & Contact",
            "Teasing Actions",
            "Girl Stimulation & Orgasm",
            "Cumshots & Creampies",
            "Buttplug Actions",
            "Gloryhole Activities",
            "Classroom Lessons",
            "Food & Drink Interactions",
            "Urination & Showering",
            "Body Care & Grooming",
            "Exposure & Display",
            "Clothing Actions",
        )
        self.assertEqual(MAIN_TAG_UI_GROUP_ORDER, expected_parent_groups)
        assigned_codes = [
            code
            for entries in groups.values()
            for _display_name, code in entries
        ]
        canonical_codes = {
            code
            for code, definition in taxonomy.main_definitions.items()
            if definition.get("status") == "active"
        }
        generated_codes = {
            code
            for item_code in taxonomy.clothing_items
            for code in (
                f"remove_{item_code}",
                f"strip_{item_code}",
                f"tear_{item_code}",
            )
            if taxonomy.is_main_tag(code)
        }
        self.assertEqual(len(assigned_codes), len(set(assigned_codes)))
        self.assertEqual(set(assigned_codes), canonical_codes | generated_codes)
        self.assertEqual(
            sum(code in canonical_codes for code in assigned_codes),
            len(canonical_codes),
        )

        expected_affected_sections = {
            "Other / General": {"sex", "student"},
            "Player Oral Actions": {
                "blowjob",
                "use_mouth",
                "lick_ass",
                "lick_pussy",
            },
            "Girl Oral Actions": {"rimjob"},
            "Oral & Body Contact": {
                "kiss",
                "suck_fingers",
                "suck_nipples",
                "suck_toes",
            },
            "Manual Stimulation": {
                "finger_ass",
                "finger_pussy",
                "player_masturbate",
                "handjob",
            },
            "Groping & Touching": {
                "grope_ass",
                "grope_boobs",
                "grope_pussy",
                "grope_thighs",
                "paddle_ass",
                "pinch_nipple",
                "slap_ass",
                "slap_boobs",
                "spank_ass",
                "wedgie",
            },
            "Exposure & Display": {
                "flash_boobs",
                "flash_pussy",
                "flash_ass",
            },
            "Player Removes Clothing": {
                "remove_outer",
                "remove_upper",
                "remove_bra",
                "remove_lower",
                "remove_panties",
                "remove_socks",
                "remove_shoes",
                "remove_dress",
                "remove_onepiece",
                "remove_shirt",
                "remove_jeans",
                "remove_leggings",
                "remove_skirt",
                "remove_shorts",
                "remove_stockings",
                "remove_pantyhose",
                "remove_sneakers",
                "remove_heels",
                "remove_flats",
            },
            "Girl Self-Removes Clothing": {
                "strip_outer",
                "strip_upper",
                "strip_bra",
                "strip_lower",
                "strip_panties",
                "strip_socks",
                "strip_shoes",
                "strip_dress",
                "strip_onepiece",
                "strip_shirt",
                "strip_jeans",
                "strip_leggings",
                "strip_skirt",
                "strip_shorts",
                "strip_stockings",
                "strip_pantyhose",
            },
            "Player Tears Clothing": {
                "tear_outer",
                "tear_upper",
                "tear_bra",
                "tear_lower",
                "tear_panties",
                "tear_socks",
                "tear_dress",
                "tear_onepiece",
                "tear_shirt",
                "tear_jeans",
                "tear_leggings",
                "tear_skirt",
                "tear_shorts",
                "tear_stockings",
                "tear_pantyhose",
            },
        }
        for section_name, expected_codes in expected_affected_sections.items():
            canonical_section_codes = {
                code
                for _display_name, code in groups[section_name]
                if code in canonical_codes
            }
            self.assertEqual(canonical_section_codes, expected_codes, section_name)

        dialog = MainTagSelectionDialog(taxonomy)
        tree = dialog.selection_tree
        tree_codes = []
        self.assertEqual(
            [
                tree.topLevelItem(index).text(0)
                for index in range(tree.topLevelItemCount())
            ],
            list(MAIN_TAG_UI_GROUP_ORDER),
        )
        for index in range(tree.topLevelItemCount()):
            group_item = tree.topLevelItem(index)
            self.assertFalse(group_item.isExpanded())
            group_item.setExpanded(True)
            section_names = MAIN_TAG_UI_GROUP_HIERARCHY.get(
                group_item.text(0)
            )
            if section_names:
                visible_section_names = [
                    section_name
                    for section_name in section_names
                    if groups.get(section_name)
                ]
                self.assertEqual(
                    [
                        group_item.child(child_index).text(0)
                        for child_index in range(group_item.childCount())
                    ],
                    visible_section_names,
                )
                for child_index in range(group_item.childCount()):
                    section_item = group_item.child(child_index)
                    self.assertFalse(section_item.isExpanded())
                    section_item.setExpanded(True)
                    self.assertTrue(section_item.isExpanded())
                    for tag_index in range(section_item.childCount()):
                        item = section_item.child(tag_index)
                        tree_codes.append(item.data(0, Qt.UserRole))
                    section_item.setExpanded(False)
                    self.assertFalse(section_item.isExpanded())
            else:
                for child_index in range(group_item.childCount()):
                    item = group_item.child(child_index)
                    tree_codes.append(item.data(0, Qt.UserRole))
            group_item.setExpanded(False)
            self.assertFalse(group_item.isExpanded())
        self.assertEqual(len(tree_codes), len(set(tree_codes)))
        self.assertEqual(set(tree_codes), canonical_codes | generated_codes)
        self.assertEqual(taxonomy.taxonomy_snapshot(), original_taxonomy)
        dialog.close()

    def test_affected_main_tag_sections_select_tags(self):
        from clip_labeler.ui.taxonomy_widgets import MainTagSelectionDialog

        dialog = MainTagSelectionDialog(TaxonomyEngine())
        selection_paths = (
            ("Other / General", None, "sex"),
            ("Oral Actions & Contact", "Player Oral Actions", "use_mouth"),
            ("Oral Actions & Contact", "Girl Oral Actions", "rimjob"),
            ("Oral Actions & Contact", "Oral & Body Contact", "suck_toes"),
            ("Manual Actions & Contact", "Manual Stimulation", "finger_pussy"),
            ("Manual Actions & Contact", "Groping & Touching", "pinch_nipple"),
            ("Exposure & Display", None, "flash_ass"),
            ("Clothing Actions", "Player Removes Clothing", "remove_bra"),
            ("Clothing Actions", "Girl Self-Removes Clothing", "strip_shirt"),
            ("Clothing Actions", "Player Tears Clothing", "tear_shirt"),
        )
        for parent_name, section_name, code in selection_paths:
            with self.subTest(parent=parent_name, section=section_name, code=code):
                parent = next(
                    dialog.selection_tree.topLevelItem(index)
                    for index in range(dialog.selection_tree.topLevelItemCount())
                    if dialog.selection_tree.topLevelItem(index).text(0)
                    == parent_name
                )
                parent.setExpanded(True)
                item_parent = parent
                if section_name is not None:
                    item_parent = next(
                        parent.child(index)
                        for index in range(parent.childCount())
                        if parent.child(index).text(0) == section_name
                    )
                    item_parent.setExpanded(True)
                tag_item = next(
                    item_parent.child(index)
                    for index in range(item_parent.childCount())
                    if item_parent.child(index).data(0, Qt.UserRole) == code
                )
                tag_item.setSelected(True)
                self.assertEqual(dialog.selected_codes(), [code])
                dialog.selection_tree.clearSelection()
                parent.setExpanded(False)
        dialog.close()

    def test_grouped_main_tag_selector_saves_selection_from_group(self):
        from clip_labeler.ui.taxonomy_widgets import (
            AnnotationEditor,
            MainTagSelectionDialog,
        )

        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        source_id = "grouped-main-tag-source"
        window.database.create_source_video(
            source_id,
            dataset_id,
            str(self.temp_path / "grouped-main-tag.mp4"),
            metadata={"duration_ms": 10_000},
        )
        clip = window.database.create_clip(
            "grouped-main-tag-clip", dataset_id, source_id, 0, 1000
        )
        editor = AnnotationEditor(window.taxonomy)
        saved = []
        editor.saveRequested.connect(
            lambda mains, subs, metadata: saved.append(
                window.annotations.save_annotation(
                    clip["id"], mains, subs, modifier_metadata=metadata
                )
            )
        )
        editor.set_clip(clip, None)
        editor.show()
        self.qt_app.processEvents()

        def choose_nested_clothing_tag(dialog):
            for index in range(dialog.selection_tree.topLevelItemCount()):
                parent_item = dialog.selection_tree.topLevelItem(index)
                if parent_item.text(0) != "Clothing Actions":
                    continue
                parent_item.setExpanded(True)
                for section_index in range(parent_item.childCount()):
                    section_item = parent_item.child(section_index)
                    if section_item.text(0) != "Player Tears Clothing":
                        continue
                    section_item.setExpanded(True)
                    for tag_index in range(section_item.childCount()):
                        tag_item = section_item.child(tag_index)
                        if tag_item.data(0, Qt.UserRole) == "tear_shirt":
                            tag_item.setSelected(True)
                            return QDialog.Accepted
            self.fail("Player Tears Clothing section was not available.")

        with patch.object(
            MainTagSelectionDialog,
            "exec",
            new=choose_nested_clothing_tag,
        ):
            QTest.mouseClick(editor.main_tag_1, Qt.LeftButton)

        self.assertEqual(editor.main_tag_1.currentData(), "tear_shirt")
        self.assertTrue(editor.save_button.isEnabled())
        self.assertEqual(editor.attributes_1.selected_values(), [])
        editor._save_annotation()
        self.assertEqual(
            json.loads(saved[0]["main_tags_json"]),
            [{"code": "tear_shirt", "attributes": []}],
        )

    def test_main_tag_attributes_are_optional_through_save_and_reload(self):
        from clip_labeler.ui.taxonomy_widgets import AnnotationEditor

        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        source_id = "optional-main-attributes-source"
        window.database.create_source_video(
            source_id,
            dataset_id,
            str(self.temp_path / "optional-main-attributes.mp4"),
            metadata={"duration_ms": 10_000},
        )
        clip = window.database.create_clip(
            "optional-main-attributes-clip", dataset_id, source_id, 0, 1000
        )
        editor = AnnotationEditor(window.taxonomy)
        saved = []
        editor.saveRequested.connect(
            lambda mains, subs, metadata: saved.append(
                window.annotations.save_annotation(
                    clip["id"], mains, subs, modifier_metadata=metadata
                )
            )
        )
        editor.set_clip(clip, None)
        editor.main_tag_1.setCurrentIndex(
            editor.main_tag_1.findData("fuck_pussy")
        )
        self.assertEqual(editor.attributes_1.selected_values(), [])
        self.assertIsNone(editor.attributes_1.selected_modifier())
        self.assertEqual(
            [
                editor.attributes_1.modifier_combo.itemData(index)
                for index in range(editor.attributes_1.modifier_combo.count())
            ],
            [None, "not", "only", "ignore"],
        )
        self.assertTrue(editor.save_button.isEnabled())
        editor._save_annotation()
        self.assertEqual(
            json.loads(saved[-1]["main_tags_json"]),
            [{"code": "fuck_pussy", "attributes": []}],
        )

        editor.set_clip(clip, window.database.latest_annotation(clip["id"]))
        self.assertEqual(editor.attributes_1.selected_values(), [])
        self.assertFalse(editor.save_button.isEnabled())
        editor.attributes_1.items["orgasm"].setSelected(True)
        editor._save_annotation()
        self.assertEqual(
            json.loads(saved[-1]["main_tags_json"]),
            [{"code": "fuck_pussy", "attributes": ["orgasm"]}],
        )

        editor.set_clip(clip, window.database.latest_annotation(clip["id"]))
        self.assertEqual(editor.attributes_1.selected_values(), ["orgasm"])
        editor.attributes_1.items["orgasm"].setSelected(False)
        self.assertEqual(editor.attributes_1.selected_values(), [])
        self.assertTrue(editor.save_button.isEnabled())
        editor._save_annotation()
        reloaded = window.database.latest_annotation(clip["id"])
        self.assertEqual(
            json.loads(reloaded["main_tags_json"]),
            [{"code": "fuck_pussy", "attributes": []}],
        )
        editor.set_clip(clip, reloaded)
        self.assertEqual(editor.attributes_1.selected_values(), [])
        self.assertFalse(editor.save_button.isEnabled())
        for modifier in ("not", "only", "ignore"):
            editor.attributes_1.modifier_combo.setCurrentIndex(
                editor.attributes_1.modifier_combo.findData(modifier)
            )
            self.assertEqual(
                editor.attributes_1.selected_modifier(), modifier
            )
            self.assertTrue(editor.attributes_1.has_valid_selection())
        editor.attributes_1.modifier_combo.setCurrentIndex(0)
        self.assertIsNone(editor.attributes_1.selected_modifier())
        self.assertEqual(len(saved), 3)
        editor.close()

    def test_long_exports_run_without_blocking_the_gui_thread(self):
        window = self.create_window()
        reported_errors = []
        report_error_patch = patch.object(
            window,
            "_report_error",
            side_effect=lambda title, error: reported_errors.append(
                (title, str(error))
            ),
        )
        report_error_patch.start()
        self.addCleanup(report_error_patch.stop)
        dataset_id = window._selected_annotation_dataset_id()
        imported = window.annotations.import_video(dataset_id, str(SAMPLE_VIDEO))
        clip = window.annotations.create_clip(
            dataset_id, imported["id"], 1000, 3000
        )
        window._refresh_annotation_data()
        window.source_combo.setCurrentIndex(
            window.source_combo.findData(imported["id"])
        )
        window._refresh_workspace_clips(clip["id"])
        main_thread = threading.get_ident()
        worker_threads = []
        ticks = []
        timer = QTimer(window)
        timer.timeout.connect(lambda: ticks.append(True))
        timer.start(5)

        target = self.temp_path / "async-export.webm"
        def delayed_export_many(_service, _clip_ids, destination, **_kwargs):
            destination = Path(destination)
            worker_threads.append(threading.get_ident())
            time.sleep(0.25)
            return {
                "success_count": 1,
                "failure_count": 0,
                "manifest_path": str(destination / "manifest.json"),
                "results": [{
                    "path": str(destination / "feeds" / target.name),
                    "collection": {"status": "not_attempted"},
                }],
            }

        with patch(
            "clip_labeler.app.QFileDialog.getExistingDirectory",
            return_value=str(target.parent),
        ), patch.object(
            ClipWebMExportService, "export_many", new=delayed_export_many
        ):
            window._export_clip()
            self.assertFalse(window.export_clip_button.isEnabled())
            QTest.qWait(100)
            self.assertGreater(len(ticks), 0)
            self.assertTrue(window._export_pool.waitForDone(5000))
            self.qt_app.processEvents()
        timer.stop()
        self.assertEqual(len(worker_threads), 1)
        self.assertNotEqual(worker_threads[0], main_thread)
        self.assertTrue(window.export_clip_button.isEnabled())
        self.assertIn("Clip exported", window.statusBar().currentMessage())
        self.assertEqual(reported_errors, [])

        window.developer_mode_checkbox.setChecked(True)
        window._show_page("developer")
        training = window.training_exporter.create_dataset(
            "async-training",
            "Async Export Test",
            "yolo_detection_v1",
            dataset_id,
        )
        window._refresh_training_datasets()
        window.training_dataset_combo.setCurrentIndex(
            window.training_dataset_combo.findData(training["id"])
        )

        training_destinations = []
        def delayed_training_export(_service, _training_id, _destination, **_kwargs):
            worker_threads.append(threading.get_ident())
            time.sleep(0.25)
            training_destinations.append(str(_destination))
            return {
                "path": str(_destination),
                "example_count": 0,
                "task": "yolo_action_event",
                "warning": False,
            }

        with patch.object(
            TrainingDatasetService, "export_managed", new=delayed_training_export
        ), patch.object(window, "_refresh_dataset_inspection") as refresh_inspection:
            window._export_training_dataset()
            self.assertFalse(window.export_training_button.isEnabled())
            QTest.qWait(100)
            self.assertGreater(len(ticks), 0)
            self.assertTrue(window._export_pool.waitForDone(5000))
            self.qt_app.processEvents()
        timer.stop()
        self.assertEqual(len(worker_threads), 2)
        self.assertTrue(all(thread_id != main_thread for thread_id in worker_threads))
        self.assertTrue(window.export_training_button.isEnabled())
        self.assertIn("0 frame sample(s) persisted", window.statusBar().currentMessage())
        self.assertIn(training_destinations[0], window.statusBar().currentMessage())
        refresh_inspection.assert_called_once_with("yolo_action_event")
        self.assertEqual(reported_errors, [])

    def test_training_export_callback_rejects_malformed_results_and_cleans_up(self):
        window = self.create_window()
        reported_errors = []
        shown_results = []
        with patch.object(
            window,
            "_report_error",
            side_effect=lambda title, error: reported_errors.append(
                (title, str(error))
            ),
        ), patch.object(
            window,
            "_show_dataset_export_result",
            side_effect=lambda result, summary: shown_results.append(
                (result, summary)
            ),
        ):
            for result, expected_error in (
                ({"example_count": 0}, "destination path"),
                ({"path": str(self.temp_path / "missing-count")}, "example count"),
                (["not", "an", "object"], "non-object"),
            ):
                with self.subTest(result=result):
                    window._training_export_worker = object()
                    window._set_export_buttons_enabled(False)
                    window._training_export_completed(result)

                    self.assertIsNone(window._training_export_worker)
                    self.assertTrue(window.export_clip_button.isEnabled())
                    self.assertIn(expected_error, window.statusBar().currentMessage())
                    self.assertIn(expected_error, reported_errors[-1][1])
                    self.assertEqual(shown_results, [])

        self.assertEqual(len(reported_errors), 3)
        self.assertTrue(
            all(title == "Model-specific Dataset Export failed" for title, _ in reported_errors)
        )

    def test_malformed_training_export_finishes_pending_developer_disposal(self):
        window = self.create_window()
        reported_errors = []
        with patch.object(
            window,
            "_report_error",
            side_effect=lambda title, error: reported_errors.append(
                (title, str(error))
            ),
        ):
            window.developer_mode_checkbox.setChecked(True)
            window._show_page("developer")
            page = window.developer_page
            window._training_export_worker = object()
            window._set_export_buttons_enabled(False)

            window.developer_mode_checkbox.setChecked(False)
            self.assertIs(window.developer_page, page)
            self.assertTrue(window._developer_page_disposal_pending)

            window._training_export_completed({"example_count": 0})
            deadline = time.monotonic() + 5
            while window.developer_page is not None and time.monotonic() < deadline:
                self.qt_app.processEvents()
                QTest.qWait(10)

        self.assertIsNone(window.developer_page)
        self.assertIsNone(window._training_export_worker)
        self.assertTrue(window.export_clip_button.isEnabled())
        self.assertEqual(len(reported_errors), 1)
        self.assertIn("destination path", reported_errors[0][1])

    def test_training_export_worker_exception_restores_controls(self):
        window = self.create_window()
        reported_errors = []
        with patch.object(
            window,
            "_report_error",
            side_effect=lambda title, error: reported_errors.append(
                (title, str(error))
            ),
        ):
            started = threading.Event()
            release = threading.Event()

            def fail_export():
                started.set()
                if not release.wait(5):
                    raise TimeoutError("Test export worker was not released.")
                raise RuntimeError("fixture export failure")

            worker = FunctionWorker(
                fail_export,
                task_context=("training_export", "worker-error-test"),
            )
            worker.signals.failed.connect(window._background_failed)
            window._training_export_worker = worker
            window._set_export_buttons_enabled(False)
            window._export_pool.start(worker)
            try:
                self.assertTrue(started.wait(2))
                release.set()
                self.assertTrue(window._export_pool.waitForDone(5000))
                self.qt_app.processEvents()
            finally:
                release.set()

        self.assertIsNone(window._training_export_worker)
        self.assertTrue(window.export_clip_button.isEnabled())
        self.assertEqual(len(reported_errors), 1)
        self.assertIn("fixture export failure", reported_errors[0][1])

    def test_developer_disposal_waits_for_dataset_inspection_worker(self):
        window = self.create_window()
        window.developer_mode_checkbox.setChecked(True)
        window._show_page("developer")
        window.dataset_storage_root = str(
            self.temp_path / "inspection-lifecycle-missing-root"
        )
        page = window.developer_page
        started = threading.Event()
        release = threading.Event()
        original_inspect = YoloActionEventInspectionService.inspect

        def delayed_inspect(service):
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test inspection was not released.")
            return original_inspect(service)

        refresh = window.findChild(
            QPushButton, "refresh_yolo_action_event_inspection"
        )
        with patch.object(
            YoloActionEventInspectionService, "inspect", delayed_inspect
        ):
            refresh.click()
            try:
                self.assertTrue(started.wait(2))
                window.developer_mode_checkbox.setChecked(False)
                self.assertIs(window.developer_page, page)
                self.assertEqual(window.page_stack.indexOf(page), -1)

                window.developer_mode_checkbox.setChecked(True)
                window._show_page("developer")
                self.assertIs(window.developer_page, page)

                window.developer_mode_checkbox.setChecked(False)
                release.set()
                deadline = time.monotonic() + 5
                while window.developer_page is not None and time.monotonic() < deadline:
                    self.qt_app.processEvents()
                    QTest.qWait(10)
                self.qt_app.sendPostedEvents(None, QEvent.DeferredDelete)
                self.qt_app.processEvents()
                self.assertIsNone(window.developer_page)
            finally:
                release.set()

    def test_disabling_developer_defers_page_disposal_until_callback_finishes(self):
        window = self.create_window()
        window.developer_mode_checkbox.setChecked(True)
        window._show_page("developer")
        page = window.developer_page
        tabs = window.developer_tabs
        export_pool = window._export_pool
        action_pool = window._action_pool
        started = threading.Event()
        release = threading.Event()

        def finish_training_export():
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test worker was not released.")
            return {
                "path": str(self.temp_path / "lifecycle-export"),
                "example_count": 0,
                "task": None,
                "warning": False,
            }

        worker = FunctionWorker(
            finish_training_export,
            task_context=("training_export", "lifecycle-test"),
        )
        worker.signals.completed.connect(window._training_export_completed)
        window._training_export_worker = worker
        window._export_pool.start(worker)
        try:
            self.assertTrue(started.wait(2))
            window.developer_mode_checkbox.setChecked(False)
            self.assertIs(window.developer_page, page)
            self.assertEqual(window.page_stack.indexOf(page), -1)
            self.assertIsNotNone(window.training_dataset_combo)

            window.developer_mode_checkbox.setChecked(True)
            window._show_page("developer")
            self.assertIs(window.developer_page, page)
            self.assertIs(window.developer_tabs, tabs)
            self.assertIs(window._training_export_worker, worker)
            self.assertIs(window._export_pool, export_pool)
            self.assertIs(window._action_pool, action_pool)

            window.developer_mode_checkbox.setChecked(False)
            self.assertIs(window.developer_page, page)
            release.set()
            deadline = time.monotonic() + 5
            while window.developer_page is not None and time.monotonic() < deadline:
                self.qt_app.processEvents()
                QTest.qWait(10)
            self.qt_app.sendPostedEvents(None, QEvent.DeferredDelete)
            self.qt_app.processEvents()
            self.assertIsNone(window.developer_page)
            self.assertTrue(window.export_clip_button.isEnabled())
            self.assertIsNone(window.training_dataset_combo)
        finally:
            release.set()

    def test_close_with_synthetic_unannotated_clip_is_not_reported_unsaved(self):
        window = self.create_window()
        window.show()
        window.workspace.inspector.set_clip(
            {
                "id": "layout-test-clip",
                "source_path": "Synthetic layout clip.mp4",
                "start_ms": 0,
                "end_ms": 1000,
                "workflow_status": "approved",
                "clip_revision": 1,
            },
            None,
            1000,
        )
        self.qt_app.processEvents()

        self.assertFalse(window.workspace.inspector.has_unsaved_changes)
        window.close()
        deadline = time.monotonic() + 5
        while not window._shutdown_complete and time.monotonic() < deadline:
            self.qt_app.processEvents()
            QTest.qWait(20)

        self.assertTrue(window._shutdown_complete)
        self.assertFalse(window.isVisible())
        self.assertFalse(window._background_work_pending())

    def test_close_waits_for_active_background_worker_before_database_cleanup(self):
        window = self.create_window()
        window.show()
        started = threading.Event()

        def delayed_task():
            started.set()
            time.sleep(0.2)

        worker = FunctionWorker(delayed_task)
        window._media_pool.start(worker)
        self.assertTrue(started.wait(5))
        window.close()
        self.assertTrue(window._shutdown_requested)
        QTest.qWait(600)
        self.assertTrue(window._shutdown_complete)
        self.assertFalse(window.isVisible())
        with self.assertRaisesRegex(RuntimeError, "Database is closed"):
            window.database.connection.execute("SELECT 1")

    def test_real_video_import_metadata_preview_seek_and_thumbnail_decode(self):
        window = self.create_window()
        imported = window.annotations.import_video(
            window._selected_annotation_dataset_id(), str(SAMPLE_VIDEO)
        )
        window._refresh_annotation_data()
        window.source_combo.setCurrentIndex(
            window.source_combo.findData(imported["id"])
        )
        self.qt_app.processEvents()

        source = window.database.get_source_video(imported["id"])
        metadata = window._source_metadata[imported["id"]]
        self.assertEqual(source["source_path"], str(SAMPLE_VIDEO.resolve()))
        self.assertGreater(metadata["duration_ms"], 0)
        self.assertGreater(metadata["width"], 0)
        self.assertTrue(
            window.workspace.preview.player.source().toLocalFile().endswith(
                SAMPLE_VIDEO.name
            )
        )
        seek_events = []
        window.workspace.preview.seekRequested.connect(seek_events.append)
        window.workspace.preview.seek_to(2000)
        self.assertEqual(seek_events[-1], 2000)
        self.assertEqual(window.workspace.preview.seek_slider.value(), 2000)
        deadline = 0
        while (
            window.workspace.preview.player.mediaStatus()
            != QMediaPlayer.MediaStatus.LoadedMedia
            and deadline < 5000
        ):
            QTest.qWait(100)
            deadline += 100
        self.assertEqual(
            window.workspace.preview.player.mediaStatus(),
            QMediaPlayer.MediaStatus.LoadedMedia,
            window.workspace.preview.player.errorString(),
        )
        self.assertEqual(window.workspace.preview.player.position(), 2000)

        clip = window.annotations.create_clip(
            window._selected_annotation_dataset_id(), imported["id"], 1000, 5000
        )
        window._queue_thumbnail(clip)
        thumbnail = window.thumbnail_directory / f"{clip['id']}-1.jpg"
        deadline = 0
        while not thumbnail.is_file() and deadline < 10000:
            self.qt_app.processEvents()
            QTest.qWait(50)
            deadline += 50
        self.assertTrue(thumbnail.is_file())
        frame_metadata = self.media.probe_image(thumbnail)
        self.assertGreater(frame_metadata["width"], 0)
        self.assertGreater(frame_metadata["height"], 0)

    def test_timeline_renders_intervals_seeks_selects_and_edits_boundaries(self):
        timeline = TimelineWidget()
        timeline.resize(500, 78)
        timeline.set_duration(10_000)
        timeline.set_intervals(
            [
                {
                    "id": "clip-1",
                    "start_ms": 2000,
                    "end_ms": 4000,
                    "workflow_status": "proposed",
                }
            ]
        )
        timeline.show()
        self.qt_app.processEvents()
        image = timeline.grab().toImage()
        self.assertNotEqual(image.pixelColor(110, 39), QColor("#263143"))
        selected = []
        seeks = []
        changed = []
        timeline.intervalSelected.connect(selected.append)
        timeline.seekRequested.connect(seeks.append)
        timeline.intervalChanged.connect(lambda *args: changed.append(args))

        QTest.mouseClick(timeline, Qt.LeftButton, pos=QPoint(160, 40))
        self.assertEqual(selected, ["clip-1"])
        QTest.mouseClick(timeline, Qt.LeftButton, pos=QPoint(250, 40))
        self.assertTrue(seeks)
        QTest.mousePress(timeline, Qt.LeftButton, pos=QPoint(203, 40))
        QTest.mouseMove(timeline, QPoint(297, 40), 30)
        QTest.mouseRelease(timeline, Qt.LeftButton, pos=QPoint(297, 40))
        self.assertTrue(changed)
        self.assertGreaterEqual(timeline.intervals[0]["end_ms"], 5900)

    def test_browser_filters_all_review_states_and_empty_state(self):
        browser = ClipBrowser(lambda _clip: None)
        clips = [
            {"id": "p", "start_ms": 0, "end_ms": 1000, "workflow_status": "proposed"},
            {"id": "a", "start_ms": 0, "end_ms": 1000, "workflow_status": "approved"},
            {"id": "r", "start_ms": 0, "end_ms": 1000, "workflow_status": "rejected"},
            {"id": "e", "start_ms": 0, "end_ms": 1000, "workflow_status": None},
        ]
        browser.set_clips(clips)
        self.assertEqual(browser.card_layout.count(), 4)
        for value in ("proposed", "approved", "rejected", "existing"):
            index = browser.filter_combo.findData(value)
            browser.filter_combo.setCurrentIndex(index)
            self.assertEqual(browser.card_layout.count(), 1)
        browser.filter_combo.setCurrentIndex(
            browser.filter_combo.findData("proposed")
        )
        browser.set_clips([])
        self.assertFalse(browser.empty_state.isHidden())
        self.assertEqual(browser.card_layout.count(), 0)

    def test_selecting_browser_card_updates_timeline_preview_and_inspector(self):
        window = self.create_window()
        imported = window.annotations.import_video(
            window._selected_annotation_dataset_id(), str(SAMPLE_VIDEO)
        )
        clip = window.database.create_clip(
            "legacy-clip",
            window._selected_annotation_dataset_id(),
            imported["id"],
            1000,
            4000,
        )
        window._refresh_annotation_data()
        window.source_combo.setCurrentIndex(
            window.source_combo.findData(imported["id"])
        )
        window.workspace.set_clips(
            window.database.list_clips(window._selected_annotation_dataset_id()),
            None,
            None,
            window._source_metadata[imported["id"]]["duration_ms"],
        )
        window.workspace.browser.selectionChanged.emit("legacy-clip")
        deadline = 0
        while (
            window.workspace.preview.player.mediaStatus()
            != QMediaPlayer.MediaStatus.LoadedMedia
            and deadline < 5000
        ):
            QTest.qWait(100)
            deadline += 100
        self.assertEqual(window.workspace.timeline.selected_clip_id, "legacy-clip")
        self.assertEqual(window.workspace.inspector._clip["id"], "legacy-clip")
        self.assertIn(
            "REVIEW HISTORY NOT RECORDED",
            window.workspace.inspector.status.text(),
        )
        self.assertIsNone(
            window.workspace.inspector.annotation_editor.main_tag_1.currentData()
        )
        self.assertFalse(window.workspace.inspector.approve_button.isVisible())
        self.assertEqual(
            window.workspace.preview.seek_slider.value(), clip["start_ms"]
        )
        self.assertEqual(window.workspace.preview.player.position(), clip["start_ms"])

    def test_browser_arrow_keys_navigate_visible_clips(self):
        browser = ClipBrowser(lambda _clip: None)
        browser.resize(320, 420)
        browser.set_clips(
            [
                {
                    "id": "proposal-1",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "workflow_status": "proposed",
                },
                {
                    "id": "approved-1",
                    "start_ms": 1000,
                    "end_ms": 2000,
                    "workflow_status": "approved",
                },
                {
                    "id": "proposal-2",
                    "start_ms": 2000,
                    "end_ms": 3000,
                    "workflow_status": "proposed",
                },
            ]
        )
        selected = []

        def select_clip(clip_id):
            selected.append(clip_id)
            browser.set_selected(clip_id)

        browser.selectionChanged.connect(select_clip)
        browser.show()
        self.qt_app.processEvents()
        browser.set_selected("proposal-1")
        browser.setFocus()

        QTest.keyClick(browser, Qt.Key_Down)
        self.assertEqual(selected[-1], "approved-1")

        browser.filter_combo.setCurrentIndex(
            browser.filter_combo.findData("proposed")
        )
        QTest.keyClick(browser, Qt.Key_Up)
        self.assertEqual(selected[-1], "proposal-2")
        browser.close()

    def test_manual_proposal_default_is_ten_seconds_and_clamps_to_source(self):
        inspector = ClipInspector(TaxonomyEngine())
        inspector.set_clip(None, None, 30_000)
        self.assertEqual(inspector.start_spin.value(), 0)
        self.assertEqual(inspector.end_spin.value(), 10_000)
        intervals = []
        inspector.createProposalRequested.connect(
            lambda start, end: intervals.append((start, end))
        )
        inspector.create_button.click()
        self.assertEqual(intervals, [(0, 10_000)])

        inspector.set_clip(None, None, 6_000)
        self.assertEqual(inspector.end_spin.value(), 6_000)

    def test_clearing_preview_releases_its_media_source(self):
        preview = VideoPreview()
        preview.load(SAMPLE_VIDEO, duration_ms=30_000)
        self.assertFalse(preview.player.source().isEmpty())
        deadline = 0
        while (
            preview.player.mediaStatus() != QMediaPlayer.MediaStatus.LoadedMedia
            and deadline < 5000
        ):
            QTest.qWait(100)
            deadline += 100
        self.assertEqual(preview.player.mediaStatus(), QMediaPlayer.MediaStatus.LoadedMedia)
        preview.clear()
        self.assertTrue(preview.player.source().isEmpty())
        preview.deleteLater()
        self.qt_app.sendPostedEvents(None, QEvent.DeferredDelete)

    def test_manual_proposal_creation_and_acceptance_persist(self):
        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        imported = window.annotations.import_video(dataset_id, str(SAMPLE_VIDEO))
        window._refresh_annotation_data()
        window.source_combo.setCurrentIndex(
            window.source_combo.findData(imported["id"])
        )
        inspector = window.workspace.inspector
        inspector.start_spin.setValue(1000)
        inspector.end_spin.setValue(4000)
        inspector.create_button.click()

        clip_id = window._selected_clip_id()
        self.assertIsNotNone(clip_id)
        self.assertEqual(
            window.database.get_clip_workflow_state(clip_id)["status"],
            "proposed",
        )
        inspector.start_spin.setValue(1100)
        self.assertFalse(inspector.approve_button.isEnabled())
        inspector.adjust_button.click()
        self.assertEqual(window.database.get_clip(clip_id)["start_ms"], 1100)
        self.assertEqual(
            window.database.get_clip_workflow_state(clip_id)["status"],
            "proposed",
        )
        self.assertTrue(inspector.approve_button.isEnabled())
        inspector.approve_button.click()
        self.assertEqual(
            window.database.get_clip_workflow_state(clip_id)["status"],
            "approved",
        )

    def test_add_clip_captures_current_player_position_and_preserves_playback(self):
        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        imported = window.annotations.import_video(dataset_id, str(SAMPLE_VIDEO))
        window._refresh_annotation_data()
        window.source_combo.setCurrentIndex(
            window.source_combo.findData(imported["id"])
        )
        preview = window.workspace.preview
        deadline = 0
        while (
            preview.player.mediaStatus() != QMediaPlayer.MediaStatus.LoadedMedia
            and deadline < 5000
        ):
            QTest.qWait(100)
            deadline += 100
        self.assertEqual(preview.player.mediaStatus(), QMediaPlayer.MediaStatus.LoadedMedia)
        preview.seek_to(2000)
        captured_position = preview.player.position()
        with patch.object(
            preview.player, "playbackState", return_value=QMediaPlayer.PlayingState
        ), patch.object(
            preview.player, "position", return_value=captured_position
        ), patch.object(preview.player, "pause", wraps=preview.player.pause) as pause:
            preview.add_clip_button.click()
            pause.assert_not_called()

        clip_id = window._selected_clip_id()
        clip = window.database.get_clip(clip_id)
        self.assertEqual(clip["start_ms"], captured_position)
        self.assertEqual(
            clip["end_ms"],
            min(
                preview.duration_ms,
                captured_position
                + min(10_000, window.maximum_clip_duration_seconds * 1000),
            ),
        )
        self.assertEqual(window.database.get_clip_workflow_state(clip_id)["status"], "proposed")

    def test_clip_inspector_tracks_unsaved_annotation_and_boundary_edits(self):
        inspector = ClipInspector(TaxonomyEngine())
        clip = {
            "id": "clip-1",
            "source_path": "synthetic.mp4",
            "start_ms": 1000,
            "end_ms": 2000,
            "workflow_status": None,
        }
        inspector.set_clip(clip, None, 10_000)
        self.assertFalse(inspector.has_unsaved_changes)
        inspector.start_spin.setValue(1500)
        self.assertTrue(inspector.has_unsaved_changes)
        self.assertFalse(inspector.boundary_hint.isHidden())
        inspector.discard_unsaved_changes()
        self.assertFalse(inspector.has_unsaved_changes)

        annotation = {
            "id": "annotation-1",
            "revision": 1,
            "main_tags_json": "[]",
            "sub_tags_json": "[]",
            "modifier_metadata_json": "{}",
            "review_status": "unverified",
            "origin": "user_created",
        }
        editor = inspector.annotation_editor
        editor.set_clip({"id": "clip-1"}, annotation)
        self.assertFalse(editor.has_unsaved_changes)
        first_code = next(
            code for code, definition in editor.taxonomy.main_definitions.items()
            if definition.get("status") == "active"
        )
        editor.main_tag_1.setCurrentIndex(editor.main_tag_1.findData(first_code))
        self.assertTrue(editor.has_unsaved_changes)
        self.assertTrue(editor.save_button.isEnabled())
        editor.discard_unsaved_changes = lambda: None
        editor._save_annotation()
        self.assertIn("saveRequested", dir(editor))

    def test_main_tag_dialog_selection_and_clear_mark_synthetic_clip_dirty(self):
        from clip_labeler.ui.taxonomy_widgets import AnnotationEditor

        editor = AnnotationEditor(TaxonomyEngine())
        editor.set_clip({"id": "synthetic-clip"}, None)
        self.assertFalse(editor.has_unsaved_changes)

        active_codes = [
            code
            for code, definition in editor.taxonomy.main_definitions.items()
            if definition.get("status") == "active"
        ]
        editor.main_tag_1.setCurrentIndex(editor.main_tag_1.findData(active_codes[0]))
        self.assertTrue(editor.has_unsaved_changes)

        editor.main_tag_1.setCurrentIndex(0)
        self.assertTrue(editor.has_unsaved_changes)

        editor.set_clip({"id": "synthetic-clip"}, None)
        self.assertFalse(editor.has_unsaved_changes)
        editor.main_tag_1.setCurrentIndex(editor.main_tag_1.findData(active_codes[0]))
        editor.main_tag_2.setCurrentIndex(editor.main_tag_2.findData(active_codes[1]))
        self.assertTrue(editor.has_unsaved_changes)
        editor.main_tag_2.setCurrentIndex(0)
        self.assertTrue(editor.has_unsaved_changes)

    def test_main_tag_programmatic_restoration_does_not_mark_existing_annotation_dirty(self):
        from clip_labeler.ui.taxonomy_widgets import AnnotationEditor

        editor = AnnotationEditor(TaxonomyEngine())
        active_code = next(
            code
            for code, definition in editor.taxonomy.main_definitions.items()
            if definition.get("status") == "active"
        )
        annotation = {
            "id": "annotation-1",
            "revision": 1,
            "main_tags_json": json.dumps([{"code": active_code, "attributes": []}]),
            "sub_tags_json": "[]",
            "modifier_metadata_json": "{}",
            "review_status": "unverified",
            "origin": "user_created",
        }
        editor.set_clip({"id": "clip-1"}, annotation)
        self.assertFalse(editor.has_unsaved_changes)
        editor.set_clip({"id": "clip-1"}, annotation)
        self.assertFalse(editor.has_unsaved_changes)

    def test_boundary_validation_rejects_empty_short_and_out_of_source_intervals(self):
        validate_clip_interval(0, 100, 1000)
        for values in ((100, 100, 1000), (0, 99, 1000), (0, 1001, 1000)):
            with self.subTest(interval=values), self.assertRaises(ValueError):
                validate_clip_interval(values[0], values[1], 1000)
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            validate_clip_interval(0, 1001, 2000, 1000)

    def test_add_clip_uses_current_position_and_clamps_duration_and_source_end(self):
        workspace = VideoWorkspace(
            TaxonomyEngine(),
            lambda _clip: None,
        )
        workspace.preview.duration_ms = 25_000
        created = []
        errors = []
        workspace.createProposalRequested.connect(lambda *interval: created.append(interval))
        workspace.mediaError.connect(errors.append)
        workspace._add_clip_at_position(2_345)
        self.assertEqual(created[-1], (2_345, 12_345))
        workspace.set_maximum_clip_duration(8_000)
        workspace._add_clip_at_position(2_345)
        self.assertEqual(created[-1], (2_345, 10_345))
        workspace._add_clip_at_position(22_000)
        self.assertEqual(created[-1], (22_000, 25_000))
        workspace._add_clip_at_position(25_000)
        self.assertTrue(errors)

    def test_timeline_zoom_scroll_rejected_filter_and_maximum_boundary_edit(self):
        timeline = TimelineWidget()
        timeline.resize(500, 82)
        timeline.set_duration(1_000_000)
        timeline.set_intervals(
            [
                {"id": "p", "start_ms": 1000, "end_ms": 5000, "workflow_status": "proposed"},
                {"id": "r", "start_ms": 6000, "end_ms": 9000, "workflow_status": "rejected"},
            ]
        )
        timeline.set_zoom(100)
        timeline.set_view_fraction(0)
        self.assertEqual(len(timeline._visible_intervals()), 2)
        timeline.show_rejected = False
        self.assertEqual(
            [clip["id"] for clip in timeline._visible_intervals()], ["p"]
        )
        timeline.ensure_interval_visible(800_000, 810_000)
        self.assertTrue(800_000 <= timeline.view_start_ms + timeline._visible_duration())

        timeline.set_duration(10_000)
        timeline.set_zoom(1)
        timeline.maximum_clip_duration_ms = 2_000
        timeline.set_intervals(
            [{"id": "p", "start_ms": 1000, "end_ms": 2000, "workflow_status": "proposed"}]
        )
        timeline.select_clip("p")
        timeline.show()
        self.qt_app.processEvents()
        QTest.mousePress(
            timeline,
            Qt.LeftButton,
            pos=QPoint(round(timeline._position_x(2000)), 40),
        )
        QTest.mouseMove(timeline, QPoint(470, 40), 30)
        QTest.mouseRelease(timeline, Qt.LeftButton, pos=QPoint(470, 40))
        self.assertEqual(timeline.intervals[0]["end_ms"], 3_000)

    def test_maximum_duration_setting_persists_and_updates_workspace(self):
        window = self.create_window()
        self.assertEqual(window.maximum_clip_duration_seconds, 14)
        window.maximum_duration_combo.setCurrentIndex(
            window.maximum_duration_combo.findData(8)
        )
        self.assertEqual(window.workspace.maximum_clip_duration_ms, 8000)
        second_window = self.create_window()
        self.assertEqual(second_window.maximum_clip_duration_seconds, 8)

    def test_taxonomy_lists_enforce_required_tags_and_cardinality(self):
        from clip_labeler.ui.taxonomy_widgets import AnnotationEditor

        editor = AnnotationEditor(self.create_window().taxonomy)
        editor.set_clip({"id": "clip"}, None)
        editor.show()
        self.qt_app.processEvents()
        self.assertFalse(editor.main_tag_1.isEditable())
        self.assertFalse(editor.save_button.isEnabled())
        first_code = next(
            code for code, definition in editor.taxonomy.main_definitions.items()
            if definition.get("status") == "active"
        )
        editor.main_tag_1.setCurrentIndex(editor.main_tag_1.findData(first_code))
        self.assertTrue(editor.save_button.isEnabled())

        female = editor.attributes_1.items.get("female_")
        lesbian = editor.attributes_1.items.get("lesbian_")
        self.assertIsNotNone(female)
        self.assertIsNotNone(lesbian)
        for item in (female, lesbian):
            rect = editor.attributes_1.selection_list.visualItemRect(item)
            QTest.mouseClick(
                editor.attributes_1.selection_list.viewport(),
                Qt.LeftButton,
                pos=QPoint(rect.left() + 10, rect.center().y()),
            )
        self.assertFalse(female.isSelected())
        self.assertTrue(lesbian.isSelected())

        by_namespace = {}
        for code, definition in editor.subtags._definitions.items():
            namespace = definition["id"].partition(".")[0]
            by_namespace.setdefault(namespace, []).append(code)
        participant_codes = by_namespace["participants"]
        for code in participant_codes:
            item = editor.subtags._items[code]
            editor.subtags.selection_list.scrollToItem(item)
            self.qt_app.processEvents()
            rect = editor.subtags.selection_list.visualItemRect(item)
            QTest.mouseClick(
                editor.subtags.selection_list.viewport(),
                Qt.LeftButton,
                pos=QPoint(rect.left() + 10, rect.center().y()),
            )
        selected_participants = [
            code for code in participant_codes
            if editor.subtags._items[code].isSelected()
        ]
        self.assertEqual(len(selected_participants), 1)
        self.assertEqual(selected_participants, [participant_codes[1]])
        self.assertEqual(
            editor.subtags.selected_values(),
            [{"code": participant_codes[1], "only": False}],
        )
        editor.attributes_1.modifier_combo.setCurrentIndex(
            editor.attributes_1.modifier_combo.findData("not")
        )
        editor.attributes_1.modifier_combo.setCurrentIndex(
            editor.attributes_1.modifier_combo.findData("only")
        )
        self.assertEqual(editor.attributes_1.selected_modifier(), "only")

        unlimited = next(
            codes for namespace, codes in by_namespace.items()
            if editor.taxonomy.sub_group_rules.get(namespace, {}).get("max_values") is None
            and len(codes) >= 2
        )
        for code in unlimited:
            item = editor.subtags._items[code]
            editor.subtags.selection_list.scrollToItem(item)
            self.qt_app.processEvents()
            rect = editor.subtags.selection_list.visualItemRect(item)
            QTest.mouseClick(
                editor.subtags.selection_list.viewport(),
                Qt.LeftButton,
                pos=QPoint(rect.left() + 10, rect.center().y()),
            )
        self.assertTrue(editor.subtags._items[unlimited[0]].isSelected())
        self.assertTrue(editor.subtags._items[unlimited[1]].isSelected())
        self.assertGreater(editor.subtags.selection_list.verticalScrollBar().maximum(), 0)

    def test_selection_lists_toggle_and_restore_values(self):
        from clip_labeler.ui.taxonomy_widgets import AnnotationEditor

        editor = AnnotationEditor(self.create_window().taxonomy)
        editor.set_clip({"id": "clip"}, None)
        editor.main_tag_1.setCurrentIndex(
            editor.main_tag_1.findData(
                next(
                    code for code, definition in editor.taxonomy.main_definitions.items()
                    if definition.get("status") == "active"
                )
            )
        )
        editor.show()
        self.qt_app.processEvents()

        attribute_item = editor.attributes_1.items["orgasm"]
        attribute_rect = editor.attributes_1.selection_list.visualItemRect(attribute_item)
        QTest.mouseClick(
            editor.attributes_1.selection_list.viewport(),
            Qt.LeftButton,
            pos=QPoint(attribute_rect.left() + 10, attribute_rect.center().y()),
        )
        self.assertTrue(attribute_item.isSelected())
        QTest.mouseClick(
            editor.attributes_1.selection_list.viewport(),
            Qt.LeftButton,
            pos=QPoint(attribute_rect.left() + 10, attribute_rect.center().y()),
        )
        self.assertFalse(attribute_item.isSelected())

        sub_tag = next(iter(editor.subtags._items))
        sub_tag_item = editor.subtags._items[sub_tag]
        editor.subtags.selection_list.scrollToItem(sub_tag_item)
        self.qt_app.processEvents()
        sub_tag_rect = editor.subtags.selection_list.visualItemRect(sub_tag_item)
        QTest.mouseClick(
            editor.subtags.selection_list.viewport(),
            Qt.LeftButton,
            pos=QPoint(sub_tag_rect.left() + 10, sub_tag_rect.center().y()),
        )
        self.assertTrue(sub_tag_item.isSelected())
        self.assertIn(
            {"code": sub_tag, "only": False}, editor.subtags.selected_values()
        )
        editor.attributes_1.set_tag("example", ["orgasm"], modifier="ignore")
        editor.subtags.set_values([{"code": sub_tag, "only": True}])
        self.assertEqual(editor.attributes_1.selected_values(), ["orgasm"])
        self.assertEqual(editor.attributes_1.selected_modifier(), "ignore")
        self.assertEqual(
            editor.subtags.selected_values(), [{"code": sub_tag, "only": True}]
        )
        editor.close()

    def test_mouse_annotation_selection_persists_without_code_entry(self):
        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        imported = window.annotations.import_video(dataset_id, str(SAMPLE_VIDEO))
        source_id = imported["id"]
        clip = window.database.create_clip(
            "annotation-selection-clip", dataset_id, source_id, 1000, 5000
        )
        window._refresh_annotation_data()
        window.source_combo.setCurrentIndex(
            window.source_combo.findData(source_id)
        )
        window.show()
        self.qt_app.processEvents()
        editor = window.workspace.inspector.annotation_editor
        self.assertTrue(editor.isHidden())
        card = window.workspace.browser._cards[(clip["id"], 1)]
        QTest.mouseClick(card, Qt.LeftButton)
        self.qt_app.processEvents()
        self.assertEqual(window.workspace.selected_clip_id, clip["id"])
        self.assertFalse(editor.isHidden())
        first_code = next(
            code for code, definition in window.taxonomy.main_definitions.items()
            if definition.get("status") == "active"
        )
        editor.main_tag_1.setCurrentIndex(editor.main_tag_1.findData(first_code))
        attribute_item = editor.attributes_1.items["orgasm"]
        attribute_rect = editor.attributes_1.selection_list.visualItemRect(
            attribute_item
        )
        QTest.mouseClick(
            editor.attributes_1.selection_list.viewport(),
            Qt.LeftButton,
            pos=QPoint(attribute_rect.left() + 10, attribute_rect.center().y()),
        )
        sub_tag = next(
            code for code, definition in window.taxonomy.sub_definitions.items()
            if window.taxonomy.sub_group_rules.get(
                definition["id"].partition(".")[0], {}
            ).get("max_values") is None
        )
        sub_tag_item = editor.subtags._items[sub_tag]
        editor.subtags.selection_list.scrollToItem(sub_tag_item)
        self.qt_app.processEvents()
        sub_tag_rect = editor.subtags.selection_list.visualItemRect(sub_tag_item)
        QTest.mouseClick(
            editor.subtags.selection_list.viewport(),
            Qt.LeftButton,
            pos=QPoint(sub_tag_rect.left() + 10, sub_tag_rect.center().y()),
        )
        editor.attributes_1.modifier_combo.setCurrentIndex(
            editor.attributes_1.modifier_combo.findData("only")
        )
        editor.save_button.click()

        annotation = window.database.latest_annotation(clip["id"])
        self.assertEqual(annotation["revision"], 1)
        self.assertEqual(
            json.loads(annotation["main_tags_json"]),
            [{
                "code": first_code,
                "attributes": ["orgasm"],
                "modifier": "only",
            }],
        )
        self.assertEqual(
            json.loads(annotation["sub_tags_json"]),
            [{"code": sub_tag, "only": False}],
        )
        self.assertEqual(annotation["review_status"], "unverified")
        self.assertEqual(annotation["origin"], "user_created")
        window._refresh_workspace_clips(clip["id"])
        restored = window.workspace.inspector.annotation_editor
        self.assertEqual(restored.attributes_1.selected_values(), ["orgasm"])
        self.assertEqual(restored.attributes_1.selected_modifier(), "only")
        self.assertEqual(
            restored.subtags.selected_values(), [{"code": sub_tag, "only": False}]
        )

    def test_annotation_editor_remains_hidden_without_selected_clip(self):
        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        imported = window.annotations.import_video(dataset_id, str(SAMPLE_VIDEO))
        window.database.create_clip(
            "unselected-annotation-clip",
            dataset_id,
            imported["id"],
            1000,
            5000,
        )
        window._refresh_annotation_data()
        window.source_combo.setCurrentIndex(
            window.source_combo.findData(imported["id"])
        )
        window.show()
        self.qt_app.processEvents()

        self.assertIsNone(window.workspace.selected_clip_id)
        self.assertTrue(
            window.workspace.inspector.annotation_editor.isHidden()
        )

    def test_annotation_selection_uses_shared_workspace_preview_and_inspector(self):
        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        imported = window.annotations.import_video(dataset_id, str(SAMPLE_VIDEO))
        clip = window.database.create_clip(
            "annotation-preview-clip", dataset_id, imported["id"], 1000, 5000
        )
        window.annotations.save_annotation(
            clip["id"],
            [{"code": "fuck_pussy", "attributes": ["orgasm"]}],
            [{"code": "bedroom", "only": True}],
        )

        window._refresh_annotation_data()
        window.workspace.select_clip(
            clip["id"], window.database.latest_annotation(clip["id"])
        )
        self.qt_app.processEvents()

        self.assertEqual(
            Path(window.workspace.preview.player.source().toLocalFile()).resolve(),
            SAMPLE_VIDEO.resolve(),
        )
        self.assertEqual(window.workspace.selected_clip_id, clip["id"])
        editor = window.workspace.inspector.annotation_editor
        self.assertEqual(editor.main_tag_1.currentData(), "fuck_pussy")
        self.assertEqual(
            editor.subtags.selected_values(),
            [{"code": "bedroom", "only": False}],
        )
        deadline = 0
        while (
            window.workspace.preview.player.mediaStatus()
            != QMediaPlayer.MediaStatus.LoadedMedia
            and deadline < 5000
        ):
            QTest.qWait(100)
            deadline += 100
        self.assertEqual(
            window.workspace.preview.player.mediaStatus(),
            QMediaPlayer.MediaStatus.LoadedMedia,
            window.workspace.preview.player.errorString(),
        )
        self.assertEqual(window.workspace.preview.player.position(), 1000)
        self.assertEqual(len(window.findChildren(VideoPreview)), 1)

    def test_workspace_clip_selection_updates_shared_preview_position(self):
        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        imported = window.annotations.import_video(dataset_id, str(SAMPLE_VIDEO))
        first = window.database.create_clip(
            "annotation-sync-first", dataset_id, imported["id"], 1000, 5000
        )
        second = window.database.create_clip(
            "annotation-sync-second", dataset_id, imported["id"], 6000, 8000
        )
        window._refresh_annotation_data()
        window._refresh_workspace_clips(first["id"])
        self.qt_app.processEvents()

        with patch.object(
            window.workspace.preview, "load", wraps=window.workspace.preview.load
        ) as load_preview:
            window.workspace.select_clip(second["id"], None)
            self.qt_app.processEvents()
            self.assertEqual(window._selected_clip_id(), second["id"])
            self.assertEqual(window.workspace.preview.player.position(), 6000)
            load_preview.assert_not_called()

            window.workspace.select_clip(first["id"], None)
            self.qt_app.processEvents()
            self.assertEqual(window._selected_clip_id(), first["id"])
            self.assertEqual(window.workspace.preview.player.position(), 1000)

    def test_workspace_preview_pauses_when_navigating_to_settings(self):
        window = self.create_window()
        preview = window.workspace.preview
        window.show()
        self.qt_app.processEvents()
        with patch.object(preview, "pause", wraps=preview.pause) as pause_preview:
            window._show_page("settings")
        self.assertEqual(pause_preview.call_count, 1)

    def test_video_preview_clamps_explicit_playback_bounds(self):
        preview = VideoPreview()
        preview.duration_ms = 10_000
        preview.set_playback_bounds(1_000, 2_000)
        with patch.object(
            preview.player,
            "mediaStatus",
            return_value=QMediaPlayer.MediaStatus.LoadedMedia,
        ), patch.object(preview.player, "setPosition") as set_position, patch.object(
            preview.player, "pause"
        ) as pause, patch.object(
            preview.player, "position", return_value=2_100
        ):
            preview.seek_to(2_500)
            set_position.assert_called_with(2_000)
            preview._position_changed(2_100)
            pause.assert_called_once()
            self.assertEqual(preview.seek_slider.value(), 2_000)
            self.assertEqual(preview.position_label.text(), "00:02 / 00:10")
        preview.close()

    def test_workspace_source_switch_updates_the_shared_preview(self):
        window = self.create_window()
        window.show()
        self.qt_app.processEvents()
        dataset_id = window._selected_annotation_dataset_id()
        valid_source_id = "preview-switch-valid-source"
        missing_source_id = "preview-switch-missing-source"
        missing_path = self.temp_path / "preview-switch-missing.mp4"
        window.database.create_source_video(
            valid_source_id,
            dataset_id,
            str(SAMPLE_VIDEO),
            metadata={"duration_ms": 60_000, "frame_rate": "25/1"},
        )
        window.database.create_source_video(
            missing_source_id,
            dataset_id,
            str(missing_path),
            metadata={"duration_ms": 30_000, "frame_rate": "25/1"},
        )
        valid_clip = window.database.create_clip(
            "preview-switch-valid-clip",
            dataset_id,
            valid_source_id,
            1000,
            5000,
        )
        missing_clip = window.database.create_clip(
            "preview-switch-missing-clip",
            dataset_id,
            missing_source_id,
            6000,
            9000,
        )
        window._refresh_annotation_data()
        window.source_combo.setCurrentIndex(
            window.source_combo.findData(valid_source_id)
        )
        self.assertEqual(
            [clip["id"] for clip in window.workspace.browser._clips],
            [valid_clip["id"]],
        )
        deadline = 0
        while (
            window.workspace.preview.player.mediaStatus()
            != QMediaPlayer.MediaStatus.LoadedMedia
            and deadline < 5000
        ):
            QTest.qWait(50)
            deadline += 50
        self.assertEqual(
            Path(window.workspace.preview.player.source().toLocalFile()).resolve(),
            SAMPLE_VIDEO.resolve(),
        )

        with patch.object(
            window.workspace.preview.player,
            "pause",
            wraps=window.workspace.preview.player.pause,
        ) as pause_preview:
            window.source_combo.setCurrentIndex(
                window.source_combo.findData(missing_source_id)
            )
            self.qt_app.processEvents()
        self.assertGreater(pause_preview.call_count, 0)
        self.assertEqual(
            [clip["id"] for clip in window.workspace.browser._clips],
            [missing_clip["id"]],
        )
        self.assertIsNone(window._selected_clip_id())
        self.assertIn(str(missing_path), window.workspace.preview.empty_message.text())
        self.assertFalse(window.workspace.preview.empty_message.isHidden())
        self.assertTrue(window.workspace.preview._source_unavailable)
        window.workspace.preview.toggle_playback()
        self.assertNotEqual(
            window.workspace.preview.player.playbackState(),
            QMediaPlayer.PlayingState,
        )

    def test_action_suggestion_filters_candidates_without_assigning_main_tag(self):
        from clip_labeler.support.model_registry import ACTION_CLASSES
        from clip_labeler.action_candidates import (
            load_action_group_main_tag_candidates,
        )
        from clip_labeler.ui.taxonomy_widgets import MainTagSelectionDialog
        from clip_labeler.workflow import ModelSuggestionService

        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        imported = window.annotations.import_video(dataset_id, str(SAMPLE_VIDEO))
        clip = window.database.create_clip(
            "action-candidate-clip",
            dataset_id,
            imported["id"],
            1000,
            5000,
        )
        suggestion = ModelSuggestionService(window.database).record_suggestion(
            annotation_dataset_id=dataset_id,
            source_video_id=imported["id"],
            clip_id=clip["id"],
            model_id="action",
            task="action_group",
            checkpoint_ref="ai/models/action_classifier.pth",
            checkpoint_sha256="b" * 64,
            model_version="synthetic-checkpoint",
            class_id=ACTION_CLASSES["action_group_cumshot"],
            predicted_label="action_group_cumshot",
            confidence=0.82,
            timestamp_ms=3000,
            frame_width=640,
            frame_height=360,
            crop_metadata={"source_frame_identity": "synthetic-frame"},
            inference_mode="experimental_unvalidated",
        )
        window._refresh_annotation_data()
        window.workspace.select_clip(
            clip["id"], window.database.latest_annotation(clip["id"])
        )
        editor = window.workspace.inspector.annotation_editor
        candidates = load_action_group_main_tag_candidates(window.taxonomy)
        expected = candidates["action_group_cumshot"]
        self.assertEqual(editor.main_tag_1.currentData(), None)
        self.assertEqual(editor._action_candidate_codes, set(expected))
        self.assertTrue(
            set(editor.main_tag_1.itemData(index) for index in range(
                1, editor.main_tag_1.count()
            )).issubset(set(expected))
        )

        def inspect_grouped_candidates(dialog):
            dialog_codes = {
                code
                for entries in dialog._all_groups.values()
                for _display_name, code in entries
            }
            self.assertEqual(dialog_codes, set(expected))
            return QDialog.Rejected

        with patch.object(
            MainTagSelectionDialog,
            "exec",
            new=inspect_grouped_candidates,
        ):
            editor.main_tag_1.showPopup()

        window.developer_mode_checkbox.setChecked(True)
        window._show_page("developer")
        action_suggestions = window._suggestion_widgets["action"]
        yolo_suggestions = window._suggestion_widgets["yolo"]
        self.assertEqual(action_suggestions["combo"].count(), 1)
        self.assertEqual(yolo_suggestions["combo"].count(), 0)
        self.assertIsNone(action_suggestions["corrected_bbox"])
        self.assertIsNotNone(yolo_suggestions["corrected_bbox"])
        self.assertIn(
            "experimental_unvalidated",
            action_suggestions["details"].text(),
        )
        self.assertEqual(
            window.database.latest_annotation(clip["id"]),
            None,
        )

        action_suggestions["corrected_label"].setText(
            "action_group_intercourse"
        )
        window._correct_suggestion("action")
        corrected = window.database.connection.execute(
            """
            SELECT decision, final_label FROM model_suggestion_decisions
            WHERE suggestion_id = ?
            """,
            (suggestion["id"],),
        ).fetchone()
        self.assertEqual(
            (corrected["decision"], corrected["final_label"]),
            ("corrected", "action_group_intercourse"),
        )
        self.assertEqual(
            editor._action_candidate_codes,
            set(candidates["action_group_intercourse"]),
        )
        self.assertIsNone(window.database.latest_annotation(clip["id"]))

        window._reject_suggestion("action")
        self.assertIsNone(editor._action_candidate_codes)
        self.assertIn("rejected", editor.action_candidate_status.text().lower())
        self.assertEqual(
            window.database.connection.execute(
                """
                SELECT checkpoint_ref, confidence, current_status
                FROM model_suggestions WHERE id = ?
                """,
                (suggestion["id"],),
            ).fetchone()[:],
            (
                "ai/models/action_classifier.pth",
                0.82,
                "rejected",
            ),
        )

    def test_workspace_preview_handles_missing_source_path(self):
        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        missing_path = self.temp_path / "missing-source.mp4"
        window.database.create_source_video(
            "annotation-preview-missing-source",
            dataset_id,
            str(missing_path),
            metadata={"duration_ms": 30_000, "frame_rate": "25/1"},
        )
        clip = window.database.create_clip(
            "annotation-preview-missing",
            dataset_id,
            "annotation-preview-missing-source",
            1000,
            5000,
        )

        window._refresh_annotation_data()

        self.assertEqual(window.workspace.preview.player.source().toLocalFile(), "")
        self.assertIn("does not exist", window.workspace.preview.empty_message.text())
        self.assertIn(str(missing_path), window.workspace.preview.empty_message.text())
        self.assertFalse(window._thumbnail_workers)

    def test_inference_runs_in_worker_with_thread_owned_database_connection(self):
        from clip_labeler.inference import ModelInferenceService

        window = self.create_window()
        window.developer_mode_checkbox.setChecked(True)
        window._show_page("developer")
        dataset_id = window._selected_annotation_dataset_id()
        source_id = "inference-worker-source"
        window.database.create_source_video(
            source_id,
            dataset_id,
            str(self.temp_path / "inference-worker.mp4"),
            metadata={"duration_ms": 30_000, "frame_rate": "25/1"},
        )
        window.database.create_clip(
            "inference-worker-clip", dataset_id, source_id, 1000, 5000
        )
        window._refresh_annotation_data()
        window.source_combo.setCurrentIndex(
            window.source_combo.findData(source_id)
        )
        window.workspace.select_clip(
            "inference-worker-clip",
            window.database.latest_annotation("inference-worker-clip"),
        )
        thread_ids = []
        main_thread = threading.get_ident()

        def fake_inference(_service, _clip_id, *, timestamp_ms=None):
            del timestamp_ms
            thread_ids.append(threading.get_ident())
            return {
                "detection_count": 0,
                "action_results": [],
                "action_classifier_mode": "disabled",
            }

        with patch.object(
            ModelInferenceService, "suggest_clip", autospec=True,
            side_effect=fake_inference,
        ):
            window._generate_suggestions()
            deadline = 0
            while window._inference_worker is not None and deadline < 5000:
                self.qt_app.processEvents()
                QTest.qWait(20)
                deadline += 20
        self.assertEqual(len(thread_ids), 1)
        self.assertNotEqual(thread_ids[0], main_thread)
        self.assertTrue(window.infer_button.isEnabled())

    def test_video_import_metadata_and_hash_run_in_a_worker(self):
        from clip_labeler.workflow import AnnotationService

        window = self.create_window()
        main_thread = threading.get_ident()
        worker_threads = []
        original_import = AnnotationService.import_video

        def capture_thread(service, dataset_id, path):
            worker_threads.append(threading.get_ident())
            return original_import(service, dataset_id, path)

        with patch(
            "clip_labeler.app.QFileDialog.getOpenFileName",
            return_value=(str(SAMPLE_VIDEO), ""),
        ), patch.object(
            AnnotationService,
            "import_video",
            autospec=True,
            side_effect=capture_thread,
        ):
            window._import_video()
            deadline = 0
            while window._import_worker is not None and deadline < 30_000:
                self.qt_app.processEvents()
                QTest.qWait(20)
                deadline += 20
        self.assertIsNone(window._import_worker)
        self.assertEqual(len(worker_threads), 1)
        self.assertNotEqual(worker_threads[0], main_thread)
        self.assertEqual(window.source_combo.count(), 1)
        self.assertGreater(
            window._source_metadata[window.source_combo.currentData()]["duration_ms"],
            0,
        )

    def test_generate_proposals_worker_refreshes_timeline_and_clip_browser(self):
        from clip_labeler import app as app_module

        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        source_id = "proposal-worker-source"
        source_path = self.temp_path / "proposal-worker.mp4"
        window.database.create_source_video(
            source_id,
            dataset_id,
            str(source_path),
            metadata={"duration_ms": 30_000, "frame_rate": "25/1"},
        )
        window._refresh_annotation_data()
        window.source_combo.setCurrentIndex(
            window.source_combo.findData(source_id)
        )
        self.assertTrue(window.workspace.generate_proposals_button.isEnabled())
        clip = window.annotations.create_clip(
            dataset_id, source_id, 1000, 5000
        )
        worker_threads = []
        worker_database_paths = []
        main_thread = threading.get_ident()

        def fake_generation(request, *, cancel_check, progress_callback):
            worker_threads.append(threading.get_ident())
            worker_database_paths.append(request["database_path"])
            return {
                "status": "completed",
                "candidate_count": 1,
                "created_clip_ids": [clip["id"]],
                "source_video_id": source_id,
                "source_path": str(source_path),
                "sampled_frame_count": 12,
            }

        with patch.object(
            app_module,
            "run_isolated_proposal_generation",
            side_effect=fake_generation,
        ):
            window.workspace.generate_proposals_button.click()
            deadline = 0
            while window._proposal_worker is not None and deadline < 5000:
                self.qt_app.processEvents()
                QTest.qWait(20)
                deadline += 20
        self.assertEqual(len(worker_threads), 1)
        self.assertNotEqual(worker_threads[0], main_thread)
        self.assertEqual(worker_database_paths, [str(window.database.db_path)])
        self.assertEqual(window.workspace.timeline.selected_clip_id, clip["id"])
        self.assertEqual(window.workspace.inspector._clip["id"], clip["id"])
        self.assertIn(
            clip["id"],
            [interval["id"] for interval in window.workspace.timeline.intervals],
        )
        self.assertEqual(window.workspace.browser.card_layout.count(), 1)
        self.assertIn("Generated 1 unclassified proposal", window.workspace.proposal_status.text())

    def test_proposal_failure_restores_controls_and_allows_another_run(self):
        from clip_labeler import app as app_module

        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        source_id = "proposal-restart-source"
        source_path = self.temp_path / "proposal-restart.mp4"
        window.database.create_source_video(
            source_id,
            dataset_id,
            str(source_path),
            metadata={"duration_ms": 30_000, "frame_rate": "25/1"},
        )
        window._refresh_annotation_data()
        window.source_combo.setCurrentIndex(
            window.source_combo.findData(source_id)
        )
        errors = []
        with patch.object(
            window,
            "_report_error",
            side_effect=lambda title, error: errors.append((title, str(error))),
        ), patch.object(
            app_module,
            "run_isolated_proposal_generation",
            side_effect=[
                RuntimeError("synthetic abnormal child exit"),
                {
                    "status": "completed",
                    "candidate_count": 0,
                    "created_clip_ids": [],
                    "source_path": str(source_path),
                    "sampled_frame_count": 0,
                },
            ],
        ) as generate:
            window.workspace.generate_proposals_button.click()
            deadline = 0
            while window._proposal_worker is not None and deadline < 5000:
                self.qt_app.processEvents()
                QTest.qWait(20)
                deadline += 20
            self.assertIsNone(window._proposal_worker)
            self.assertIsNone(window._proposal_cancel_event)
            self.assertTrue(window.workspace.generate_proposals_button.isEnabled())
            self.assertFalse(window.workspace.cancel_proposals_button.isVisible())
            self.assertEqual(len(errors), 1)

            window.workspace.generate_proposals_button.click()
            deadline = 0
            while window._proposal_worker is not None and deadline < 5000:
                self.qt_app.processEvents()
                QTest.qWait(20)
                deadline += 20
            self.assertIsNone(window._proposal_worker)
            self.assertTrue(window.workspace.generate_proposals_button.isEnabled())
            self.assertEqual(generate.call_count, 2)
            self.assertIn("Generated 0 unclassified proposal", window.workspace.proposal_status.text())

    def test_close_requests_proposal_cancellation_and_waits_for_worker(self):
        from clip_labeler import app as app_module

        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        source_id = "proposal-shutdown-source"
        source_path = self.temp_path / "proposal-shutdown.mp4"
        window.database.create_source_video(
            source_id,
            dataset_id,
            str(source_path),
            metadata={"duration_ms": 30_000},
        )
        window._refresh_annotation_data()
        started = threading.Event()

        def wait_for_shutdown(_request, *, cancel_check, progress_callback):
            started.set()
            progress_callback({"percent": 35, "message": "Frame decoded"})
            deadline = time.monotonic() + 5
            while not cancel_check() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(cancel_check())
            return {
                "status": "cancelled",
                "candidate_count": 0,
                "created_clip_ids": [],
                "source_path": str(source_path),
                "sampled_frame_count": 0,
            }

        with patch.object(
            app_module,
            "run_isolated_proposal_generation",
            side_effect=wait_for_shutdown,
        ):
            window._start_proposal_generation(
                {
                    "annotation_dataset_id": dataset_id,
                    "source_video_id": source_id,
                    "source_path": str(source_path),
                    "maximum_duration_seconds": 14,
                    "sample_interval_seconds": 1.0,
                    "minimum_confidence": 0.25,
                }
            )
            self.assertTrue(started.wait(5))
            window.close()
            self.assertTrue(window._proposal_cancel_event.is_set())
            deadline = time.monotonic() + 10
            while not window._shutdown_complete and time.monotonic() < deadline:
                self.qt_app.processEvents()
                QTest.qWait(20)
        self.assertTrue(window._shutdown_complete)
        self.assertIsNone(window._proposal_worker)

    def test_shutdown_cancels_and_reaps_proposal_subprocess(self):
        from clip_labeler import proposal_process as process_module

        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        source_id = "proposal-child-shutdown-source"
        source_path = self.temp_path / "proposal-child-shutdown.mp4"
        window.database.create_source_video(
            source_id,
            dataset_id,
            str(source_path),
            metadata={"duration_ms": 30_000},
        )
        window._refresh_annotation_data()
        processes = []
        operation_directories = []
        real_popen = subprocess.Popen
        child_code = """
import json, os, sys, time
events_path, cancel_path = sys.argv[1:]
def emit(event):
    with open(events_path, "a", encoding="utf-8", newline="\\n") as events:
        events.write(json.dumps(event) + "\\n")
        events.flush()
emit({"type": "progress", "payload": {"percent": 40, "message": "Frame decoded"}})
while not os.path.exists(cancel_path):
    time.sleep(0.01)
emit({"type": "completed", "payload": {"status": "cancelled", "candidate_count": 0}})
"""

        @contextmanager
        def isolated_temporary_directory(_operation):
            directory = Path(tempfile.mkdtemp(dir=self.temp_path))
            operation_directories.append(directory)
            try:
                yield directory
            finally:
                self.assertTrue(
                    all(process.poll() is not None for process in processes),
                    "The proposal temporary directory outlived its child process.",
                )
                shutil.rmtree(directory)

        def launch_child(command, **kwargs):
            _request_path, events_path, cancel_path = command[-3:]
            process = real_popen(
                [
                    sys.executable,
                    "-u",
                    "-c",
                    child_code,
                    str(events_path),
                    str(cancel_path),
                ],
                **kwargs,
            )
            processes.append(process)
            return process

        with patch.object(
            process_module,
            "temporary_directory",
            isolated_temporary_directory,
        ), patch.object(
            process_module.subprocess, "Popen", side_effect=launch_child
        ):
            window._start_proposal_generation(
                {
                    "annotation_dataset_id": dataset_id,
                    "source_video_id": source_id,
                    "source_path": str(source_path),
                    "maximum_duration_seconds": 14,
                    "sample_interval_seconds": 1.0,
                    "minimum_confidence": 0.25,
                }
            )
            deadline = time.monotonic() + 10
            while (
                not processes
                or window.workspace.proposal_progress.value() < 40
            ) and time.monotonic() < deadline:
                self.qt_app.processEvents()
                QTest.qWait(20)
            self.assertTrue(processes)
            self.assertEqual(window.workspace.proposal_progress.value(), 40)
            window.close()
            deadline = time.monotonic() + 10
            while not window._shutdown_complete and time.monotonic() < deadline:
                self.qt_app.processEvents()
                QTest.qWait(20)

        self.assertTrue(window._shutdown_complete)
        self.assertEqual(processes[0].poll(), 0)
        self.assertTrue(all(not path.exists() for path in operation_directories))

    def test_interactive_proposal_cancellation_restores_controls(self):
        from clip_labeler import app as app_module

        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        source_id = "proposal-interactive-cancel-source"
        source_path = self.temp_path / "proposal-interactive-cancel.mp4"
        window.database.create_source_video(
            source_id,
            dataset_id,
            str(source_path),
            metadata={"duration_ms": 30_000},
        )
        window._refresh_annotation_data()
        window.source_combo.setCurrentIndex(
            window.source_combo.findData(source_id)
        )
        started = threading.Event()

        def wait_for_cancel(_request, *, cancel_check, progress_callback):
            started.set()
            progress_callback({"percent": 35, "message": "Frame decoded"})
            deadline = time.monotonic() + 5
            while not cancel_check() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(cancel_check())
            return {
                "status": "cancelled",
                "candidate_count": 0,
                "created_clip_ids": [],
                "source_path": str(source_path),
                "sampled_frame_count": 0,
            }

        with patch.object(
            app_module,
            "run_isolated_proposal_generation",
            side_effect=wait_for_cancel,
        ):
            window.workspace.generate_proposals_button.click()
            self.assertTrue(started.wait(5))
            window.workspace.cancel_proposals_button.click()
            deadline = time.monotonic() + 10
            while window._proposal_worker is not None and time.monotonic() < deadline:
                self.qt_app.processEvents()
                QTest.qWait(20)
        self.assertIsNone(window._proposal_worker)
        self.assertIsNone(window._proposal_cancel_event)
        self.assertTrue(window.workspace.generate_proposals_button.isEnabled())
        self.assertFalse(window.workspace.cancel_proposals_button.isVisible())
        self.assertIn("cancelled", window.workspace.proposal_status.text().lower())

    def test_historical_running_proposal_requires_explicit_restart(self):
        from PySide6.QtWidgets import QMessageBox

        window = self.create_window()
        dataset_id = window._selected_annotation_dataset_id()
        source_id = "historical-running-source"
        window.database.create_source_video(
            source_id, dataset_id, str(self.temp_path / "historical.mp4")
        )
        run = window.database.begin_proposal_generation(
            "historical-running-run",
            source_id,
            "a" * 64,
            "yolo",
            "ai/models/best.pt",
            "b" * 64,
            "8.3.204",
            {"proposal_class_id": 7},
            {"sample_interval_seconds": 1.0},
        )
        self.assertFalse(run["duplicate"])
        self.assertIsNone(window._proposal_worker)

        request = {
            "annotation_dataset_id": dataset_id,
            "source_video_id": source_id,
            "source_path": str(self.temp_path / "historical.mp4"),
        }
        window._proposal_request = request
        with patch.object(
            QMessageBox, "question", return_value=QMessageBox.Yes
        ), patch.object(
            window, "_start_proposal_generation"
        ) as start_generation:
            window._proposal_generation_completed(
                {
                    "status": "duplicate",
                    "existing_generation_id": "historical-running-run",
                    "existing_candidate_count": 0,
                    "existing_status": "running",
                }
            )

        start_generation.assert_called_once_with(
            request, allow_regeneration=True
        )
        row = window.database.connection.execute(
            """
            SELECT status, candidate_count
            FROM proposal_generation_runs WHERE id = ?
            """,
            ("historical-running-run",),
        ).fetchone()
        self.assertEqual((row["status"], row["candidate_count"]), ("running", 0))
        self.assertIsNone(window._proposal_worker)


if __name__ == "__main__":
    unittest.main()
