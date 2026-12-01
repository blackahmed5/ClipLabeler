from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QEvent, QObject, QSignalBlocker, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedLayout,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .taxonomy_widgets import AnnotationEditor


MIN_CLIP_DURATION_MS = 100
DEFAULT_CLIP_DURATION_MS = 10_000


class InspectorWheelRouter(QObject):
    def __init__(
        self,
        scroll_area: QScrollArea,
        nested_views: list[QAbstractItemView],
    ):
        super().__init__(scroll_area)
        self.scroll_area = scroll_area
        self._nested_views = {
            widget: view
            for view in nested_views
            for widget in (view, view.viewport())
        }
        content = scroll_area.widget()
        targets = (
            [scroll_area.viewport(), content]
            + (content.findChildren(QWidget) if content else [])
            + [
                widget
                for view in nested_views
                for widget in (view, view.viewport())
            ]
        )
        for widget in dict.fromkeys(targets):
            if widget is not None:
                widget.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        if event.type() != QEvent.Wheel:
            return False
        nested_view = self._nested_views.get(watched)
        scroll_bar = (
            nested_view.verticalScrollBar()
            if nested_view is not None
            else self.scroll_area.verticalScrollBar()
        )
        pixel_delta = event.pixelDelta().y()
        if pixel_delta:
            delta = pixel_delta
        else:
            delta = (
                event.angleDelta().y()
                / 120
                * scroll_bar.singleStep()
                * 3
            )
        if delta:
            scroll_bar.setValue(scroll_bar.value() - round(delta))
        event.accept()
        return True


def validate_clip_interval(
    start_ms: int,
    end_ms: int,
    duration_ms: int,
    maximum_duration_ms: int | None = None,
) -> None:
    if start_ms < 0 or end_ms <= start_ms:
        raise ValueError("Clip interval must satisfy 0 <= start < end.")
    if end_ms - start_ms < MIN_CLIP_DURATION_MS:
        raise ValueError(f"Clip duration must be at least {MIN_CLIP_DURATION_MS} ms.")
    if duration_ms > 0 and end_ms > duration_ms:
        raise ValueError("Clip end time exceeds the source video duration.")
    if maximum_duration_ms is not None and end_ms - start_ms > maximum_duration_ms:
        raise ValueError(
            f"Clip duration cannot exceed {maximum_duration_ms / 1000:g} seconds."
        )


class TimelineWidget(QWidget):
    seekRequested = Signal(int)
    intervalSelected = Signal(str)
    intervalChanged = Signal(str, int, int)

    _COLORS = {
        "proposed": QColor("#e6a84b"),
        "approved": QColor("#42b883"),
        "rejected": QColor("#e06464"),
        "existing": QColor("#8391a5"),
    }

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumHeight(82)
        self.setMouseTracking(True)
        self.duration_ms = 0
        self.playhead_ms = 0
        self.intervals: list[dict[str, Any]] = []
        self.selected_clip_id: str | None = None
        self._drag_handle: str | None = None
        self.zoom_factor = 1.0
        self.view_start_ms = 0
        self.maximum_clip_duration_ms = 14_000
        self.show_rejected = True

    def set_duration(self, duration_ms: int) -> None:
        self.duration_ms = max(0, int(duration_ms))
        self.view_start_ms = min(
            self.view_start_ms, max(0, self.duration_ms - self._visible_duration())
        )
        self.update()

    def set_playhead(self, position_ms: int) -> None:
        self.playhead_ms = max(0, int(position_ms))
        self.update()

    def set_intervals(self, intervals: list[dict[str, Any]]) -> None:
        self.intervals = [dict(interval) for interval in intervals]
        self.update()

    def select_clip(self, clip_id: str | None) -> None:
        self.selected_clip_id = clip_id
        self.update()

    def set_zoom(self, factor: float) -> None:
        factor = max(1.0, float(factor))
        center = self.view_start_ms + self._visible_duration() / 2
        self.zoom_factor = factor
        visible = self._visible_duration()
        self.view_start_ms = min(
            max(0, round(center - visible / 2)),
            max(0, self.duration_ms - visible),
        )
        self.update()

    def set_view_fraction(self, fraction: float) -> None:
        visible = self._visible_duration()
        maximum_start = max(0, self.duration_ms - visible)
        self.view_start_ms = round(maximum_start * min(1.0, max(0.0, fraction)))
        self.update()

    def view_fraction(self) -> float:
        maximum_start = max(0, self.duration_ms - self._visible_duration())
        return self.view_start_ms / maximum_start if maximum_start else 0.0

    def ensure_interval_visible(self, start_ms: int, end_ms: int) -> None:
        visible = self._visible_duration()
        view_end = self.view_start_ms + visible
        if visible <= 0 or (
            self.view_start_ms <= start_ms and end_ms <= view_end
        ):
            return
        center = (start_ms + end_ms) / 2
        self.view_start_ms = min(
            max(0, round(center - visible / 2)),
            max(0, self.duration_ms - visible),
        )
        self.update()

    def _visible_duration(self) -> int:
        if self.duration_ms <= 0:
            return 0
        return max(1, round(self.duration_ms / self.zoom_factor))

    def _visible_intervals(self) -> list[dict[str, Any]]:
        return [
            interval for interval in self.intervals
            if self.show_rejected or interval.get("workflow_status") != "rejected"
        ]

    def _track_bounds(self) -> tuple[float, float]:
        return 16.0, float(max(17, self.width() - 16))

    def _position_x(self, position_ms: int) -> float:
        left, right = self._track_bounds()
        visible = self._visible_duration()
        if visible <= 0:
            return left
        fraction = (position_ms - self.view_start_ms) / visible
        return left + (right - left) * min(1.0, max(0.0, fraction))

    def _time_at_x(self, x: float) -> int:
        left, right = self._track_bounds()
        visible = self._visible_duration()
        if visible <= 0 or right <= left:
            return 0
        fraction = min(1.0, max(0.0, (x - left) / (right - left)))
        return min(self.duration_ms, round(self.view_start_ms + fraction * visible))

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        left, right = self._track_bounds()
        track_y = 33
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#263143"))
        painter.drawRoundedRect(left, track_y, right - left, 16, 5, 5)
        view_end = self.view_start_ms + self._visible_duration()
        painter.save()
        painter.setClipRect(left, track_y - 6, right - left, 30)
        for interval in self._visible_intervals():
            start_ms = int(interval["start_ms"])
            end_ms = int(interval["end_ms"])
            if end_ms < self.view_start_ms or start_ms > view_end:
                continue
            start_x = self._position_x(max(start_ms, self.view_start_ms))
            end_x = self._position_x(min(end_ms, view_end))
            status = interval.get("workflow_status") or "existing"
            color = self._COLORS.get(status, self._COLORS["existing"])
            painter.setBrush(color)
            painter.drawRoundedRect(
                start_x, track_y + 2, max(3.0, end_x - start_x), 12, 3, 3
            )
            if interval.get("id") == self.selected_clip_id:
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor("#f4f6fb"), 2))
                painter.drawRoundedRect(
                    start_x - 2, track_y - 2, max(7.0, end_x - start_x + 4), 20, 4, 4
                )
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#f4f6fb"))
                if self.view_start_ms <= start_ms <= view_end:
                    painter.drawRoundedRect(start_x - 2, track_y - 5, 4, 26, 2, 2)
                if self.view_start_ms <= end_ms <= view_end:
                    painter.drawRoundedRect(end_x - 2, track_y - 5, 4, 26, 2, 2)
                painter.setPen(Qt.NoPen)
        if self.view_start_ms <= self.playhead_ms <= view_end:
            playhead_x = self._position_x(self.playhead_ms)
            painter.setPen(QPen(QColor("#f4f6fb"), 2))
            painter.drawLine(int(playhead_x), 19, int(playhead_x), 58)
        painter.restore()
        painter.setPen(QColor("#9aa7ba"))
        painter.drawText(16, 76, self._format_time(self.view_start_ms))
        painter.drawText(
            max(16, self.width() - 56), 76,
            self._format_time(min(self.duration_ms, view_end)),
        )

    @staticmethod
    def _format_time(position_ms: int) -> str:
        seconds = max(0, position_ms) // 1000
        if seconds >= 3600:
            return f"{seconds // 3600:02d}:{(seconds // 60) % 60:02d}:{seconds % 60:02d}"
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton or self.duration_ms <= 0:
            return
        x = event.position().x()
        selected = next(
            (
                item for item in self._visible_intervals()
                if item.get("id") == self.selected_clip_id
            ),
            None,
        )
        if selected is not None:
            start_x = self._position_x(int(selected["start_ms"]))
            end_x = self._position_x(int(selected["end_ms"]))
            if abs(x - start_x) <= 9:
                self._drag_handle = "start"
                return
            if abs(x - end_x) <= 9:
                self._drag_handle = "end"
                return
        for interval in reversed(self._visible_intervals()):
            if self._position_x(int(interval["start_ms"])) <= x <= self._position_x(
                int(interval["end_ms"])
            ):
                clip_id = str(interval["id"])
                self.selected_clip_id = clip_id
                self.intervalSelected.emit(clip_id)
                self.update()
                return
        self.seekRequested.emit(self._time_at_x(x))

    def mouseMoveEvent(self, event) -> None:
        if self._drag_handle is None or self.selected_clip_id is None:
            return
        interval = next(
            (item for item in self.intervals if item.get("id") == self.selected_clip_id),
            None,
        )
        if interval is None:
            return
        position = self._time_at_x(event.position().x())
        if self._drag_handle == "start":
            end_ms = int(interval["end_ms"])
            interval["start_ms"] = max(
                0,
                end_ms - self.maximum_clip_duration_ms,
                min(position, end_ms - MIN_CLIP_DURATION_MS),
            )
        else:
            start_ms = int(interval["start_ms"])
            interval["end_ms"] = min(
                self.duration_ms,
                start_ms + self.maximum_clip_duration_ms,
                max(position, start_ms + MIN_CLIP_DURATION_MS),
            )
        self.intervalChanged.emit(
            self.selected_clip_id, int(interval["start_ms"]), int(interval["end_ms"])
        )
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_handle = None


class ClipCard(QFrame):
    clicked = Signal()

    def __init__(
        self,
        clip: dict[str, Any],
        thumbnail_path: Path | None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("clipCard")
        self.setCursor(Qt.PointingHandCursor)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 4, 5, 4)
        layout.setSpacing(3)
        export_row = QHBoxLayout()
        source_path = clip.get("source_path")
        clip_name = Path(source_path).name if source_path else f"Clip {clip['id']}"
        name = QLabel(clip_name)
        name.setObjectName("clipName")
        name.setWordWrap(True)
        name.setMaximumHeight(36)
        name.setToolTip(str(source_path or clip_name))
        export_row.addWidget(name, 1)
        self.export_checkbox = QCheckBox("Export")
        self.export_checkbox.setObjectName("clipExportSelection")
        self.export_checkbox.setToolTip(
            f"Include Clip {str(clip['id'])[:8]} in batch export"
        )
        export_row.addWidget(self.export_checkbox)
        layout.addLayout(export_row)
        thumbnail = QLabel()
        thumbnail.setAlignment(Qt.AlignCenter)
        thumbnail.setMinimumSize(110, 62)
        thumbnail.setMaximumHeight(70)
        thumbnail.setStyleSheet("background: #131a25; border-radius: 4px;")
        self.thumbnail_label = thumbnail
        pixmap = QPixmap(str(thumbnail_path)) if thumbnail_path else QPixmap()
        if not pixmap.isNull():
            thumbnail.setPixmap(
                pixmap.scaled(
                    120,
                    68,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
        else:
            thumbnail.setText("Decoding frame...")
        layout.addWidget(thumbnail)
        status = clip.get("workflow_status") or "existing"
        status_label = QLabel(
            {
                "proposed": "PROPOSED",
                "approved": "APPROVED",
                "rejected": "REJECTED",
                "existing": "EXISTING - NO REVIEW HISTORY",
            }.get(status, status.upper())
        )
        status_label.setObjectName("clipStatus")
        layout.addWidget(status_label)
        start, end = int(clip["start_ms"]), int(clip["end_ms"])
        self.interval_label = QLabel()
        self.set_interval(start, end)
        layout.addWidget(self.interval_label)
        if int(clip.get("clip_revision") or 1) > 1:
            layout.addWidget(QLabel("MODIFIED"))
        evidence = clip.get("evidence_json")
        if evidence:
            try:
                details = json.loads(evidence) if isinstance(evidence, str) else evidence
            except (TypeError, json.JSONDecodeError):
                details = {}
            summary = details.get("summary") if isinstance(details, dict) else None
            if summary:
                layout.addWidget(QLabel(str(summary)[:90]))

    def set_thumbnail(self, path: Path | None, *, failed: bool = False) -> None:
        pixmap = QPixmap(str(path)) if path is not None else QPixmap()
        if not pixmap.isNull():
            self.thumbnail_label.setPixmap(
                pixmap.scaled(120, 68, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
            self.thumbnail_label.setText("")
        else:
            self.thumbnail_label.setText(
                "Frame unavailable" if failed else "Decoding frame..."
            )

    def set_interval(self, start_ms: int, end_ms: int) -> None:
        self.interval_label.setText(
            f"{start_ms / 1000:.2f}-{end_ms / 1000:.2f}s | "
            f"{(end_ms - start_ms) / 1000:.2f}s"
        )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class ClipBrowser(QWidget):
    selectionChanged = Signal(str)
    thumbnailRequested = Signal(dict)
    batchExportRequested = Signal(list)
    exportSelectionChanged = Signal(int)

    def __init__(
        self,
        thumbnail_provider: Callable[[dict[str, Any]], Path | None],
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.thumbnail_provider = thumbnail_provider
        self._clips: list[dict[str, Any]] = []
        self._selected_id: str | None = None
        self._export_selected_ids: set[str] = set()
        self._pending_thumbnails: set[tuple[str, int]] = set()
        self._failed_thumbnails: set[tuple[str, int]] = set()
        self._cards: dict[tuple[str, int], ClipCard] = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        heading = QHBoxLayout()
        title = QLabel("CLIP BROWSER")
        title.setObjectName("panelTitle")
        heading.addWidget(title)
        heading.addStretch(1)
        self.filter_combo = QComboBox()
        for name, value in (
            ("All Clips", "all"),
            ("Proposed", "proposed"),
            ("Approved", "approved"),
            ("Rejected", "rejected"),
            ("Existing", "existing"),
        ):
            self.filter_combo.addItem(name, value)
        self.filter_combo.currentIndexChanged.connect(self._render_cards)
        layout.addLayout(heading)
        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Show"))
        filter_row.addWidget(self.filter_combo, 1)
        layout.addLayout(filter_row)
        self.export_selection_label = QLabel("0 clips selected for export")
        self.export_selection_label.setObjectName("exportSelectionCount")
        layout.addWidget(self.export_selection_label)
        self.empty_state = QLabel("No clips in this view. Import a video and propose a clip.")
        self.empty_state.setObjectName("emptyState")
        self.empty_state.setAlignment(Qt.AlignCenter)
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.card_stack = QWidget()
        self.card_layout = QVBoxLayout(self.card_stack)
        self.card_layout.setContentsMargins(4, 4, 4, 4)
        self.card_layout.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.scroll_area.setWidget(self.card_stack)
        layout.addWidget(self.empty_state)
        layout.addWidget(self.scroll_area, 1)

    def set_clips(self, clips: list[dict[str, Any]]) -> None:
        self._clips = [dict(clip) for clip in clips]
        clip_ids = {str(clip["id"]) for clip in self._clips}
        self._export_selected_ids.intersection_update(clip_ids)
        self._render_cards()
        self.exportSelectionChanged.emit(len(self._export_selected_ids))

    def set_selected(self, clip_id: str | None) -> None:
        self._selected_id = clip_id
        self._render_cards()

    def selected_clip_ids(self) -> list[str]:
        return [
            str(clip["id"])
            for clip in self._clips
            if str(clip["id"]) in self._export_selected_ids
        ]

    def visible_clip_ids(self) -> list[str]:
        filter_value = self.filter_combo.currentData()
        return [
            str(clip["id"])
            for clip in self._clips
            if filter_value == "all"
            or (clip.get("workflow_status") or "existing") == filter_value
        ]

    def _emit_batch_export(self) -> None:
        clip_ids = self.selected_clip_ids()
        if not clip_ids:
            return
        self.batchExportRequested.emit(clip_ids)

    def _select_from_browser(self, clip_id: str) -> None:
        self.setFocus(Qt.MouseFocusReason)
        self.selectionChanged.emit(clip_id)
        card = next(
            (
                card
                for key, card in self._cards.items()
                if key[0] == clip_id
            ),
            None,
        )
        if card is not None:
            self.scroll_area.ensureWidgetVisible(card)

    def _navigate_visible_clips(self, direction: int) -> None:
        clip_ids = self.visible_clip_ids()
        if not clip_ids:
            return
        selected_id = self._selected_id
        if selected_id is None or selected_id not in clip_ids:
            index = -1 if direction > 0 else len(clip_ids)
        else:
            index = clip_ids.index(selected_id)
        next_index = min(max(index + direction, 0), len(clip_ids) - 1)
        self._select_from_browser(clip_ids[next_index])

    def keyPressEvent(self, event) -> None:
        if event.modifiers() == Qt.NoModifier:
            if event.key() == Qt.Key_Down:
                self._navigate_visible_clips(1)
                event.accept()
                return
            if event.key() == Qt.Key_Up:
                self._navigate_visible_clips(-1)
                event.accept()
                return
        super().keyPressEvent(event)

    def _set_export_selected(self, clip_id: str, selected: bool) -> None:
        if selected:
            self._export_selected_ids.add(clip_id)
        else:
            self._export_selected_ids.discard(clip_id)
        count = len(self._export_selected_ids)
        self.export_selection_label.setText(
            f"{count} clip{'s' if count != 1 else ''} selected for export"
        )
        self.exportSelectionChanged.emit(count)

    def _render_cards(self, *_args) -> None:
        self._cards = {}
        while self.card_layout.count():
            item = self.card_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        filter_value = self.filter_combo.currentData()
        clips = [
            clip for clip in self._clips
            if filter_value == "all"
            or (clip.get("workflow_status") or "existing") == filter_value
        ]
        self.empty_state.setVisible(not clips)
        self.scroll_area.setVisible(bool(clips))
        for clip in clips:
            key = (str(clip["id"]), int(clip.get("clip_revision") or 1))
            thumbnail = self.thumbnail_provider(clip)
            card = ClipCard(clip, thumbnail)
            clip_id = str(clip["id"])
            card.export_checkbox.setChecked(
                clip_id in self._export_selected_ids
            )
            card.export_checkbox.toggled.connect(
                lambda checked, selected_id=clip_id: self._set_export_selected(
                    selected_id, checked
                )
            )
            self._cards[key] = card
            if thumbnail is None:
                card.set_thumbnail(None, failed=key in self._failed_thumbnails)
                if key not in self._pending_thumbnails and key not in self._failed_thumbnails:
                    self._pending_thumbnails.add(key)
                    self.thumbnailRequested.emit(dict(clip))
            card.setFixedWidth(max(128, self.width() - 16))
            if clip["id"] == self._selected_id:
                card.setStyleSheet(
                    "#clipCard { background: #222e40; border: 1px solid #65a7ff; "
                    "border-radius: 8px; }"
                )
            else:
                card.setStyleSheet(
                    "#clipCard { background: #1b2432; border: 1px solid #2d394a; "
                    "border-radius: 8px; }"
                )
            card.clicked.connect(
                lambda selected_id=clip_id: self._select_from_browser(selected_id)
            )
            self.card_layout.addWidget(card)
        count = len(self._export_selected_ids)
        self.export_selection_label.setText(
            f"{count} clip{'s' if count != 1 else ''} selected for export"
        )

    def update_interval(self, clip_id: str, start_ms: int, end_ms: int) -> None:
        for clip in self._clips:
            if clip["id"] == clip_id:
                clip["start_ms"], clip["end_ms"] = start_ms, end_ms
                break
        for (card_clip_id, _revision), card in self._cards.items():
            if card_clip_id == clip_id:
                card.set_interval(start_ms, end_ms)

    def thumbnail_ready(
        self, clip_id: str, revision: int, path: Path | None, *, error: bool = False
    ) -> None:
        key = (clip_id, revision)
        self._pending_thumbnails.discard(key)
        if error:
            self._failed_thumbnails.add(key)
        else:
            self._failed_thumbnails.discard(key)
        card = self._cards.get(key)
        if card is not None:
            card.set_thumbnail(path, failed=error)

    def resizeEvent(self, event) -> None:
        if hasattr(self, "scroll_area"):
            width = max(128, self.scroll_area.viewport().width() - 16)
            for card in self._cards.values():
                card.setFixedWidth(width)
        super().resizeEvent(event)


class ClipInspector(QWidget):
    validationError = Signal(str)
    createProposalRequested = Signal(int, int)
    adjustRequested = Signal(str, int, int)
    workflowStatusRequested = Signal(str, str)
    annotationSaveRequested = Signal(str, list, list, dict)
    annotationReviewRequested = Signal(str, str)

    def __init__(self, taxonomy, parent: QWidget | None = None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.taxonomy = taxonomy
        self._clip: dict[str, Any] | None = None
        self._duration_ms = 0
        self._maximum_clip_duration_ms = 14_000
        self._saved_interval: tuple[int, int] | None = None
        self._boundaries_dirty = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        self.title = QLabel("Clip inspector")
        self.title.setObjectName("panelTitle")
        layout.addWidget(self.title)
        self.status = QLabel("Select a clip to inspect it.")
        self.status.setObjectName("clipStatus")
        layout.addWidget(self.status)
        self.boundary_form = QFormLayout()
        self.start_spin = QSpinBox()
        self.start_spin.setRange(0, 2_147_483_647)
        self.start_spin.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.end_spin = QSpinBox()
        self.end_spin.setRange(1, 2_147_483_647)
        self.end_spin.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.duration_label = QLabel("n/a")
        self.start_spin.valueChanged.connect(self._boundary_value_changed)
        self.end_spin.valueChanged.connect(self._boundary_value_changed)
        self.boundary_form.addRow("Start (ms)", self.start_spin)
        self.boundary_form.addRow("End (ms)", self.end_spin)
        self.boundary_form.addRow("Duration", self.duration_label)
        layout.addLayout(self.boundary_form)
        self.boundary_hint = QLabel("Unsaved boundary changes - save before review.")
        self.boundary_hint.setStyleSheet("color: #e6a84b;")
        self.boundary_hint.hide()
        layout.addWidget(self.boundary_hint)
        self.create_button = QPushButton("Create Proposal")
        self.create_button.setToolTip(
            "Create a manual Clip proposal from the selected boundaries."
        )
        self.create_button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.create_button.clicked.connect(self._create_proposal)
        layout.addWidget(self.create_button)
        action_row = QHBoxLayout()
        self.adjust_button = QPushButton("Save Boundaries")
        self.approve_button = QPushButton("Accept")
        self.reject_button = QPushButton("Reject")
        self.adjust_button.clicked.connect(self._adjust_clip)
        self.approve_button.clicked.connect(lambda: self._set_status("approved"))
        self.reject_button.clicked.connect(lambda: self._set_status("rejected"))
        for button in (self.adjust_button, self.approve_button, self.reject_button):
            button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            action_row.addWidget(button)
        layout.addLayout(action_row)
        self.evidence = QLabel("")
        self.evidence.setWordWrap(True)
        layout.addWidget(self.evidence)
        self.annotation_editor = AnnotationEditor(taxonomy)
        self.annotation_editor.saveRequested.connect(self._save_annotation)
        self.annotation_editor.annotationReviewRequested.connect(
            self.annotationReviewRequested
        )
        layout.addWidget(self.annotation_editor, 1)
        layout.addStretch(1)
        self.set_clip(None, None, 0)

    def set_maximum_clip_duration(self, maximum_duration_ms: int) -> None:
        self._maximum_clip_duration_ms = int(maximum_duration_ms)

    def _update_duration(self, *_args) -> None:
        self.duration_label.setText(
            f"{(self.end_spin.value() - self.start_spin.value()) / 1000:.3f} s"
        )

    def _boundary_value_changed(self, *_args) -> None:
        self._update_duration()
        self._update_boundary_dirty()

    def _update_boundary_dirty(self) -> None:
        interval = (self.start_spin.value(), self.end_spin.value())
        self._boundaries_dirty = (
            self._saved_interval is not None and interval != self._saved_interval
        )
        self.boundary_hint.setVisible(self._boundaries_dirty)
        proposed = bool(
            self._clip and self._clip.get("workflow_status") == "proposed"
        )
        self.approve_button.setEnabled(proposed and not self._boundaries_dirty)
        self.reject_button.setEnabled(proposed and not self._boundaries_dirty)

    @property
    def has_unsaved_changes(self) -> bool:
        return self._boundaries_dirty or self.annotation_editor.has_unsaved_changes

    def discard_unsaved_changes(self) -> None:
        if self._saved_interval is not None:
            with QSignalBlocker(self.start_spin), QSignalBlocker(self.end_spin):
                self.start_spin.setValue(self._saved_interval[0])
                self.end_spin.setValue(self._saved_interval[1])
            self._boundaries_dirty = False
            self.boundary_hint.hide()
        if self._clip is not None:
            self.annotation_editor.set_clip(self._clip, self.annotation_editor._annotation)

    def save_unsaved_changes(self) -> bool:
        if not self.has_unsaved_changes:
            return True
        if self._boundaries_dirty:
            self._adjust_clip()
        if self.annotation_editor.has_unsaved_changes:
            self.annotation_editor._save_annotation()
        return not self.has_unsaved_changes

    def set_clip(
        self,
        clip: dict[str, Any] | None,
        annotation: dict[str, Any] | None,
        duration_ms: int,
        maximum_duration_ms: int = 14_000,
    ) -> None:
        self._clip = clip
        self._duration_ms = max(0, int(duration_ms))
        self._maximum_clip_duration_ms = int(maximum_duration_ms)
        has_clip = clip is not None
        is_proposal = bool(clip and clip.get("workflow_status") == "proposed")
        state = clip.get("workflow_status") if clip else None
        if clip and state is None:
            status_text = "EXISTING - REVIEW HISTORY NOT RECORDED"
        else:
            status_text = (state or "No clip selected").replace("_", " ").upper()
        self.title.setText(Path(clip["source_path"]).name if clip else "Clip inspector")
        self.status.setText(status_text)
        self.status.setProperty("state", state or "existing")
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        if clip:
            with QSignalBlocker(self.start_spin), QSignalBlocker(self.end_spin):
                self.start_spin.setValue(int(clip["start_ms"]))
                self.end_spin.setValue(int(clip["end_ms"]))
            self._saved_interval = (int(clip["start_ms"]), int(clip["end_ms"]))
            self.evidence.setText(self._evidence_summary(clip))
        else:
            with QSignalBlocker(self.start_spin), QSignalBlocker(self.end_spin):
                self.start_spin.setValue(0)
                self.end_spin.setValue(
                    min(DEFAULT_CLIP_DURATION_MS, self._duration_ms) or 1000
                )
            self._saved_interval = None
            self.evidence.setText("")
        self._boundaries_dirty = False
        self.boundary_hint.hide()
        self._update_duration()
        self.start_spin.setMaximum(max(1, self._duration_ms or 2_147_483_647))
        self.end_spin.setMaximum(max(1, self._duration_ms or 2_147_483_647))
        self.start_spin.setEnabled(has_clip or self._duration_ms > 0)
        self.end_spin.setEnabled(has_clip or self._duration_ms > 0)
        self.create_button.setEnabled(not has_clip and self._duration_ms > 0)
        self.adjust_button.setVisible(has_clip and state != "rejected")
        self.adjust_button.setEnabled(has_clip and state in (None, "proposed"))
        self.approve_button.setVisible(is_proposal)
        self.reject_button.setVisible(is_proposal)
        self.approve_button.setEnabled(is_proposal)
        self.reject_button.setEnabled(is_proposal)
        show_annotation = has_clip and not is_proposal
        self.annotation_editor.setVisible(show_annotation)
        self.annotation_editor.set_clip(
            clip if show_annotation else None,
            annotation if show_annotation else None,
        )

    @staticmethod
    def _evidence_summary(clip: dict[str, Any]) -> str:
        evidence = clip.get("evidence_json")
        if not evidence:
            return "Evidence: none recorded."
        try:
            details = json.loads(evidence) if isinstance(evidence, str) else evidence
        except (TypeError, json.JSONDecodeError):
            return "Evidence: unavailable."
        if isinstance(details, dict) and details.get("summary"):
            return f"Evidence: {details['summary']}"
        return "Evidence: none recorded."

    def _create_proposal(self) -> None:
        start, end = self.start_spin.value(), self.end_spin.value()
        try:
            validate_clip_interval(
                start, end, self._duration_ms, self._maximum_clip_duration_ms
            )
        except ValueError as error:
            self.validationError.emit(str(error))
            return
        self.createProposalRequested.emit(start, end)

    def set_draft_interval(self, start_ms: int, end_ms: int) -> None:
        with QSignalBlocker(self.start_spin), QSignalBlocker(self.end_spin):
            self.start_spin.setValue(start_ms)
            self.end_spin.setValue(end_ms)
        self._update_duration()
        self._update_boundary_dirty()

    def _adjust_clip(self) -> None:
        if self._clip is None:
            return
        start, end = self.start_spin.value(), self.end_spin.value()
        try:
            validate_clip_interval(
                start, end, self._duration_ms, self._maximum_clip_duration_ms
            )
        except ValueError as error:
            self.validationError.emit(str(error))
            return
        self.adjustRequested.emit(self._clip["id"], start, end)

    def _set_status(self, status: str) -> None:
        if self._clip is None:
            return
        if self._boundaries_dirty:
            self.validationError.emit("Save boundary changes before accepting or rejecting.")
            return
        self.workflowStatusRequested.emit(self._clip["id"], status)

    def _save_annotation(
        self, main_tags: list, sub_tags: list, modifier_metadata: dict
    ) -> None:
        if self._clip is not None:
            self.annotationSaveRequested.emit(
                self._clip["id"], main_tags, sub_tags, modifier_metadata
            )


class VideoPreview(QWidget):
    loadError = Signal(str)
    positionChanged = Signal(int)
    durationChanged = Signal(int)
    seekRequested = Signal(int)
    addClipRequested = Signal(int)
    playbackStarted = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        video_container = QWidget()
        video_stack = QStackedLayout(video_container)
        video_stack.setStackingMode(QStackedLayout.StackAll)
        self.video = QVideoWidget()
        self.video.setAspectRatioMode(Qt.KeepAspectRatio)
        self.video.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video.setMinimumSize(240, 140)
        self.player.setVideoOutput(self.video)
        video_stack.addWidget(self.video)
        self.empty_message = QLabel("Import or select a source video to begin.")
        self.empty_message.setAlignment(Qt.AlignCenter)
        self.empty_message.setStyleSheet(
            "background: #0f151f; color: #a9b8cb; "
            "font-size: 13pt; padding: 20px;"
        )
        self.empty_message.setAttribute(Qt.WA_TransparentForMouseEvents)
        video_stack.addWidget(self.empty_message)
        layout.addWidget(video_container, 1)
        controls = QGridLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setHorizontalSpacing(4)
        controls.setVerticalSpacing(2)
        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_playback)
        controls.addWidget(self.play_button, 0, 0)
        self.back_button = QPushButton("-1 frame")
        self.back_button.clicked.connect(lambda: self.step_frame(-1))
        controls.addWidget(self.back_button, 1, 0)
        self.forward_button = QPushButton("+1 frame")
        self.forward_button.clicked.connect(lambda: self.step_frame(1))
        controls.addWidget(self.forward_button, 1, 3)
        self.position_label = QLabel("00:00 / 00:00")
        controls.addWidget(self.position_label, 0, 1)
        self.seek_slider = QSlider(Qt.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.sliderMoved.connect(self.seek_to)
        controls.addWidget(self.seek_slider, 1, 1, 1, 2)
        self.speed_combo = QComboBox()
        for rate in (0.25, 0.5, 1.0, 1.5, 2.0):
            self.speed_combo.addItem(f"{rate:g}x", rate)
        self.speed_combo.setCurrentIndex(2)
        self.speed_combo.currentIndexChanged.connect(
            lambda: self.player.setPlaybackRate(float(self.speed_combo.currentData()))
        )
        controls.addWidget(self.speed_combo, 0, 2)
        self.add_clip_button = QPushButton("Add Clip")
        self.add_clip_button.setToolTip(
            "Create a proposal starting at the current playback position."
        )
        self.add_clip_button.setEnabled(False)
        self.add_clip_button.clicked.connect(self._add_clip_at_playhead)
        controls.addWidget(self.add_clip_button, 0, 3)
        controls.setColumnStretch(1, 1)
        controls.setColumnStretch(2, 1)
        layout.addLayout(controls)
        self.player.positionChanged.connect(self._position_changed)
        self.player.durationChanged.connect(self._duration_changed)
        self.player.playbackStateChanged.connect(self._playback_state_changed)
        self.player.mediaStatusChanged.connect(self._media_status_changed)
        self.player.errorOccurred.connect(self._player_error)
        self.duration_ms = 0
        self.frame_rate = 25.0
        self._pending_seek_ms: int | None = None
        self._playback_bounds: tuple[int, int] | None = None
        self._slider_dragging = False
        self._media_ready = False
        self._source_unavailable = False
        self.seek_slider.sliderPressed.connect(lambda: setattr(self, "_slider_dragging", True))
        self.seek_slider.sliderReleased.connect(self._slider_released)

    def load(self, path: str | Path, *, duration_ms: int, frame_rate: float = 25.0) -> None:
        source = Path(path).resolve()
        self._media_ready = False
        self._pending_seek_ms = None
        self._update_add_clip_enabled()
        if not source.is_file():
            message = f"Video source does not exist: {source}"
            self.player.pause()
            self._source_unavailable = True
            self.duration_ms = 0
            self._update_seek_slider_range()
            self.seek_slider.setValue(0)
            self._update_position_display(0)
            self.empty_message.setText(message)
            self.empty_message.show()
            self.positionChanged.emit(0)
            self.durationChanged.emit(0)
            self.loadError.emit(message)
            return
        self._source_unavailable = False
        self.empty_message.hide()
        self.duration_ms = max(0, int(duration_ms))
        self.frame_rate = frame_rate if frame_rate > 0 else 25.0
        self._pending_seek_ms = None
        self._update_seek_slider_range()
        self.seek_slider.setValue(0)
        self._update_position_display(0)
        self.durationChanged.emit(self.duration_ms)
        self.player.setSource(QUrl.fromLocalFile(str(source)))

    def clear(self) -> None:
        self._clear(release_source=True)

    def clear_preserving_source(self) -> None:
        self._clear(release_source=False)

    def _clear(self, release_source: bool) -> None:
        if release_source:
            self.player.stop()
        else:
            self.player.pause()
        self._source_unavailable = True
        if release_source:
            self.player.setSource(QUrl())
        self.duration_ms = 0
        self._playback_bounds = None
        self._media_ready = False
        self._update_add_clip_enabled()
        self.empty_message.setText("Import or select a source video to begin.")
        self.empty_message.show()
        self._update_seek_slider_range()
        self.seek_slider.setValue(0)
        self._pending_seek_ms = None
        self._update_position_display(0)
        self.positionChanged.emit(0)
        self.durationChanged.emit(0)

    def toggle_playback(self) -> None:
        if self._source_unavailable:
            return
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            if self._playback_bounds is not None:
                start_ms, end_ms = self._effective_playback_bounds()
                position = int(self.player.position())
                if position < start_ms or position >= end_ms:
                    self.seek_to(start_ms)
            self.player.play()

    def pause(self) -> None:
        self.player.pause()

    def set_playback_bounds(self, start_ms: int, end_ms: int) -> None:
        start = int(start_ms)
        end = int(end_ms)
        if start < 0 or end <= start:
            raise ValueError("Playback bounds must be a non-empty interval.")
        self._playback_bounds = (start, end)
        self._update_seek_slider_range()

    def _effective_playback_bounds(self) -> tuple[int, int]:
        if self._playback_bounds is None:
            return 0, self.duration_ms
        start_ms, end_ms = self._playback_bounds
        if self.duration_ms > 0:
            end_ms = min(end_ms, self.duration_ms)
        return start_ms, max(start_ms, end_ms)

    def _update_seek_slider_range(self) -> None:
        start_ms, end_ms = self._effective_playback_bounds()
        self.seek_slider.setRange(start_ms, end_ms)

    def _add_clip_at_playhead(self) -> None:
        if self._media_ready:
            self.addClipRequested.emit(int(self.player.position()))

    def _update_add_clip_enabled(self) -> None:
        can_add = self._media_ready and self.duration_ms > self.player.position()
        self.add_clip_button.setEnabled(can_add)

    def seek_to(self, position_ms: int) -> None:
        if self._source_unavailable:
            return
        start_ms, end_ms = self._effective_playback_bounds()
        position = min(max(start_ms, int(position_ms)), end_ms)
        self.seek_slider.setValue(position)
        self._update_position_display(position)
        self.positionChanged.emit(position)
        self._update_add_clip_enabled()
        if self.player.mediaStatus() in (
            QMediaPlayer.LoadedMedia,
            QMediaPlayer.BufferedMedia,
        ):
            self.player.setPosition(position)
            self._pending_seek_ms = None
        else:
            self._pending_seek_ms = position
        self.seekRequested.emit(position)

    def step_frame(self, direction: int) -> None:
        frame_ms = max(1, round(1000 / self.frame_rate))
        self.seek_to(self.player.position() + direction * frame_ms)

    def _position_changed(self, position_ms: int) -> None:
        if self._source_unavailable:
            return
        if self._pending_seek_ms is not None:
            if abs(position_ms - self._pending_seek_ms) > max(50, round(1000 / self.frame_rate)):
                return
            self._pending_seek_ms = None
        if self._playback_bounds is not None:
            start_ms, end_ms = self._effective_playback_bounds()
            if position_ms < start_ms:
                position_ms = start_ms
                self.player.setPosition(position_ms)
            elif position_ms >= end_ms:
                position_ms = end_ms
                self.player.pause()
                if self.player.position() != end_ms:
                    self.player.setPosition(end_ms)
        if not self._slider_dragging:
            self.seek_slider.setValue(position_ms)
        self._update_position_display(position_ms)
        self.positionChanged.emit(position_ms)
        self._update_add_clip_enabled()

    def _update_position_display(self, position_ms: int) -> None:
        self.position_label.setText(
            f"{TimelineWidget._format_time(position_ms)} / "
            f"{TimelineWidget._format_time(self.duration_ms)}"
        )

    def _duration_changed(self, duration_ms: int) -> None:
        if self._source_unavailable:
            return
        if duration_ms > 0:
            self.duration_ms = duration_ms
            self._update_seek_slider_range()
            self.durationChanged.emit(duration_ms)
        self._update_add_clip_enabled()

    def _media_status_changed(self, status) -> None:
        if self._source_unavailable:
            return
        if status in (QMediaPlayer.LoadedMedia, QMediaPlayer.BufferedMedia):
            self._media_ready = True
            self.empty_message.hide()
            if self._pending_seek_ms is not None:
                self.player.setPosition(self._pending_seek_ms)
            self._update_add_clip_enabled()
        elif status == QMediaPlayer.InvalidMedia:
            self._media_ready = False
            self._pending_seek_ms = None
            self._update_add_clip_enabled()
            message = self.player.errorString() or "The video could not be decoded."
            self.empty_message.setText(message)
            self.empty_message.show()

    def _slider_released(self) -> None:
        self._slider_dragging = False
        self.seek_to(self.seek_slider.value())

    def _playback_state_changed(self, state) -> None:
        self.play_button.setText("Pause" if state == QMediaPlayer.PlayingState else "Play")
        if state == QMediaPlayer.PlayingState:
            self.playbackStarted.emit()

    def _player_error(self, _error, message: str) -> None:
        if message:
            self._media_ready = False
            self._source_unavailable = True
            self._update_add_clip_enabled()
            self.empty_message.setText(message)
            self.empty_message.show()
            self.loadError.emit(message)


class VideoWorkspace(QWidget):
    mediaError = Signal(str)
    sourceSelected = Signal(str)
    importRequested = Signal()
    generateProposalsRequested = Signal()
    cancelProposalsRequested = Signal()
    createProposalRequested = Signal(int, int)
    clipSelected = Signal(str)
    adjustRequested = Signal(str, int, int)
    workflowStatusRequested = Signal(str, str)
    annotationSaveRequested = Signal(str, list, list, dict)
    annotationReviewRequested = Signal(str, str)
    thumbnailRequested = Signal(dict)
    batchExportRequested = Signal(list)

    def __init__(
        self,
        taxonomy,
        thumbnail_provider: Callable[[dict[str, Any]], Path | None],
        maximum_clip_duration_ms: int = 14_000,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.maximum_clip_duration_ms = int(maximum_clip_duration_ms)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        split = QSplitter(Qt.Horizontal)
        split.setObjectName("clipWorkspaceColumns")
        split.setChildrenCollapsible(False)
        self.columns_splitter = split
        self._initial_column_sizes_applied = False

        self.browser = ClipBrowser(thumbnail_provider)
        self.browser.setObjectName("clipBrowser")
        self.browser.setMinimumWidth(168)
        split.addWidget(self.browser)

        preview_panel = QWidget()
        preview_panel.setObjectName("clipPreviewPanel")
        preview_layout = QVBoxLayout(preview_panel)
        preview_layout.setContentsMargins(0, 0, 8, 0)
        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("SOURCE VIDEO"))
        self.source_combo = QComboBox()
        self.source_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.source_combo.setMinimumContentsLength(12)
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        source_row.addWidget(self.source_combo, 1)
        self.import_button = QPushButton("Import Video")
        self.import_button.clicked.connect(self.importRequested)
        source_row.addWidget(self.import_button)
        preview_layout.addLayout(source_row)
        proposal_row = QHBoxLayout()
        self.generate_proposals_button = QPushButton("Generate AI Proposals")
        self.generate_proposals_button.setEnabled(False)
        self.generate_proposals_button.setToolTip(
            "Analyze the selected source video with YOLO action_event detections. "
            "Proposals are unclassified and require human review."
        )
        self.generate_proposals_button.clicked.connect(
            self.generateProposalsRequested
        )
        proposal_row.addWidget(self.generate_proposals_button)
        self.proposal_status = QLabel(
            "YOLO detections are evidence; proposals need human review."
        )
        self.proposal_status.setToolTip(
            "YOLO action_event detections provide review evidence, not verified action labels."
        )
        proposal_row.addWidget(self.proposal_status, 1)
        self.proposal_progress = QProgressBar()
        self.proposal_progress.setRange(0, 100)
        self.proposal_progress.setValue(0)
        self.proposal_progress.setFixedWidth(150)
        self.proposal_progress.hide()
        proposal_row.addWidget(self.proposal_progress)
        self.cancel_proposals_button = QPushButton("Cancel")
        self.cancel_proposals_button.clicked.connect(self.cancelProposalsRequested)
        self.cancel_proposals_button.hide()
        proposal_row.addWidget(self.cancel_proposals_button)
        preview_layout.addLayout(proposal_row)
        self.preview = VideoPreview()
        self.preview.setObjectName("clipVideoPreview")
        self.preview.setMinimumWidth(240)
        preview_layout.addWidget(self.preview, 4)
        timeline_controls = QHBoxLayout()
        timeline_heading = QLabel("TIMELINE")
        timeline_heading.setObjectName("panelTitle")
        timeline_controls.addWidget(timeline_heading)
        self.timeline_zoom = QComboBox()
        for factor in (1, 2, 5, 10, 25, 50, 100):
            self.timeline_zoom.addItem(f"{factor}x", factor)
        timeline_controls.addWidget(self.timeline_zoom)
        self.timeline_scroll = QSlider(Qt.Horizontal)
        self.timeline_scroll.setRange(0, 1000)
        self.timeline_scroll.setEnabled(False)
        self.timeline_scroll.valueChanged.connect(self._timeline_scroll_changed)
        timeline_controls.addWidget(self.timeline_scroll, 1)
        self.show_rejected_timeline = QCheckBox("Show rejected")
        self.show_rejected_timeline.setChecked(True)
        self.show_rejected_timeline.toggled.connect(self._set_rejected_visible)
        timeline_controls.addWidget(self.show_rejected_timeline)
        preview_layout.addLayout(timeline_controls)
        self.timeline = TimelineWidget()
        self.timeline_zoom.currentIndexChanged.connect(self._timeline_zoom_changed)
        self.timeline.maximum_clip_duration_ms = self.maximum_clip_duration_ms
        self.timeline.seekRequested.connect(self.preview.seek_to)
        self.timeline.intervalSelected.connect(self._select_clip)
        self.timeline.intervalChanged.connect(self._interval_dragged)
        self.preview.positionChanged.connect(self.timeline.set_playhead)
        self.preview.durationChanged.connect(self._timeline_duration_changed)
        self.preview.addClipRequested.connect(self._add_clip_at_position)
        preview_layout.addWidget(self.timeline)
        self.preview.loadError.connect(self.mediaError)

        self.inspector = ClipInspector(taxonomy)
        self.inspector.setObjectName("taggingInspector")
        inspector_scroll = QScrollArea()
        inspector_scroll.setObjectName("taggingInspectorScroll")
        inspector_scroll.setWidgetResizable(True)
        inspector_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inspector_scroll.setMinimumWidth(270)
        inspector_scroll.setMinimumHeight(200)
        self.inspector.setMinimumWidth(0)
        self.inspector.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Preferred
        )
        inspector_scroll.setWidget(self.inspector)
        self.inspector_scroll = inspector_scroll
        annotation_editor = self.inspector.annotation_editor
        nested_tag_lists = [
            annotation_editor.attributes_1.selection_list,
            annotation_editor.attributes_2.selection_list,
            annotation_editor.subtags.selection_list,
        ]
        main_tag_popup_views = [
            combo.view()
            for combo in annotation_editor.findChildren(QComboBox)
        ]
        self._inspector_wheel_router = InspectorWheelRouter(
            inspector_scroll,
            nested_tag_lists + main_tag_popup_views,
        )
        split.addWidget(preview_panel)
        split.addWidget(inspector_scroll)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 7)
        split.setStretchFactor(2, 3)
        split.setSizes([235, 760, 350])
        layout.addWidget(split, 1)

        footer = QWidget()
        footer.setObjectName("workspaceFooter")
        self.footer = footer
        actions = QHBoxLayout(footer)
        actions.setContentsMargins(4, 2, 4, 2)
        actions.setSpacing(6)
        self.workspace_status_label = QLabel("Select a clip to inspect it.")
        self.workspace_status_label.setObjectName("workspaceSaveStatus")
        self.workspace_status_label.setMinimumWidth(0)
        self.export_eligibility_label = QLabel(
            "Training export eligibility: select a clip"
        )
        self.export_eligibility_label.setObjectName("exportEligibility")
        self.export_eligibility_label.setMinimumWidth(0)
        self.batch_export_progress = QProgressBar()
        self.batch_export_progress.setObjectName("batchExportProgress")
        self.batch_export_progress.setRange(0, 100)
        self.batch_export_progress.hide()
        self.batch_export_button = QPushButton("Batch Export Selected (0)")
        self.batch_export_button.setObjectName("batchExportButton")
        self.batch_export_button.setEnabled(False)
        self.batch_export_button.clicked.connect(self.browser._emit_batch_export)
        actions.addWidget(self.workspace_status_label, 1)
        actions.addWidget(self.export_eligibility_label, 1)
        actions.addWidget(self.batch_export_progress, 1)
        actions.addWidget(self.batch_export_button)
        layout.addWidget(footer)
        self.browser.exportSelectionChanged.connect(
            self._update_batch_export_button
        )
        self.browser.batchExportRequested.connect(self.batchExportRequested)
        self.browser.selectionChanged.connect(self._select_clip)
        self.browser.thumbnailRequested.connect(self.thumbnailRequested)
        self.inspector.createProposalRequested.connect(self.createProposalRequested)
        self.inspector.validationError.connect(self.mediaError)
        self.inspector.adjustRequested.connect(self.adjustRequested)
        self.inspector.workflowStatusRequested.connect(self.workflowStatusRequested)
        self.inspector.annotationSaveRequested.connect(self.annotationSaveRequested)
        self.inspector.annotationReviewRequested.connect(self.annotationReviewRequested)
        self._clips: list[dict[str, Any]] = []
        self._selected_clip_id: str | None = None
        self.current_source_id: str | None = None

    @property
    def selected_clip_id(self) -> str | None:
        return self._selected_clip_id

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._initial_column_sizes_applied:
            self._initial_column_sizes_applied = True
            QTimer.singleShot(0, self._set_initial_column_sizes)

    def _set_initial_column_sizes(self) -> None:
        available = max(
            0,
            self.columns_splitter.width() - 2 * self.columns_splitter.handleWidth(),
        )
        left = min(260, max(self.browser.minimumWidth(), round(available * 0.19)))
        right = min(
            360,
            max(self.inspector_scroll.minimumWidth(), round(available * 0.25)),
        )
        center = max(240, available - left - right)
        self.columns_splitter.setSizes([left, center, right])

    def _update_batch_export_button(self, count: int) -> None:
        self.batch_export_button.setText(f"Batch Export Selected ({count})")
        self.batch_export_button.setEnabled(
            count > 0 and not self.batch_export_progress.isVisible()
        )

    def set_batch_export_state(
        self, *, active: bool, message: str, failed: bool = False
    ) -> None:
        self.workspace_status_label.setText(message)
        self.workspace_status_label.setToolTip(message)
        if active:
            self.batch_export_progress.setRange(0, 0)
            self.batch_export_progress.setFormat("Exporting selected Clips...")
            self.batch_export_progress.show()
            self.batch_export_button.setEnabled(False)
        else:
            self.batch_export_progress.hide()
            self.batch_export_progress.setRange(0, 100)
            self.batch_export_progress.setValue(100 if not failed else 0)
            self._update_batch_export_button(
                len(self.browser.selected_clip_ids())
            )

    def set_batch_export_progress(self, progress: dict[str, Any]) -> None:
        completed = int(progress["completed"])
        total = int(progress["total"])
        success_count = int(progress["success_count"])
        failure_count = int(progress["failure_count"])
        self.batch_export_progress.setRange(0, max(1, total))
        self.batch_export_progress.setValue(completed)
        self.batch_export_progress.setFormat(
            f"Exporting {completed}/{total} Clips..."
        )
        self.set_save_status(
            f"Batch export: {completed}/{total} complete; "
            f"{success_count} exported, {failure_count} failed."
        )

    def set_save_status(self, message: str) -> None:
        self.workspace_status_label.setText(message)
        self.workspace_status_label.setToolTip(message)

    def _set_export_eligibility(
        self, clip: dict[str, Any] | None, annotation: dict[str, Any] | None
    ) -> None:
        if clip is None:
            text = "Training export eligibility: select a clip"
        elif annotation is None:
            text = "Training export eligibility: not eligible (no annotation)"
        elif (
            annotation.get("origin")
            in {"user_created", "user_corrected", "ai_accepted_by_user"}
            and annotation.get("review_status") == "verified"
        ):
            text = "Training export eligibility: eligible (verified)"
        else:
            text = (
                "Training export eligibility: not eligible "
                f"({annotation.get('review_status', 'unverified')})"
            )
        self.export_eligibility_label.setText(text)
        self.export_eligibility_label.setToolTip(text)

    def set_sources(
        self,
        sources: list[dict[str, Any]],
        selected_id: str | None = None,
        *,
        select_first: bool = True,
    ) -> None:
        previous = selected_id or self.source_combo.currentData()
        with QSignalBlocker(self.source_combo):
            self.source_combo.clear()
            for source in sources:
                self.source_combo.addItem(Path(source["source_path"]).name, source["id"])
            index = self.source_combo.findData(previous) if previous else -1
            if index < 0 and self.source_combo.count() and select_first:
                index = 0
            self.source_combo.setCurrentIndex(index)
        if self.source_combo.currentIndex() >= 0:
            self._source_changed(self.source_combo.currentIndex())
        else:
            self.current_source_id = None
            self.preview.clear()
            self.set_clips([], None, None, 0)
        self.generate_proposals_button.setEnabled(
            self.source_combo.currentIndex() >= 0
        )

    def set_proposal_generation_active(self, active: bool) -> None:
        self.generate_proposals_button.setEnabled(
            not active and self.source_combo.currentIndex() >= 0
        )
        self.cancel_proposals_button.setVisible(active)
        self.cancel_proposals_button.setEnabled(active)
        self.proposal_progress.setVisible(active)
        if not active:
            self.proposal_progress.setValue(0)

    def set_proposal_generation_progress(self, percent: int, message: str) -> None:
        self.proposal_progress.setValue(max(0, min(100, int(percent))))
        self.proposal_status.setText(message)
        if message.startswith("Saving "):
            self.cancel_proposals_button.setEnabled(False)

    def _source_changed(self, index: int) -> None:
        source_id = self.source_combo.itemData(index) if index >= 0 else None
        if source_id:
            self.current_source_id = str(source_id)
            self.sourceSelected.emit(str(source_id))
        else:
            self.current_source_id = None
            self.preview.clear()

    def load_video(self, path: str | Path, metadata: dict[str, Any]) -> None:
        self.preview.load(
            path,
            duration_ms=int(metadata.get("duration_ms") or 0),
            frame_rate=self._parse_frame_rate(metadata.get("frame_rate")),
        )

    def set_maximum_clip_duration(self, maximum_duration_ms: int) -> None:
        self.maximum_clip_duration_ms = int(maximum_duration_ms)
        self.timeline.maximum_clip_duration_ms = self.maximum_clip_duration_ms
        self.inspector.set_maximum_clip_duration(self.maximum_clip_duration_ms)

    def _timeline_zoom_changed(self, index: int) -> None:
        factor = self.timeline_zoom.itemData(index)
        if factor is None:
            return
        self.timeline.set_zoom(float(factor))
        self._sync_timeline_scroll()

    def _timeline_scroll_changed(self, value: int) -> None:
        self.timeline.set_view_fraction(value / 1000)

    def _sync_timeline_scroll(self) -> None:
        zoomed = self.timeline.zoom_factor > 1 and self.timeline.duration_ms > 0
        self.timeline_scroll.setEnabled(zoomed)
        with QSignalBlocker(self.timeline_scroll):
            self.timeline_scroll.setValue(round(self.timeline.view_fraction() * 1000))

    def _timeline_duration_changed(self, duration_ms: int) -> None:
        self.timeline.set_duration(duration_ms)
        self._sync_timeline_scroll()

    def _set_rejected_visible(self, visible: bool) -> None:
        self.timeline.show_rejected = visible
        self.timeline.update()

    def _add_clip_at_position(self, start_ms: int) -> None:
        duration_ms = self.preview.duration_ms
        end_ms = min(
            duration_ms,
            start_ms + min(DEFAULT_CLIP_DURATION_MS, self.maximum_clip_duration_ms),
        )
        try:
            validate_clip_interval(
                start_ms, end_ms, duration_ms, self.maximum_clip_duration_ms
            )
        except ValueError as error:
            self.mediaError.emit(str(error))
            return
        self.createProposalRequested.emit(start_ms, end_ms)

    @staticmethod
    def _parse_frame_rate(value: Any) -> float:
        try:
            if isinstance(value, str) and "/" in value:
                numerator, denominator = value.split("/", 1)
                return float(numerator) / float(denominator)
            return float(value)
        except (TypeError, ValueError, ZeroDivisionError):
            return 25.0

    def set_clips(
        self,
        clips: list[dict[str, Any]],
        selected_id: str | None,
        annotation: dict[str, Any] | None,
        duration_ms: int,
    ) -> None:
        self._clips = [dict(clip) for clip in clips]
        selected = next(
            (clip for clip in self._clips if clip["id"] == selected_id), None
        )
        self._selected_clip_id = selected_id if selected else None
        self.timeline.set_duration(duration_ms)
        self.timeline.set_intervals(self._clips)
        self.timeline.select_clip(self._selected_clip_id)
        self.timeline.maximum_clip_duration_ms = self.maximum_clip_duration_ms
        self._sync_timeline_scroll()
        self.browser.set_clips(self._clips)
        self.browser.set_selected(self._selected_clip_id)
        self.inspector.set_clip(
            selected,
            annotation if selected else None,
            duration_ms,
            self.maximum_clip_duration_ms,
        )
        self.set_annotation_context(selected, annotation if selected else None)
        if selected is not None:
            self.preview.seek_to(int(selected["start_ms"]))

    def select_clip(self, clip_id: str, annotation: dict[str, Any] | None) -> None:
        clip = next((item for item in self._clips if item["id"] == clip_id), None)
        if clip is None:
            return
        self._selected_clip_id = clip_id
        self.timeline.select_clip(clip_id)
        self.browser.set_selected(clip_id)
        self.timeline.ensure_interval_visible(
            int(clip["start_ms"]), int(clip["end_ms"])
        )
        self._sync_timeline_scroll()
        self.inspector.set_clip(
            clip,
            annotation,
            self.preview.duration_ms or self.timeline.duration_ms,
            self.maximum_clip_duration_ms,
        )
        self.set_annotation_context(clip, annotation)
        self.preview.seek_to(int(clip["start_ms"]))
        self.clipSelected.emit(clip_id)

    def set_annotation_context(
        self,
        clip: dict[str, Any] | None,
        annotation: dict[str, Any] | None,
    ) -> None:
        self._set_export_eligibility(clip, annotation)
        if clip is None:
            self.set_save_status("Select a clip to inspect it.")
        elif annotation is None:
            self.set_save_status("No annotation saved for this clip.")
        else:
            self.set_save_status(
                f"Saved revision {annotation['revision']} "
                f"({annotation['review_status']})."
            )

    def _select_clip(self, clip_id: str) -> None:
        if clip_id == self._selected_clip_id:
            return
        self._selected_clip_id = clip_id
        clip = next((item for item in self._clips if item["id"] == clip_id), None)
        self.timeline.select_clip(clip_id)
        self.browser.set_selected(clip_id)
        if clip is not None:
            self.timeline.ensure_interval_visible(
                int(clip["start_ms"]), int(clip["end_ms"])
            )
            self._sync_timeline_scroll()
        self.clipSelected.emit(clip_id)

    def _interval_dragged(self, clip_id: str, start_ms: int, end_ms: int) -> None:
        clip = next((item for item in self._clips if item["id"] == clip_id), None)
        if clip is not None:
            clip["start_ms"], clip["end_ms"] = start_ms, end_ms
            self.browser.update_interval(clip_id, start_ms, end_ms)
            self.inspector.set_draft_interval(start_ms, end_ms)


WORKSPACE_STYLESHEET = """
QWidget { background: #151c27; color: #e8edf5; font-size: 10pt; }
QMainWindow, QStackedWidget { background: #111720; }
QTabWidget::pane {
  background: #151c27; border: 1px solid #35445a; border-radius: 5px;
  top: -1px;
}
QTabBar::tab {
  background: #202a38; color: #c4cfdd; border: 1px solid #35445a;
  padding: 8px 16px; margin-right: 4px; min-width: 110px;
  border-top-left-radius: 5px; border-top-right-radius: 5px;
}
QTabBar::tab:selected {
  background: #315783; color: #ffffff; border-color: #547eae;
  font-weight: 700;
}
QTabBar::tab:!selected:hover {
  background: #2b394c; color: #f0f5fc; border-color: #536a85;
}
QGroupBox {
  border: 1px solid #35445a; border-radius: 5px; margin-top: 6px;
  padding: 4px; font-weight: 700;
}
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #d7e2f0; }
QGroupBox::indicator {
  width: 13px; height: 13px; border: 1px solid #62758d;
  border-radius: 3px; background: #202a38;
}
QGroupBox::indicator:checked { background: #4b83bd; border-color: #75adf2; }
QLabel#panelTitle { color: #a9b8cb; font-size: 9pt; font-weight: 700; }
QLabel#clipStatus { color: #87b9ff; font-weight: 700; }
QLabel#emptyState { color: #8d9bb0; padding: 18px; }
QLabel#exportSelectionCount, QLabel#workspaceSaveStatus, QLabel#exportEligibility {
  color: #a9b8cb; font-size: 9pt;
}
QPushButton#batchExportButton { background: #315783; color: #ffffff; font-weight: 700; }
QPushButton, QComboBox, QLineEdit, QSpinBox {
  background: #222d3c; border: 1px solid #35445a; border-radius: 5px;
  padding: 3px 6px; min-height: 18px;
}
QCheckBox { spacing: 6px; }
QCheckBox::indicator {
  width: 14px; height: 14px; border: 1px solid #62758d;
  border-radius: 3px; background: #202a38;
}
QCheckBox::indicator:checked { background: #4b83bd; border-color: #75adf2; }
QPushButton:hover { background: #2d3b4f; border-color: #6488b8; }
QPushButton:disabled { color: #68768a; background: #1a222e; }
QComboBox QAbstractItemView { background: #202a38; selection-background-color: #3b5f8c; }
QMenu { background: #202a38; color: #e8edf5; border: 1px solid #35445a; }
QMenu::item:selected { background: #3b5f8c; }
QToolTip { color: #eef4fc; background: #202a38; border: 1px solid #536a85; }
QListWidget, QTreeWidget {
  background: #1b2431; border: 1px solid #2d3b4f; border-radius: 4px;
  outline: 0;
}
QListWidget::item, QTreeWidget::item { padding: 3px 4px; }
QListWidget::item:selected, QTreeWidget::item:selected {
  background: #3b5f8c; color: #ffffff; border-radius: 3px;
}
QListWidget::item:hover, QTreeWidget::item:hover { background: #2d3b4f; }
QSlider::groove:horizontal { height: 5px; background: #2e3a4b; border-radius: 2px; }
QSlider::handle:horizontal { width: 12px; margin: -5px 0; background: #75adf2; border-radius: 6px; }
QScrollArea { border: 0; }
QScrollBar:vertical {
  background: #151c27; width: 10px; margin: 0;
}
QScrollBar::handle:vertical {
  background: #3a4b61; min-height: 24px; border-radius: 4px;
}
QScrollBar::handle:vertical:hover { background: #58789e; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal {
  background: #151c27; height: 10px; margin: 0;
}
QScrollBar::handle:horizontal {
  background: #3a4b61; min-width: 24px; border-radius: 4px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QSplitter::handle { background: #253142; }
"""
