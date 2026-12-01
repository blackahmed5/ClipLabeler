from __future__ import annotations

import json
from typing import Any, Sequence

from PySide6.QtCore import QRect, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..taxonomy import CLOTHING_ACTIONS


DEFAULT_CLOTHING_STATE_CODES = frozenset({
    "bare", "clothed", "bot", "nobot", "top", "notop",
    "bra", "nobra", "panty", "nopanty",
})
SPECIFIC_CLOTHING_GROUPS = frozenset({
    "Outer Tags", "Upper Tags", "Lower Tags", "Panty Tags", "Legs Tags",
})

MAIN_TAG_UI_GROUP_ORDER = (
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

MAIN_TAG_UI_GROUP_HIERARCHY = {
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

MAIN_TAG_UI_SECTION_ORDER = (
    "Other / General",
    "Player Oral Actions",
    "Girl Oral Actions",
    "Oral & Body Contact",
    "Player Sexual Acts",
    "Manual Stimulation",
    "Groping & Touching",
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
    "Player Removes Clothing",
    "Girl Self-Removes Clothing",
    "Player Tears Clothing",
)

_MAIN_TAG_UI_GROUP_OVERRIDES = {
    **dict.fromkeys(
        ("blowjob", "use_mouth", "lick_ass", "lick_pussy"),
        "Player Oral Actions",
    ),
    **dict.fromkeys(
        ("fuck_ass", "fuck_pussy", "fuck_boobs", "fuck_thighs"),
        "Player Sexual Acts",
    ),
    **dict.fromkeys(
        ("finger_ass", "finger_pussy", "player_masturbate", "handjob"),
        "Manual Stimulation",
    ),
    **dict.fromkeys(
        ("tease_ass", "tease_clit", "tease_lower", "tease_upper"),
        "Teasing Actions",
    ),
    "rimjob": "Girl Oral Actions",
    **dict.fromkeys(
        ("masturbate", "girl_aroused_reaction"),
        "Girl Stimulation & Orgasm",
    ),
    **dict.fromkeys(
        ("kiss", "suck_fingers", "suck_nipples", "suck_toes"),
        "Oral & Body Contact",
    ),
    **dict.fromkeys(
        ("facial", "wear_cum_panties"),
        "Cumshots & Creampies",
    ),
    "lotion_rub": "Body Care & Grooming",
    **dict.fromkeys(
        ("flash_boobs", "flash_pussy", "flash_ass"),
        "Exposure & Display",
    ),
    "remove_buttplug": "Buttplug Actions",
}

_MAIN_TAG_UI_GROUP_RENAMES = {
    "Misc": "Other / General",
    "Player Cumshots & Creampies": "Cumshots & Creampies",
    "Pee Fetish Tags": "Urination & Showering",
    "Player Removing Clothing": "Player Removes Clothing",
    "Player Removing Specific": "Player Removes Clothing",
    "Girl Self-Removing Clothing": "Girl Self-Removes Clothing",
    "Girl Self-Removing Specific": "Girl Self-Removes Clothing",
    "Player Tearing Clothing": "Player Tears Clothing",
    "Player Tearing Specific": "Player Tears Clothing",
}

_GENERATED_CLOTHING_UI_GROUPS = {
    "remove_": "Player Removes Clothing",
    "strip_": "Girl Self-Removes Clothing",
    "tear_": "Player Tears Clothing",
}


def main_tag_selection_groups(
    taxonomy, allowed_codes: set[str] | None = None
) -> dict[str, list[tuple[str, str]]]:
    groups: dict[str, list[tuple[str, str]]] = {}
    seen_codes: set[str] = set()

    def add(group_name: str, display_name: str, code: str) -> None:
        if code in seen_codes or (
            allowed_codes is not None and code not in allowed_codes
        ):
            return
        seen_codes.add(code)
        groups.setdefault(group_name, []).append((display_name, code))

    for code, definition in taxonomy.main_definitions.items():
        if definition.get("status") != "active":
            continue
        group_name = _MAIN_TAG_UI_GROUP_OVERRIDES.get(code)
        if group_name is None:
            group_name = _MAIN_TAG_UI_GROUP_RENAMES.get(
                definition.get("group", "Other"),
                definition.get("group", "Other"),
            )
        add(group_name, definition["display_name"], code)

    action_labels = {
        "remove_": "Remove",
        "strip_": "Strip",
        "tear_": "Tear",
    }
    for item_code, item in taxonomy.clothing_items.items():
        for action in CLOTHING_ACTIONS:
            code = f"{action}{item_code}"
            if not taxonomy.is_main_tag(code):
                continue
            group_name = (
                "Buttplug Actions"
                if item_code == "buttplug"
                else _GENERATED_CLOTHING_UI_GROUPS[action]
            )
            add(
                group_name,
                f"{action_labels[action]} {item['display_name']}",
                code,
            )

    ordered_groups = {
        name: sorted(entries, key=lambda entry: entry[0].casefold())
        for name in MAIN_TAG_UI_SECTION_ORDER
        if (entries := groups.get(name))
    }
    ordered_groups.update(
        {
            name: sorted(entries, key=lambda entry: entry[0].casefold())
            for name, entries in groups.items()
            if name not in ordered_groups
        }
    )
    return ordered_groups


class MainAttributePicker(QGroupBox):
    selectionChanged = Signal()

    def __init__(self, taxonomy, parent: QWidget | None = None):
        super().__init__("Main Tag attributes", parent)
        self.taxonomy = taxonomy
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(2)
        self.selection_list = QListWidget()
        self.selection_list.setObjectName("mainAttributeList")
        self.selection_list.setSelectionMode(QAbstractItemView.MultiSelection)
        self.selection_list.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.selection_list.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Preferred
        )
        self.selection_list.setTextElideMode(Qt.ElideRight)
        self.selection_list.setMinimumHeight(62)
        self.selection_list.setMaximumHeight(88)
        self.selection_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        layout.addWidget(self.selection_list)
        self.modifier_combo = QComboBox()
        self.modifier_combo.setObjectName("mainTagModifier")
        self.modifier_combo.addItem("None", None)
        for modifier in ("not", "only", "ignore"):
            self.modifier_combo.addItem(modifier, modifier)
        self.modifier_combo.currentIndexChanged.connect(
            lambda _index: self.selectionChanged.emit()
        )
        modifier_row = QHBoxLayout()
        modifier_label = QLabel("Optional modifier")
        modifier_label.setBuddy(self.modifier_combo)
        modifier_row.addWidget(modifier_label)
        modifier_row.addWidget(self.modifier_combo, 1)
        layout.addLayout(modifier_row)
        self.legacy_modifier_label = QLabel()
        self.legacy_modifier_label.setObjectName("legacyMainModifiers")
        self.legacy_modifier_label.setWordWrap(True)
        self.legacy_modifier_label.hide()
        layout.addWidget(self.legacy_modifier_label)
        self.items: dict[str, QListWidgetItem] = {}
        self._previous_selection: set[str] = set()
        self.definitions = {
            entry["code"]: entry
            for entry in taxonomy.attribute_definitions.values()
            if entry.get("status") == "active"
        }
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        for code, definition in self.definitions.items():
            item = QListWidgetItem(code)
            item.setData(Qt.UserRole, code)
            self.items[code] = item
            self.selection_list.addItem(item)
        self.selection_list.itemSelectionChanged.connect(self._selection_changed)

    def _selection_changed(self) -> None:
        selected = {
            code for code, item in self.items.items() if item.isSelected()
        }
        exclusive_pair = {"female_": "lesbian_", "lesbian_": "female_"}
        newly_selected = selected - self._previous_selection
        current = self.selection_list.currentItem()
        current_code = str(current.data(Qt.UserRole)) if current else None
        if {"female_", "lesbian_"} <= selected:
            keep = (
                current_code
                if current_code in newly_selected
                else next(iter(newly_selected), current_code)
            )
            other = exclusive_pair.get(keep)
            if other in self.items:
                blocker = QSignalBlocker(self.selection_list)
                self.items[other].setSelected(False)
                del blocker
                selected.discard(other)
        self._previous_selection = selected
        self.selectionChanged.emit()

    def _set_selected_values(self, selected: set[str]) -> None:
        blocker = QSignalBlocker(self.selection_list)
        for code, item in self.items.items():
            item.setSelected(code in selected)
        self._previous_selection = selected.intersection(self.items)
        del blocker

    def set_tag(
        self,
        code: str | None,
        selected: list[str] | None = None,
        display_name: str | None = None,
        legacy_modifiers: list[str] | None = None,
        modifier: str | None = None,
    ) -> None:
        label = display_name or next(
            (entry["display_name"] for entry in self.taxonomy.main_definitions.values()
             if entry["code"] == code),
            code,
        )
        self.setTitle(f"Attributes for {label}" if code else "Main Tag attributes")
        self._set_selected_values(set(selected or []))
        self.selection_list.setEnabled(code is not None)
        self.modifier_combo.setEnabled(code is not None)
        modifier_index = self.modifier_combo.findData(modifier)
        self.modifier_combo.setCurrentIndex(
            modifier_index if modifier_index >= 0 else 0
        )
        modifiers = list(legacy_modifiers or [])
        self.legacy_modifier_label.setText(
            f"Preserved legacy metadata: {', '.join(modifiers)}"
            if modifiers
            else ""
        )
        self.legacy_modifier_label.setVisible(bool(modifiers))
        self.selectionChanged.emit()

    def selected_values(self) -> list[str]:
        return [
            code for code, item in self.items.items()
            if item.isSelected()
        ]

    def selected_modifier(self) -> str | None:
        value = self.modifier_combo.currentData()
        return str(value) if value is not None else None

    def has_valid_selection(self) -> bool:
        return not (
            self.items.get("female_")
            and self.items.get("lesbian_")
            and self.items["female_"].isSelected()
            and self.items["lesbian_"].isSelected()
        ) and self.selected_modifier() in (None, "not", "only", "ignore")


class MainTagComboBox(QComboBox):
    selectionRequested = Signal()

    def showPopup(self) -> None:
        self.selectionRequested.emit()

    def wheelEvent(self, event) -> None:
        event.ignore()

    def keyPressEvent(self, event) -> None:
        if event.key() in (
            Qt.Key_Down,
            Qt.Key_Space,
            Qt.Key_Return,
            Qt.Key_Enter,
            Qt.Key_F4,
        ):
            self.selectionRequested.emit()
            event.accept()
            return
        if event.key() in (Qt.Key_Up, Qt.Key_PageUp, Qt.Key_PageDown):
            event.ignore()
            return
        event.ignore()


class GeneralSubTagPicker(QWidget):
    selectionChanged = Signal()

    def __init__(self, taxonomy, parent: QWidget | None = None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.taxonomy = taxonomy
        self._items: dict[str, QTreeWidgetItem] = {}
        self._legacy_ignore_sub_tag_codes = set(
            taxonomy.legacy_ignore_sub_tag_codes
        )
        self._definitions = {
            entry["code"]: entry
            for entry in taxonomy.definitions["general_sub_tags"]
            if entry.get("status") == "active"
            and entry.get("group") != "Ignore Tags"
        }
        self._namespace_by_code = {
            code: definition["id"].partition(".")[0]
            for code, definition in self._definitions.items()
        }
        self._previous_selection: set[str] = set()
        self._legacy_values: list[dict[str, Any]] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.selection_summary = QLabel("No General Sub Tags selected")
        self.selection_summary.setWordWrap(True)
        layout.addWidget(self.selection_summary)
        self.legacy_values_label = QLabel()
        self.legacy_values_label.setObjectName("legacySubTagValues")
        self.legacy_values_label.setWordWrap(True)
        self.legacy_values_label.hide()
        layout.addWidget(self.legacy_values_label)
        self.selection_list = QTreeWidget()
        self.selection_list.setObjectName("generalSubTagList")
        self.selection_list.setColumnCount(1)
        self.selection_list.setHeaderHidden(True)
        self.selection_list.setRootIsDecorated(True)
        self.selection_list.setItemsExpandable(True)
        self.selection_list.setUniformRowHeights(True)
        self.selection_list.setSelectionMode(QAbstractItemView.MultiSelection)
        self.selection_list.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.selection_list.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Preferred
        )
        self.selection_list.setTextElideMode(Qt.ElideRight)
        self.selection_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.selection_list.setMinimumHeight(86)
        self.selection_list.setMaximumHeight(150)
        self.selection_list.itemSelectionChanged.connect(self._selection_changed)
        groups: dict[str, list[dict[str, Any]]] = {}
        default_states: list[dict[str, Any]] = []
        specific_clothing: list[dict[str, Any]] = []
        for definition in self._definitions.values():
            group_name = definition.get("group", "Other")
            code = definition["code"]
            if code in DEFAULT_CLOTHING_STATE_CODES:
                default_states.append(definition)
            elif (
                group_name in SPECIFIC_CLOTHING_GROUPS
                or (group_name == "Generic Tags" and code != "buttplug")
            ):
                specific_clothing.append(definition)
            else:
                groups.setdefault(group_name, []).append(definition)
        ordered_groups = [
            ("Default Clothing States", default_states),
            ("Specific Clothing", specific_clothing),
            *groups.items(),
        ]
        for group_name, definitions in ordered_groups:
            if not definitions:
                continue
            group_item = QTreeWidgetItem([group_name])
            group_item.setFlags(Qt.ItemIsEnabled)
            group_font = group_item.font(0)
            group_font.setBold(True)
            group_item.setFont(0, group_font)
            self.selection_list.addTopLevelItem(group_item)
            for definition in definitions:
                self._add_tag_item(group_item, definition)
            group_item.setExpanded(group_name != "Specific Clothing")
        layout.addWidget(self.selection_list, 1)

        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def _add_tag_item(
        self, parent: QTreeWidgetItem, definition: dict[str, Any]
    ) -> None:
        code = definition["code"]
        item = QTreeWidgetItem(parent, [definition["display_name"]])
        item.setData(0, Qt.UserRole, code)
        self._items[code] = item

    def _selection_changed(self) -> None:
        selected = {
            code for code, item in self._items.items() if item.isSelected()
        }
        newly_selected = selected - self._previous_selection
        current = self.selection_list.currentItem()
        current_code = (
            str(current.data(0, Qt.UserRole))
            if current is not None and current.data(0, Qt.UserRole) is not None
            else None
        )
        if current_code in newly_selected:
            namespace = self._namespace_by_code[current_code]
            maximum = self.taxonomy.sub_group_rules.get(namespace, {}).get("max_values")
            if maximum == 0:
                selected.discard(current_code)
            elif maximum is not None:
                peers = [
                    code for code in self._items
                    if code != current_code
                    and self._namespace_by_code[code] == namespace
                    and code in selected
                ]
                while len(peers) >= maximum:
                    selected.discard(peers.pop(0))
        blocker = QSignalBlocker(self.selection_list)
        for code, item in self._items.items():
            item.setSelected(code in selected)
        del blocker
        self._previous_selection = selected
        self._update_summary()
        self.selectionChanged.emit()

    def _update_summary(self) -> None:
        selected = [
            item.text(0) for item in self._items.values() if item.isSelected()
        ]
        self.selection_summary.setText(
            f"Selected ({len(selected)}): {', '.join(selected)}"
            if selected else "No General Sub Tags selected"
        )

    def set_values(self, values: list[dict[str, Any]]) -> None:
        self._legacy_values = []
        selected: set[str] = set()
        for tag in values:
            code = str(tag["code"])
            if (
                code not in self._items
                or code in self._legacy_ignore_sub_tag_codes
                or bool(tag.get("only"))
            ):
                self._legacy_values.append(dict(tag))
            else:
                selected.add(code)
        self.legacy_values_label.setText(
            "Preserved legacy values: "
            + ", ".join(
                f"{tag['code']}{'_only' if tag.get('only') else ''}"
                for tag in self._legacy_values
            )
        )
        self.legacy_values_label.setVisible(bool(self._legacy_values))
        blocker = QSignalBlocker(self.selection_list)
        for code, item in self._items.items():
            item.setSelected(code in selected)
        del blocker
        self._previous_selection = set(selected)
        self._update_summary()

    def selected_values(self) -> list[dict[str, Any]]:
        return [
            {"code": code, "only": False}
            for code, item in self._items.items()
            if item.isSelected()
        ] + list(self._legacy_values)

    def has_valid_cardinality(self) -> bool:
        counts: dict[str, int] = {}
        for code, item in self._items.items():
            if item.isSelected():
                namespace = self._namespace_by_code[code]
                counts[namespace] = counts.get(namespace, 0) + 1
        for namespace, count in counts.items():
            maximum = self.taxonomy.sub_group_rules.get(namespace, {}).get("max_values")
            if maximum is not None and count > maximum:
                return False
        return True


class TagSelectionDialog(QDialog):
    def __init__(
        self,
        *,
        title: str,
        instructions: str,
        groups: dict[str, list[tuple[str, str]]],
        selected: list[str] | None = None,
        allow_multiple: bool = False,
        max_selected: int | None = None,
        expandable_groups: bool = False,
        group_hierarchy: dict[str, tuple[str, ...]] | None = None,
        group_order: Sequence[str] | None = None,
        allow_clear: bool = False,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.allow_multiple = allow_multiple
        self.max_selected = max_selected
        self.expandable_groups = expandable_groups
        self._group_hierarchy = dict(group_hierarchy or {})
        self._group_order = tuple(group_order or ())
        self.selection_cleared = False
        self._all_groups = dict(groups)
        self._selected = list(selected or [])

        self.setWindowTitle(title)
        screen = parent.screen() if parent is not None else QApplication.primaryScreen()
        if screen is not None:
            self.fit_to_available_geometry(screen.availableGeometry())
        else:
            self.resize(520, 420)

        layout = QVBoxLayout(self)
        info = QLabel(instructions)
        info.setWordWrap(True)
        layout.addWidget(info)

        self.group_combo = QComboBox()
        self.group_combo.addItem("All groups", "__all__")
        for group_name in sorted(self._all_groups):
            self.group_combo.addItem(group_name, group_name)
        self.group_combo.currentIndexChanged.connect(self._refresh_group)
        layout.addWidget(self.group_combo)
        if expandable_groups:
            self.group_combo.hide()

        self.selection_tree = QTreeWidget()
        self.selection_tree.setColumnCount(1)
        self.selection_tree.setHeaderHidden(True)
        self.selection_tree.setSelectionMode(
            QAbstractItemView.MultiSelection if allow_multiple else QAbstractItemView.SingleSelection
        )
        self.selection_tree.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.selection_tree.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.selection_tree, 1)

        self.summary = QLabel("No selections")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.clear_selection_button = QPushButton("Clear selection")
        self.clear_selection_button.setVisible(allow_clear)
        self.clear_selection_button.clicked.connect(self._clear_selection)
        layout.addWidget(self.clear_selection_button)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.setObjectName("tagSelectionDialogButtons")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._build_tree()
        self._apply_selection(self._selected)

    def fit_to_available_geometry(self, available: QRect) -> None:
        width = max(1, min(520, available.width() - 24))
        height = max(1, min(420, available.height() - 48))
        self.setMinimumSize(min(320, width), min(240, height))
        self.resize(width, height)
        dialog_geometry = QRect(0, 0, width, height)
        dialog_geometry.moveCenter(available.center())
        self.setGeometry(dialog_geometry)

    def _iter_group_items(self):
        def iter_tag_items(parent):
            for index in range(parent.childCount()):
                item = parent.child(index)
                if item.data(0, Qt.UserRole) is not None:
                    yield item
                else:
                    yield from iter_tag_items(item)

        yield from iter_tag_items(self.selection_tree.invisibleRootItem())

    @staticmethod
    def _add_tag_items(parent: QTreeWidgetItem, entries: list[tuple[str, str]]) -> None:
        for display_name, code in sorted(
            entries,
            key=lambda item: item[0].casefold(),
        ):
            child = QTreeWidgetItem([display_name])
            child.setData(0, Qt.UserRole, code)
            parent.addChild(child)

    def _build_tree(self) -> None:
        self.selection_tree.clear()
        active_group = self.group_combo.currentData()
        group_names = (
            list(self._group_order or self._all_groups)
            if self.expandable_groups
            else sorted(self._all_groups)
        )
        for group_name in group_names:
            if active_group not in (None, "__all__", group_name):
                continue
            child_sections = self._group_hierarchy.get(group_name, ())
            if child_sections:
                available_sections = [
                    section_name
                    for section_name in child_sections
                    if self._all_groups.get(section_name)
                ]
                if not available_sections:
                    continue
            elif not self._all_groups.get(group_name):
                continue

            group_item = QTreeWidgetItem([group_name])
            group_item.setFlags(Qt.ItemIsEnabled)
            font = group_item.font(0)
            font.setBold(True)
            group_item.setFont(0, font)
            if child_sections:
                for section_name in available_sections:
                    section_item = QTreeWidgetItem([section_name])
                    section_item.setFlags(Qt.ItemIsEnabled)
                    section_font = section_item.font(0)
                    section_font.setBold(True)
                    section_font.setItalic(True)
                    section_item.setFont(0, section_font)
                    self._add_tag_items(
                        section_item,
                        self._all_groups[section_name],
                    )
                    section_item.setExpanded(False)
                    group_item.addChild(section_item)
            else:
                self._add_tag_items(group_item, self._all_groups[group_name])
            self.selection_tree.addTopLevelItem(group_item)
            if self.expandable_groups:
                group_item.setExpanded(False)
        if not self.expandable_groups:
            self.selection_tree.expandAll()
        self._update_summary()

    def _refresh_group(self, _index: int) -> None:
        self._build_tree()

    def selected_codes(self) -> list[str]:
        selected: list[str] = []
        for item in self.selection_tree.selectedItems():
            code = item.data(0, Qt.UserRole)
            if code is not None:
                selected.append(str(code))
        return selected

    def _apply_selection(self, codes: Sequence[str]) -> None:
        selected = set(codes)
        blocker = QSignalBlocker(self.selection_tree)
        self.selection_tree.clearSelection()
        for item in self._iter_group_items():
            code = item.data(0, Qt.UserRole)
            if code is not None and str(code) in selected:
                item.setSelected(True)
                if self.expandable_groups:
                    ancestor = item.parent()
                    while ancestor is not None:
                        ancestor.setExpanded(True)
                        ancestor = ancestor.parent()
        del blocker
        self._update_summary()

    def _on_selection_changed(self) -> None:
        selections = self.selected_codes()
        if self.max_selected is not None and self.allow_multiple and len(selections) > self.max_selected:
            selected_items = list(self.selection_tree.selectedItems())
            self.selection_tree.clearSelection()
            for item in selected_items[-self.max_selected:]:
                item.setSelected(True)
            selections = self.selected_codes()
        self._update_summary()

    def _clear_selection(self) -> None:
        self.selection_cleared = True
        self.accept()

    def _update_summary(self) -> None:
        selections = self.selected_codes()
        if not selections:
            self.summary.setText("No selections")
            return
        limit_text = ""
        if self.max_selected is not None:
            limit_text = f" (limit {self.max_selected})"
        self.summary.setText(f"Selected: {', '.join(selections)}{limit_text}")


class MainTagSelectionDialog(TagSelectionDialog):
    def __init__(
        self,
        taxonomy,
        *,
        selected: list[str] | None = None,
        allowed_codes: set[str] | None = None,
        allow_clear: bool = False,
        parent: QWidget | None = None,
    ):
        visible_codes = (
            set(allowed_codes).union(selected or [])
            if allowed_codes is not None
            else None
        )
        groups = main_tag_selection_groups(taxonomy, visible_codes)
        super().__init__(
            title="Select Main Tag",
            instructions=(
                "Expand a group and its section, then choose a Main Tag. "
                "Groupings are for navigation only."
            ),
            groups=groups,
            selected=selected,
            allow_multiple=False,
            max_selected=1,
            expandable_groups=True,
            group_hierarchy=MAIN_TAG_UI_GROUP_HIERARCHY,
            group_order=MAIN_TAG_UI_GROUP_ORDER,
            allow_clear=allow_clear,
            parent=parent,
        )


class GeneralTagSelectionDialog(TagSelectionDialog):
    def __init__(self, taxonomy, *, selected: list[str] | None = None, parent: QWidget | None = None):
        groups: dict[str, list[tuple[str, str]]] = {}
        for definition in taxonomy.definitions.get("general_sub_tags", []):
            if not isinstance(definition, dict):
                continue
            if definition.get("status") != "active":
                continue
            if definition.get("group") == "Ignore Tags":
                continue
            groups.setdefault(definition.get("group", "Other"), []).append(
                (definition["display_name"], definition["code"])
            )
        super().__init__(
            title="Select General Sub Tag",
            instructions="Choose the General Sub Tags that describe this Clip. You can choose multiple values.",
            groups=groups,
            selected=selected,
            allow_multiple=True,
            max_selected=4,
            parent=parent,
        )


class AnnotationEditor(QWidget):
    saveRequested = Signal(list, list, dict)

    def __init__(self, taxonomy, parent: QWidget | None = None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.taxonomy = taxonomy
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        heading = QLabel("ANNOTATION")
        heading.setObjectName("panelTitle")
        layout.addWidget(heading)
        self.annotation_summary = QLabel("No annotation saved.")
        self.annotation_summary.setWordWrap(True)
        layout.addWidget(self.annotation_summary)

        main_tags_section = QGroupBox("Main Tags")
        main_tags_layout = QVBoxLayout(main_tags_section)
        self.main_tag_1 = self._main_tag_combo(required=True)
        self.main_tag_2 = self._main_tag_combo(required=False)
        main_form = QFormLayout()
        main_form.addRow("Main Tag 1 (required)", self.main_tag_1)
        main_tags_layout.addLayout(main_form)
        self.attributes_1 = MainAttributePicker(taxonomy)
        self.attributes_1.hide()
        main_tags_layout.addWidget(self.attributes_1)

        self.add_main_tag_button = QPushButton("Add Main Tag")
        self.add_main_tag_button.clicked.connect(
            lambda: self._open_main_tag_dialog()
        )
        self.add_main_tag_button.hide()
        main_tags_layout.addWidget(self.add_main_tag_button)

        self.main_tag_2_container = QWidget()
        self.main_tag_2_container.setObjectName("mainTag2Container")
        main_tag_2_layout = QVBoxLayout(self.main_tag_2_container)
        main_tag_2_layout.setContentsMargins(0, 0, 0, 0)
        main_tag_2_layout.setSpacing(4)
        second_form = QFormLayout()
        second_form.addRow("Main Tag 2", self.main_tag_2)
        main_tag_2_layout.addLayout(second_form)
        self.attributes_2 = MainAttributePicker(taxonomy)
        self.attributes_2.hide()
        main_tag_2_layout.addWidget(self.attributes_2)
        self.main_tag_2_container.hide()
        main_tags_layout.addWidget(self.main_tag_2_container)
        self.legacy_modifier_status = QLabel()
        self.legacy_modifier_status.setObjectName("legacyModifierMigrationStatus")
        self.legacy_modifier_status.setWordWrap(True)
        self.legacy_modifier_status.hide()
        main_tags_layout.addWidget(self.legacy_modifier_status)
        self.legacy_main_tag_status = QLabel()
        self.legacy_main_tag_status.setObjectName("legacyMainTagStatus")
        self.legacy_main_tag_status.setWordWrap(True)
        self.legacy_main_tag_status.hide()
        main_tags_layout.addWidget(self.legacy_main_tag_status)

        self.action_candidate_status = QLabel()
        self.action_candidate_status.setWordWrap(True)
        self.action_candidate_status.hide()
        main_tags_layout.addWidget(self.action_candidate_status)
        self.clear_action_candidate_filter_button = QPushButton(
            "Clear Action Group filter"
        )
        self.clear_action_candidate_filter_button.hide()
        self.clear_action_candidate_filter_button.clicked.connect(
            self.clear_action_group_filter
        )
        main_tags_layout.addWidget(self.clear_action_candidate_filter_button)
        layout.addWidget(main_tags_section)

        subtags_section = QGroupBox("General Sub Tags")
        subtags_layout = QVBoxLayout(subtags_section)
        self.subtags = GeneralSubTagPicker(taxonomy)
        subtags_layout.addWidget(self.subtags)
        self.add_sub_tag_button = QPushButton("Add Sub Tag")
        self.add_sub_tag_button.clicked.connect(self._open_subtag_dialog)
        subtags_layout.addWidget(self.add_sub_tag_button)
        layout.addWidget(subtags_section)

        review_row = QHBoxLayout()
        self.review_combo = QComboBox()
        self.review_combo.addItems(["unverified", "reviewed", "verified"])
        self.review_button = QPushButton("Append Review")
        self.review_button.clicked.connect(self._review_annotation)
        review_row.addWidget(self.review_combo, 1)
        review_row.addWidget(self.review_button)
        layout.addLayout(review_row)
        self.save_button = QPushButton("Save Annotation Revision")
        self.save_button.setText("Save Annotation")
        self.save_button.setToolTip("Save a new annotation revision for this Clip.")
        self.save_button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.save_button.clicked.connect(self._save_annotation)
        layout.addWidget(self.save_button)
        self.main_tag_1.currentIndexChanged.connect(
            lambda: self._main_tag_changed(1)
        )
        self.main_tag_2.currentIndexChanged.connect(
            lambda: self._main_tag_changed(2)
        )
        self.main_tag_1.activated.connect(lambda: self._mark_editor_edit())
        self.main_tag_2.activated.connect(lambda: self._mark_editor_edit())
        self.subtags.selectionChanged.connect(self._mark_editor_edit)
        self.attributes_1.selectionChanged.connect(self._mark_editor_edit)
        self.attributes_2.selectionChanged.connect(self._mark_editor_edit)
        self._annotation: dict[str, Any] | None = None
        self._saved_state: dict[str, Any] | None = None
        self._clip_id: str | None = None
        self._tag_codes = {1: None, 2: None}
        self._legacy_main_attributes = {1: [], 2: []}
        self._legacy_attribute_codes = {1: None, 2: None}
        self._main_tag_2_requested = False
        self._draft_dirty = False
        self._restoring_editor = False
        self._main_tag_options: list[tuple[str, str]] = []
        self._action_candidate_codes: set[str] | None = None
        self._modifier_migration: dict[str, Any] = {
            "main_tags": [],
            "sub_tags": [],
            "metadata": {},
        }
        self._populate_options()
        for button in (
            self.add_main_tag_button,
            self.clear_action_candidate_filter_button,
            self.add_sub_tag_button,
            self.review_button,
        ):
            button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.set_clip(None, None)

    def _main_tag_combo(self, *, required: bool) -> QComboBox:
        combo = MainTagComboBox()
        combo.setObjectName("mainTagRequired" if required else "mainTagOptional")
        combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        combo.setMinimumContentsLength(12)
        combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        combo.addItem("Select a Main Tag" if required else "None", None)
        combo.selectionRequested.connect(
            lambda combo=combo: self._open_main_tag_dialog(combo)
        )
        return combo

    def _populate_options(self) -> None:
        groups = main_tag_selection_groups(self.taxonomy)
        self._main_tag_options = [
            (display_name, code)
            for entries in groups.values()
            for display_name, code in entries
        ]
        self._refresh_main_tag_options()

    def _refresh_main_tag_options(self) -> None:
        for combo in (self.main_tag_1, self.main_tag_2):
            current_code = combo.currentData()
            allowed_codes = self._action_candidate_codes
            if allowed_codes is None:
                options = self._main_tag_options
            else:
                allowed_codes = set(allowed_codes)
                if current_code:
                    allowed_codes.add(current_code)
                options = [
                    option for option in self._main_tag_options
                    if option[1] in allowed_codes
                ]
            with QSignalBlocker(combo):
                combo.clear()
                combo.addItem(
                    "Select a Main Tag" if combo is self.main_tag_1 else "None",
                    None,
                )
                for label, code in options:
                    if (
                        self._action_candidate_codes is not None
                        and code == current_code
                        and code not in self._action_candidate_codes
                    ):
                        label = f"{label} (current annotation)"
                    combo.addItem(label, code)
                combo.setCurrentIndex(
                    combo.findData(current_code) if current_code else 0
                )

    def set_action_group_candidates(
        self,
        model_class: str | None,
        candidates: Sequence[str] = (),
        *,
        confidence: float | None = None,
        decision: str = "pending",
        message: str = "",
    ) -> None:
        if model_class is None:
            self._action_candidate_codes = None
            self._refresh_main_tag_options()
            self.action_candidate_status.setText(message)
            self.action_candidate_status.setVisible(bool(message))
            self.clear_action_candidate_filter_button.hide()
            return

        available_codes = {code for _, code in self._main_tag_options}
        candidate_codes = {
            code for code in candidates if code in available_codes
        }
        if not candidate_codes:
            self._action_candidate_codes = None
            self._refresh_main_tag_options()
            self.action_candidate_status.setText(
                message
                or "No mapped candidates are active in this taxonomy; "
                "all Main Tags remain available."
            )
            self.action_candidate_status.show()
            self.clear_action_candidate_filter_button.hide()
            return

        self._action_candidate_codes = candidate_codes
        self._refresh_main_tag_options()
        display_name = model_class.removeprefix("action_group_").replace(
            "_", " "
        ).title()
        confidence_text = (
            f"{confidence:.3f} confidence | " if confidence is not None else ""
        )
        self.action_candidate_status.setText(
            f"Experimental Action Group: {display_name} | "
            f"{confidence_text}{decision}. Main Tags are not assigned; "
            "choose one explicitly."
        )
        self.action_candidate_status.show()
        self.clear_action_candidate_filter_button.show()

    def clear_action_group_filter(self) -> None:
        self.set_action_group_candidates(None)

    def _open_subtag_dialog(self) -> None:
        current_values = self.subtags.selected_values()
        current = [tag["code"] for tag in current_values]
        dialog = GeneralTagSelectionDialog(
            self.taxonomy,
            selected=current,
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return
        existing = {
            tag["code"]: tag for tag in self.subtags.selected_values() if "code" in tag
        }
        values = []
        for code in dialog.selected_codes():
            tag = existing.get(code, {})
            values.append({"code": code, "only": bool(tag.get("only", False))})
        values.extend(
            tag for tag in current_values
            if tag["code"] not in self.subtags._items
        )
        self.subtags.set_values(values)

    def _target_main_tag_combo(self) -> QComboBox:
        if self.main_tag_1.currentData() is None:
            return self.main_tag_1
        self._main_tag_2_requested = True
        self._update_main_tag_visibility()
        return self.main_tag_2

    def _update_main_tag_visibility(self) -> None:
        has_main_1 = self.main_tag_1.currentData() is not None
        has_main_2 = self.main_tag_2.currentData() is not None
        self.attributes_1.setVisible(has_main_1)
        self.main_tag_2_container.setVisible(
            has_main_1 and self._main_tag_2_requested
        )
        self.attributes_2.setVisible(
            has_main_1 and self._main_tag_2_requested
        )
        self.attributes_2.setEnabled(has_main_2)
        self.add_main_tag_button.setVisible(
            has_main_1 and not self._main_tag_2_requested
        )

    def _open_main_tag_dialog(
        self, target_combo: QComboBox | None = None
    ) -> None:
        if target_combo is None:
            target_combo = self._target_main_tag_combo()
        self._show_main_tag_dialog(target_combo)

    def _show_main_tag_dialog(self, target_combo: QComboBox) -> None:
        current = [target_combo.currentData()] if target_combo.currentData() else []
        dialog = MainTagSelectionDialog(
            self.taxonomy,
            selected=current,
            allowed_codes=self._action_candidate_codes,
            allow_clear=target_combo is self.main_tag_2,
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return
        selected = dialog.selected_codes()
        if not selected:
            if dialog.selection_cleared:
                with QSignalBlocker(target_combo):
                    target_combo.setCurrentIndex(0)
                self._main_tag_changed(
                    1 if target_combo is self.main_tag_1 else 2
                )
            return
        code = selected[0]
        current_index = target_combo.findData(code)
        if current_index < 0:
            return
        with QSignalBlocker(target_combo):
            target_combo.setCurrentIndex(current_index)
        self._main_tag_changed(1 if target_combo is self.main_tag_1 else 2)

    def _main_tag_changed(self, which: int) -> None:
        combo = self.main_tag_1 if which == 1 else self.main_tag_2
        other = self.main_tag_2 if which == 1 else self.main_tag_1
        code = combo.currentData()
        if code and code == other.currentData():
            if which == 1:
                with QSignalBlocker(other):
                    other.setCurrentIndex(0)
                self._tag_codes[2] = None
                self.attributes_2.set_tag(None)
                self._legacy_main_attributes[2] = []
                self._legacy_attribute_codes[2] = None
                self._main_tag_2_requested = False
            else:
                with QSignalBlocker(combo):
                    combo.setCurrentIndex(0)
                code = None
        picker = self.attributes_1 if which == 1 else self.attributes_2
        if code != self._tag_codes[which]:
            definition = self.taxonomy.main_definitions.get(code, {})
            picker.set_tag(
                code,
                display_name=definition.get("display_name", code),
            )
            self._tag_codes[which] = code
            self._legacy_main_attributes[which] = []
            self._legacy_attribute_codes[which] = code
        if which == 1 and not code:
            with QSignalBlocker(self.main_tag_2):
                self.main_tag_2.setCurrentIndex(0)
            self._tag_codes[2] = None
            self.attributes_2.set_tag(None)
            self._legacy_main_attributes[2] = []
            self._legacy_attribute_codes[2] = None
            self._main_tag_2_requested = False
        elif which == 2 and not code:
            self._main_tag_2_requested = False
        self._update_main_tag_visibility()
        self._update_save_enabled()

    def set_clip(self, clip: dict[str, Any] | None, annotation: dict[str, Any] | None) -> None:
        self.clear_action_group_filter()
        self._restoring_editor = True
        self._draft_dirty = False
        self._clip_id = clip["id"] if clip else None
        self._annotation = annotation
        self._saved_state = None
        self._tag_codes = {1: None, 2: None}
        self._legacy_main_attributes = {1: [], 2: []}
        self._legacy_attribute_codes = {1: None, 2: None}
        self._main_tag_2_requested = False
        with QSignalBlocker(self.main_tag_1), QSignalBlocker(self.main_tag_2):
            self.main_tag_1.setCurrentIndex(0)
            self.main_tag_2.setCurrentIndex(0)
        self.attributes_1.set_tag(None)
        self.attributes_2.set_tag(None)
        self.subtags.set_values([])
        self._update_main_tag_visibility()
        self.review_button.setEnabled(False)
        self.review_combo.setEnabled(False)
        if clip is None:
            self.annotation_summary.setText("No annotation saved.")
            self.setEnabled(False)
            self._update_save_enabled()
            self._draft_dirty = False
            self._restoring_editor = False
            return
        self.setEnabled(True)
        mains = []
        subs = []
        self._modifier_migration = {
            "main_tags": [],
            "sub_tags": [],
            "metadata": {},
        }
        self.legacy_modifier_status.clear()
        self.legacy_modifier_status.hide()
        self.legacy_main_tag_status.clear()
        self.legacy_main_tag_status.hide()
        if annotation:
            stored_mains = json.loads(annotation["main_tags_json"])
            stored_subs = json.loads(annotation["sub_tags_json"])
            self._modifier_migration = self.taxonomy.migrate_annotation_modifiers(
                stored_mains,
                stored_subs,
                existing_metadata=json.loads(
                    annotation.get("modifier_metadata_json") or "{}"
                ),
                source_annotation=annotation,
            )
            mains = self._modifier_migration["main_tags"]
            subs = self._modifier_migration["sub_tags"]
            legacy_main_codes = [
                tag["code"] for tag in mains
                if not self.taxonomy.is_main_tag(tag["code"])
            ]
            if legacy_main_codes:
                self.legacy_main_tag_status.setText(
                    "Historical Main Tag(s) are no longer selectable: "
                    + ", ".join(legacy_main_codes)
                    + ". The original revision remains readable; select an active "
                    "Main Tag before saving a new revision. No replacement is inferred."
                )
                self.legacy_main_tag_status.show()
            self._show_modifier_migration_status()
            for index, tag in enumerate(mains[:2], 1):
                if index == 2:
                    self._main_tag_2_requested = True
                combo = self.main_tag_1 if index == 1 else self.main_tag_2
                combo_index = combo.findData(tag["code"])
                if combo_index >= 0:
                    with QSignalBlocker(combo):
                        combo.setCurrentIndex(combo_index)
                picker = self.attributes_1 if index == 1 else self.attributes_2
                attributes = list(tag.get("attributes", []))
                active_attributes = [
                    code for code in attributes if code in picker.items
                ]
                legacy_attributes = [
                    code for code in attributes if code not in picker.items
                ]
                definition = self.taxonomy.main_definitions.get(tag["code"], {})
                legacy_evidence = [
                    item
                    for item in self._modifier_migration["metadata"].get(
                        "evidence", []
                    )
                    if item.get("target_main_tag_code") == tag["code"]
                ]
                legacy_notes = [
                    f"{item['modifier']} ({self._legacy_evidence_label(item)})"
                    for item in legacy_evidence
                ]
                picker.set_tag(
                    tag["code"],
                    active_attributes,
                    definition.get("display_name", tag["code"]),
                    [*legacy_attributes, *legacy_notes],
                    tag.get("modifier"),
                )
                self._tag_codes[index] = tag["code"]
                self._legacy_main_attributes[index] = legacy_attributes
                self._legacy_attribute_codes[index] = tag["code"]
            self.subtags.set_values(subs)
            self._saved_state = {
                "main_tags": mains,
                "sub_tags": subs,
                "modifier_metadata": self._selected_modifier_metadata(mains),
            }
            index = self.review_combo.findText(annotation["review_status"])
            if index >= 0:
                self.review_combo.setCurrentIndex(index)
            self.review_combo.setEnabled(True)
            self.review_button.setEnabled(True)
            self.annotation_summary.setText(
                f"Revision {annotation['revision']} | {annotation['review_status']} | "
                f"{annotation['origin']}\n"
                f"Main: {', '.join(tag['code'] for tag in mains) or '-'} | "
                f"Sub: {', '.join(tag['code'] for tag in subs) or '-'}"
            )
        else:
            self.annotation_summary.setText("No annotation saved.")
            self._tag_codes = {1: None, 2: None}
            self._legacy_main_attributes = {1: [], 2: []}
            self._legacy_attribute_codes = {1: None, 2: None}
            self._main_tag_2_requested = False
            with QSignalBlocker(self.main_tag_1), QSignalBlocker(self.main_tag_2):
                self.main_tag_1.setCurrentIndex(0)
                self.main_tag_2.setCurrentIndex(0)
            self.attributes_1.set_tag(None)
            self.attributes_2.set_tag(None)
            self.subtags.set_values([])
            self._saved_state = {
                "main_tags": [],
                "sub_tags": [],
                "modifier_metadata": self._selected_modifier_metadata([]),
            }
        self._update_main_tag_visibility()
        self._update_save_enabled()
        self._draft_dirty = False
        self._restoring_editor = False

    @staticmethod
    def _legacy_evidence_label(evidence: dict[str, Any]) -> str:
        original = evidence.get("original_value", {})
        if evidence.get("source") == "main_tags_json.attributes":
            return f"{original.get('code', '')}.{original.get('attribute', 'not_')}"
        code = str(original.get("code", "legacy value"))
        return code + ("_only" if original.get("only") else "")

    def _show_modifier_migration_status(self) -> None:
        metadata = self._modifier_migration["metadata"]
        evidence = metadata.get("evidence", [])
        conflicts = metadata.get("conflicts", [])
        unresolved_ids = set(metadata.get("unresolved_evidence_ids", []))
        messages = []
        if conflicts:
            summaries = [
                f"{item['main_tag_code']}: {', '.join(item['modifiers'])}"
                for item in conflicts
            ]
            messages.append(
                "Conflicting legacy modifiers require review ("
                + "; ".join(summaries)
                + "). Choose a modifier explicitly; the original values are retained."
            )
        if unresolved_ids:
            values = [
                f"{item['modifier']} from {self._legacy_evidence_label(item)}"
                for item in evidence
                if item.get("evidence_id") in unresolved_ids
            ]
            messages.append(
                "Unresolved legacy modifier association: "
                + ", ".join(values)
                + ". No Main Tag was inferred; choose a matching modifier on exactly "
                "one Main Tag to associate compatible evidence, or leave it for review."
            )
        if evidence and not messages:
            messages.append(
                "Legacy modifiers were migrated without changing the historical "
                "annotation; original values and provenance are retained."
            )
        if messages:
            self.legacy_modifier_status.setText("\n".join(messages))
            self.legacy_modifier_status.show()

    def _selected_main_tags(self) -> list[dict[str, Any]]:
        main_tags: list[dict[str, Any]] = []
        for index, (combo, picker) in enumerate(
            (
                (self.main_tag_1, self.attributes_1),
                (self.main_tag_2, self.attributes_2),
            ),
            1,
        ):
            code = combo.currentData()
            if code:
                attributes = list(picker.selected_values())
                if self._legacy_attribute_codes.get(index) == code:
                    attributes.extend(
                        modifier
                        for modifier in self._legacy_main_attributes.get(index, [])
                        if modifier not in attributes
                    )
                payload = {
                    "code": code,
                    "attributes": attributes,
                }
                modifier = picker.selected_modifier()
                if modifier:
                    payload["modifier"] = modifier
                main_tags.append(payload)
        return main_tags

    def _selected_modifier_metadata(self, main_tags: list[dict[str, Any]]) -> dict[str, Any]:
        return self.taxonomy.resolve_annotation_modifier_migration(
            self._modifier_migration,
            main_tags,
        )

    @property
    def has_unsaved_changes(self) -> bool:
        if self._clip_id is None:
            return False
        if self._annotation is None:
            return self._draft_dirty
        current = {
            "main_tags": self._selected_main_tags(),
            "sub_tags": self.subtags.selected_values(),
            "modifier_metadata": self._selected_modifier_metadata(
                self._selected_main_tags()
            ),
        }
        if self._saved_state is None:
            return bool(current["main_tags"] or current["sub_tags"])
        return current != self._saved_state

    def _mark_editor_edit(self, *_args) -> None:
        if self._restoring_editor:
            return
        self._draft_dirty = True
        self._update_save_enabled()

    def _update_save_enabled(self, *_args) -> None:
        main_codes = [
            code
            for code in (
                self.main_tag_1.currentData(),
                self.main_tag_2.currentData(),
            )
            if code
        ]
        self.save_button.setEnabled(
            self._clip_id is not None
            and self.has_unsaved_changes
            and bool(self.main_tag_1.currentData())
            and len(main_codes) <= 2
            and len(main_codes) == len(set(main_codes))
            and self.attributes_1.has_valid_selection()
            and self.attributes_2.has_valid_selection()
            and self.subtags.has_valid_cardinality()
        )

    def _save_annotation(self) -> None:
        if not self._clip_id or not self.has_unsaved_changes:
            return
        main_tags = self._selected_main_tags()
        modifier_metadata = self._selected_modifier_metadata(main_tags)
        self.saveRequested.emit(
            main_tags,
            self.subtags.selected_values(),
            modifier_metadata,
        )

    def _review_annotation(self) -> None:
        if self._annotation is not None and self._clip_id is not None:
            self.annotationReviewRequested.emit(
                self._annotation["id"], self.review_combo.currentText()
            )

    annotationReviewRequested = Signal(str, str)
