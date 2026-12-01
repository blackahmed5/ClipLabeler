"""Owner-provided action group taxonomy for manual clip review.

This resource deliberately describes candidate tags, not model predictions.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .model_registry import ACTION_CLASSES

TAXONOMY_PATH = Path(__file__).resolve().parent / "resources" / "action_tag_taxonomy.json"
VID_TAGS_PATH = Path(__file__).resolve().parent / "resources" / "vid_tags.json"


def _flatten_tag_values(value):
    values = set()
    if isinstance(value, dict):
        for child in value.values():
            values.update(_flatten_tag_values(child))
    elif isinstance(value, list):
        for child in value:
            values.update(_flatten_tag_values(child))
    elif isinstance(value, str):
        values.add(value)
    return values


def load_action_taxonomy(path=TAXONOMY_PATH, vid_tags_path=VID_TAGS_PATH):
    """Load and validate taxonomy against canonical classes and actual Vid tags."""
    taxonomy = json.loads(Path(path).read_text(encoding="utf-8"))
    tag_db = json.loads(Path(vid_tags_path).read_text(encoding="utf-8"))
    groups = taxonomy.get("groups", [])
    classes = [group.get("model_class") for group in groups]
    errors = []
    if set(classes) != set(ACTION_CLASSES) or len(classes) != len(ACTION_CLASSES):
        errors.append("Taxonomy model classes do not exactly match the canonical action registry.")
    names = [group.get("display_name") for group in groups]
    if len(names) != len(set(names)):
        errors.append("Action taxonomy display names must be unique.")
    actual_tags = _flatten_tag_values(tag_db)
    seen = {}
    for group in groups:
        if not group.get("model_class") or not group.get("display_name"):
            errors.append("Each taxonomy group requires a model class and display name.")
        for candidate in group.get("candidates", []):
            tag = candidate.get("tag")
            if not isinstance(tag, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", tag):
                errors.append(f"Invalid final tag identifier: {tag!r}")
                continue
            seen.setdefault(tag, []).append(group.get("model_class"))
            candidate["database_status"] = "available" if tag in actual_tags else "unresolved_missing_from_vid_database"
            candidate["manual_selectable"] = tag in actual_tags
            candidate["fine_grained_automated_prediction_supported"] = False
    duplicates = {tag: group_ids for tag, group_ids in seen.items() if len(group_ids) > 1}
    unresolved_tags = sorted(tag for tag, owners in seen.items() if tag not in actual_tags)
    mapping_complete = not unresolved_tags and not duplicates
    taxonomy["validation"] = {
        "valid": not errors,
        "errors": errors,
        "unresolved_tags": unresolved_tags,
        "duplicate_mappings": duplicates,
        "mapping_complete": mapping_complete,
        "mapping_status": "complete" if mapping_complete else "partial",
        "canonical_class_order": list(ACTION_CLASSES),
        "source": taxonomy.get("source", "unknown"),
    }
    return taxonomy


def candidate_tags(taxonomy, model_class):
    """Return candidates for one chosen group; no candidate is preselected."""
    for group in taxonomy.get("groups", []):
        if group.get("model_class") == model_class:
            return list(group.get("candidates", []))
    return []

