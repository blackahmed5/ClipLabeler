"""Source-preserving taxonomy mappings and conservative metadata fusion."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .model_registry import ACTION_CLASSES, ASSET_CLASSES, YOLO_CLASSES


TAXONOMY_PATH = Path(__file__).resolve().parent / "resources" / "canonical_scene_taxonomy.json"
SOURCE_ROOT = Path(__file__).resolve().parent / "resources"


def _leaf_string_values(value: Any, path: str = ""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _leaf_string_values(child, f"{path}/{key}".strip("/"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _leaf_string_values(child, f"{path}/{index}".strip("/"))
    elif isinstance(value, str):
        yield path, value


def current_source_tag_inventory() -> set[tuple[str, str, str]]:
    """Read the current canonical tag values and paths that require dispositions."""
    files = {
        "vid": ["vid_tags.json"],
        "shoot": ["database/shoots_tags.json"],
        "asset_ui": ["database/asset_tags/bodyparts.json", "database/asset_tags/clothing.json",
                     "database/asset_tags/fullbody.json", "database/asset_tags/fullbody_compositions.json",
                     "database/asset_tags/clothing_modifiers.json"],
    }
    inventory: set[tuple[str, str, str]] = set()
    for source, filenames in files.items():
        for filename in filenames:
            payload = json.loads((SOURCE_ROOT / filename).read_text(encoding="utf-8-sig"))
            inventory.update((source, path, tag) for path, tag in _leaf_string_values(payload))

    action_taxonomy = json.loads((SOURCE_ROOT / "database/action_tag_taxonomy.json").read_text(encoding="utf-8-sig"))
    source_tags = {tag for source, _, tag in inventory if source in ("vid", "shoot")}
    candidate_groups: dict[str, list[str]] = {}
    for group in action_taxonomy.get("groups", []):
        for candidate in group.get("candidates", []):
            tag = candidate.get("tag")
            if isinstance(tag, str):
                candidate_groups.setdefault(tag, []).append(group.get("model_class", "unknown"))
    inventory.update(("action_review", f"groups/{','.join(dict.fromkeys(groups))}/candidates", tag)
                     for tag, groups in candidate_groups.items() if tag not in source_tags)

    definitions = json.loads((SOURCE_ROOT / "database/clothing_definitions.json").read_text(encoding="utf-8-sig"))
    for path, tag in _leaf_string_values(definitions):
        if any(f"/{field}/" in f"/{path}/" for field in ("clothing_tags", "covered_parts", "blocked_layers")):
            inventory.add(("clothing_definition", path, tag))
    return inventory


def current_action_candidate_catalog() -> list[dict[str, Any]]:
    payload = json.loads((SOURCE_ROOT / "database/action_tag_taxonomy.json").read_text(encoding="utf-8-sig"))
    result = []
    for group in payload.get("groups", []):
        for candidate in group.get("candidates", []):
            item = {
                "model_class": group.get("model_class"),
                "tag": candidate.get("tag"),
                "label": candidate.get("label"),
                "subgroup": candidate.get("subgroup"),
                "fine_grained_automated_prediction_supported": False,
            }
            if candidate.get("mapping_status"):
                item["mapping_status"] = candidate["mapping_status"]
            result.append(item)
    return result


def validate_source_inventory(taxonomy: dict[str, Any] | None = None) -> dict[str, list[tuple[str, str, str]]]:
    taxonomy = taxonomy or load_taxonomy()
    declared = {(item["source"], item["path"], item["tag"]) for item in taxonomy["source_tag_inventory"]}
    current = current_source_tag_inventory()
    return {"missing": sorted(current - declared), "stale": sorted(declared - current)}


def load_taxonomy(path: str | Path = TAXONOMY_PATH) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_taxonomy(payload)
    return payload


def validate_taxonomy(payload: dict[str, Any]) -> None:
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported canonical taxonomy schema")
    if not isinstance(payload.get("concepts"), dict):
        raise ValueError("Taxonomy concepts must be an object")
    dimensions = payload.get("dimensions")
    if not isinstance(dimensions, list) or len(dimensions) != len(set(dimensions)):
        raise ValueError("Taxonomy dimensions must be a unique list")
    for concept_id, entry in payload["concepts"].items():
        if not isinstance(entry, dict) or entry.get("dimension") not in dimensions:
            raise ValueError(f"Concept {concept_id!r} has an unknown dimension")
    mapping = payload.get("model_mappings")
    if not isinstance(mapping, dict):
        raise ValueError("Taxonomy model_mappings must be an object")
    expected = {"yolo": set(YOLO_CLASSES.values()),
                "asset": set(ASSET_CLASSES), "action": set(ACTION_CLASSES)}
    for source, labels in expected.items():
        observed = mapping.get(source)
        if not isinstance(observed, dict) or set(observed) != labels:
            raise ValueError(f"{source} taxonomy mapping does not cover its exact model labels")
        for label, entry in observed.items():
            if not isinstance(entry, dict) or entry.get("concept_id") not in payload["concepts"]:
                raise ValueError(f"{source} label {label!r} has no known concept")
    inventory = payload.get("source_tag_inventory")
    if not isinstance(inventory, list):
        raise ValueError("source_tag_inventory must be a list")
    keys = [(item.get("source"), item.get("path"), item.get("tag"))
            for item in inventory if isinstance(item, dict)]
    if len(keys) != len(inventory) or len(keys) != len(set(keys)):
        raise ValueError("Source tag inventory entries must be objects with unique source/path/tag keys")
    valid_dispositions = {"mapped", "ambiguous_requires_review", "preserved_source_specific",
                          "not_visually_inferable", "unsupported_by_current_models"}
    for item in inventory:
        if item.get("disposition") not in valid_dispositions:
            raise ValueError(f"Invalid disposition for {item.get('source')}:{item.get('tag')}")
        if not isinstance(item.get("canonical_concepts"), list):
            raise ValueError("Each source tag requires a canonical_concepts list")
        if any(concept not in payload["concepts"] for concept in item["canonical_concepts"]):
            raise ValueError(f"Source tag references an undefined concept: {item.get('tag')}")


def map_model_label(source: str, label: str, taxonomy: dict[str, Any] | None = None) -> dict[str, Any]:
    taxonomy = taxonomy or load_taxonomy()
    entry = taxonomy.get("model_mappings", {}).get(source, {}).get(label)
    if entry is None:
        return {"source": source, "raw_label": label, "concept_id": None,
                "status": "unknown_label", "canonical_label": None}
    return {"source": source, "raw_label": label, **entry}


def map_original_tag(source: str, tag: str, *, path: str | None = None,
                     taxonomy: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a source-aware disposition; never rewrite the stored tag string."""
    taxonomy = taxonomy or load_taxonomy()
    matches = [item for item in taxonomy["source_tag_inventory"]
               if item["source"] == source and item["tag"] == tag
               and (path is None or item["path"] == path)]
    if not matches:
        return {"source": source, "tag": tag, "path": path,
                "disposition": "unresolved_source_tag", "canonical_concepts": []}
    return {"source": source, "tag": tag, "matches": [dict(item) for item in matches],
            "disposition": matches[0]["disposition"] if len(matches) == 1 else "multiple_source_contexts"}


def _validate_observation(item: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError("Evidence entries must be objects")
    source = item.get("source")
    dimension = item.get("dimension")
    label = item.get("label")
    if not isinstance(source, str) or not source or not isinstance(dimension, str) or not dimension:
        raise ValueError("Evidence requires non-empty source and dimension strings")
    if not isinstance(label, str) or not label:
        raise ValueError("Evidence requires a non-empty label")
    result = dict(item)
    confidence = result.get("confidence")
    if confidence is not None:
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("Evidence confidence must be a finite number in [0, 1]")
        confidence = float(confidence)
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Evidence confidence must be a finite number in [0, 1]")
        result["confidence"] = confidence
    timestamp = result.get("timestamp_seconds")
    if timestamp is not None and (isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
                                  or not math.isfinite(float(timestamp)) or timestamp < 0):
        raise ValueError("timestamp_seconds must be a finite non-negative number")
    frame = result.get("frame_index")
    if frame is not None and (isinstance(frame, bool) or not isinstance(frame, int) or frame < 0):
        raise ValueError("frame_index must be a non-negative integer")
    region = result.get("region")
    if region is not None:
        if not isinstance(region, (list, tuple)) or len(region) != 4:
            raise ValueError("region must be an xyxy sequence of four finite coordinates")
        coords = [float(value) for value in region]
        if not all(math.isfinite(value) for value in coords) or coords[2] <= coords[0] or coords[3] <= coords[1]:
            raise ValueError("region must have finite coordinates with positive width and height")
        result["region"] = coords
    return result


def fuse_evidence(evidence: list[dict[str, Any]], original_tags: list[dict[str, Any]] | None = None,
                  taxonomy: dict[str, Any] | None = None) -> dict[str, Any]:
    """Preserve observations and surface dimension conflicts without ranking or merging them."""
    taxonomy = taxonomy or load_taxonomy()
    if not isinstance(evidence, list) or (original_tags is not None and not isinstance(original_tags, list)):
        raise ValueError("evidence and original_tags must be lists")
    observations = [_validate_observation(item) for item in evidence]
    allowed_dimensions = set(taxonomy.get("dimensions", []))
    for item in observations:
        if item["dimension"] not in allowed_dimensions:
            raise ValueError(f"Unknown taxonomy dimension: {item['dimension']}")
        concept_id = item.get("concept_id")
        if concept_id is not None and concept_id not in taxonomy["concepts"]:
            raise ValueError(f"Unknown concept_id: {concept_id}")
        if concept_id:
            expected_dimension = taxonomy["concepts"][concept_id]["dimension"]
            if expected_dimension != item["dimension"]:
                raise ValueError(f"Concept {concept_id} belongs to {expected_dimension}, not {item['dimension']}")
    preserved_tags = []
    for item in original_tags or []:
        if not isinstance(item, dict) or not isinstance(item.get("source"), str) or not isinstance(item.get("tag"), str):
            raise ValueError("Original tags require source and tag strings")
        # Source tag strings remain byte-for-byte intact; taxonomy disposition is advisory metadata.
        source_tag = dict(item)
        source_tag["taxonomy_disposition"] = map_original_tag(
            item["source"], item["tag"], path=item.get("path"), taxonomy=taxonomy)
        preserved_tags.append(source_tag)
    by_dimension: dict[str, list[dict[str, Any]]] = {}
    for item in observations:
        by_dimension.setdefault(item["dimension"], []).append(item)
    dimensions = {}
    for dimension, items in by_dimension.items():
        labels = list(dict.fromkeys(item["label"] for item in items))
        semantic_keys = list(dict.fromkeys(item.get("concept_id") or f"raw:{item['label']}" for item in items))
        multiple_concepts = len(semantic_keys) > 1
        dimensions[dimension] = {
            # Dimensions such as visual_state contain independent facets (regions,
            # garments, exposure and appearance). Without explicit exclusivity rules,
            # multiple concepts are not necessarily contradictory.
            "status": "multiple_concepts_requires_review" if multiple_concepts else "observed",
            "review_reason": ("Multiple concepts are present; compatibility is unspecified and no concept was removed."
                              if multiple_concepts else None),
            "labels": labels,
            "concept_ids": list(dict.fromkeys(item["concept_id"] for item in items if item.get("concept_id"))),
            "evidence_indices": [i for i, item in enumerate(observations) if item["dimension"] == dimension],
        }
    return {
        "evidence": observations,
        "original_tags": preserved_tags,
        "dimensions": dimensions,
        "unknown_dimensions": [dimension for dimension in taxonomy.get("dimensions", [])
                               if dimension not in dimensions],
        "confidence_policy": "Preserved per observation; correlated model outputs are not combined.",
        "confirmation_policy": "Model evidence never replaces or confirms an original or human-confirmed game tag.",
    }
