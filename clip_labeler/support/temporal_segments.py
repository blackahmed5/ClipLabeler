"""Deterministic temporal grouping for reviewable YOLO action-event proposals."""

from __future__ import annotations

import hashlib
import math


MAX_AUTOMATIC_PROPOSAL_SECONDS = 40.0
# Stream-copy muxing can extend an otherwise exact boundary by a few frames
# (and audio packet duration). Keep generated proposals below the hard output
# limit so valid AI candidates do not fail after encoding.
AUTOMATIC_PROPOSAL_TARGET_SECONDS = 39.0


def automatic_split_output_within_limit(duration_seconds):
    try:
        duration = float(duration_seconds)
    except (TypeError, ValueError):
        return False
    return math.isfinite(duration) and 0 < duration <= MAX_AUTOMATIC_PROPOSAL_SECONDS


def _proposal_id(start, end, observations):
    identity = {
        "start_ms": round(float(start) * 1000),
        "end_ms": round(float(end) * 1000),
        "evidence": sorted(str(item.get("detection_id") or item.get("frame_index") or "")
                            for item in observations),
    }
    return hashlib.sha256(repr(identity).encode("utf-8")).hexdigest()[:24]


def _bounded_proposals(candidate, maximum_seconds):
    """Decompose long spans contiguously; retain evidence and mark boundaries for review."""
    start, end = float(candidate["start"]), float(candidate["end"])
    parent_id = _proposal_id(start, end, candidate["supporting_observations"])
    if end - start <= maximum_seconds:
        return [{**candidate, "candidate_id": parent_id}]
    result = []
    cursor = start
    index = 1
    while cursor < end:
        boundary = min(end, cursor + maximum_seconds)
        observations = [item for item in candidate["supporting_observations"]
                       if cursor <= item["timestamp_seconds"] < boundary
                       or (boundary == end and item["timestamp_seconds"] == end)]
        child_id = _proposal_id(cursor, boundary, observations)
        result.append({
            **candidate,
            "start": round(cursor, 3), "end": round(boundary, 3),
            "duration": round(boundary - cursor, 3),
            "candidate_id": child_id,
            "parent_candidate_id": parent_id,
            "parent_source_interval": {"start_seconds": round(start, 3),
                                       "end_seconds": round(end, 3)},
            "child_index": index,
            "child_count": int((end - start + maximum_seconds - 1e-9) // maximum_seconds),
            "supporting_observations": observations,
            "supporting_frames": len({item["frame_index"] for item in observations}),
            "locations": [item for item in candidate.get("locations", [])
                          if cursor <= item["timestamp_seconds"] <= boundary],
            "status": "ai_suggestion_unclassified_review_boundary",
            "boundary_reason": (
                "Long evidence span was decomposed at the deterministic maximum-duration boundary; "
                "semantic boundary is ambiguous and requires human review."
            ),
            "uncertainty": candidate["uncertainty"] + " Long-span decomposition boundary requires review.",
        })
        cursor = boundary
        index += 1
    count = len(result)
    for item in result:
        item["child_count"] = count
    return result


def group_action_regions(frames, duration_seconds, *, sample_interval=4.0,
                         max_gap_seconds=8.0, minimum_support=2,
                        maximum_proposal_seconds=AUTOMATIC_PROPOSAL_TARGET_SECONDS):
    """Group nearby action_event observations into unclassified clip proposals.

    Boundaries extend half a coarse sampling interval around first/last evidence.
    This is a review heuristic, not a frame-accurate action classifier.
    """
    duration = max(0.0, float(duration_seconds or 0))
    interval = max(0.1, float(sample_interval))
    try:
        maximum = float(maximum_proposal_seconds)
    except (TypeError, ValueError):
        maximum = AUTOMATIC_PROPOSAL_TARGET_SECONDS
    if not math.isfinite(maximum) or maximum <= 0:
        maximum = AUTOMATIC_PROPOSAL_TARGET_SECONDS
    # The target is a generation policy, separate from the hard post-encode
    # cap. Never let an explicit caller override reintroduce exact-cap cuts.
    maximum = min(maximum, AUTOMATIC_PROPOSAL_TARGET_SECONDS)
    observations = []
    locations = []
    for frame in frames or []:
        timestamp = frame.get("timestamp_seconds")
        if not isinstance(timestamp, (int, float)):
            continue
        for detection in frame.get("detections", []):
            item = {"timestamp_seconds": float(timestamp),
                    "bbox": detection.get("bbox"),
                    "confidence": detection.get("confidence"),
                    "class_name": detection.get("label"),
                    "class_id": detection.get("class_id"),
                    "frame_index": frame.get("frame_index"),
                    "source_path": detection.get("source_path"),
                    "source_identity": detection.get("source_identity") or frame.get("source_identity"),
                    "source_image_metadata": detection.get("source_image_metadata") or frame.get("source_image_metadata"),
                    "detection_id": detection.get("detection_id"),
                    "canonical_evidence": detection.get("canonical_evidence"),
                    "model_provenance": detection.get("model_provenance")}
            if detection.get("label") == "action_event":
                observations.append(item)
            elif str(detection.get("label", "")).startswith("location_"):
                locations.append(item)
    observations.sort(key=lambda item: item["timestamp_seconds"])
    clusters = []
    for observation in observations:
        if not clusters or observation["timestamp_seconds"] - clusters[-1][-1]["timestamp_seconds"] > max_gap_seconds:
            clusters.append([observation])
        else:
            clusters[-1].append(observation)
    candidates = []
    for cluster in clusters:
        if len({item["frame_index"] for item in cluster}) < int(minimum_support):
            continue
        first = cluster[0]["timestamp_seconds"]
        last = cluster[-1]["timestamp_seconds"]
        start = max(0.0, first - interval / 2)
        end = min(duration, last + interval / 2)
        if end <= start:
            continue
        conf = [float(item["confidence"]) for item in cluster
                if isinstance(item.get("confidence"), (int, float))]
        candidate = {
            "start": round(start, 3), "end": round(end, 3),
            "duration": round(end - start, 3),
            "label": "Unclassified action",
            "status": "ai_suggestion_unclassified",
            "supporting_observations": cluster,
            "supporting_frames": len({item["frame_index"] for item in cluster}),
            "mean_yolo_confidence": sum(conf) / len(conf) if conf else None,
            "uncertainty": "Coarse sampling and YOLO action-event evidence only; review boundaries and label.",
            "boundary_reason": "Repeated action_event detections across nearby sampled frames.",
            "locations": [item for item in locations
                          if start <= item["timestamp_seconds"] <= end],
            "approved": False,
        }
        candidates.extend(_bounded_proposals(candidate, maximum))
    return candidates
