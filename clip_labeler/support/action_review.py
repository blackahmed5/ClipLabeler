"""Local, media-free records for reviewing experimental action suggestions."""
from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from pathlib import Path

REVIEW_FORMAT = "girlpacker_action_reviews_v1"


def action_inference_mode(config):
    action = (config or {}).get("ai", {}).get("action", {})
    if action.get("crop_input_format_confirmed", False):
        return "verified"
    # Run available action_event crops by default, but keep the result explicitly
    # experimental until crop provenance and held-out accuracy are established.
    # An explicit false remains the user's performance/disable control.
    if action.get("experimental_inference_enabled", True):
        return "experimental_unvalidated"
    return "disabled"


def action_inference_enabled(config):
    return action_inference_mode(config) != "disabled"


def prediction_for_audit(audit, canonical_groups):
    """Pick the top supported group observation; never produce a final tag."""
    candidates = audit.get("aggregation", []) if isinstance(audit, dict) else []
    valid = [item for item in candidates if item.get("class_name") in set(canonical_groups)]
    return valid[0] if valid else None


def add_prediction_to_review(review, prediction, audit):
    """Add model evidence without modifying any human-confirmed values."""
    result = dict(review or {})
    old_prediction = result.get("predicted_group")
    if prediction:
        if old_prediction and old_prediction != prediction["class_name"] and result.get("group_decision") in (
                "accepted", "corrected", "rejected"):
            result["previous_prediction"] = old_prediction
            result["group_decision"] = "needs_review"
        result["predicted_group"] = prediction["class_name"]
        result["prediction_confidence"] = prediction.get("mean_confidence")
        result["inference_status"] = (audit or {}).get("action_inference_mode", "experimental_unvalidated")
    elif isinstance(audit, dict) and ("status" in audit or "action_inference_mode" in audit):
        result.pop("predicted_group", None)
        result.pop("prediction_confidence", None)
        result["inference_status"] = audit.get("action_inference_mode", audit.get("status", "no_prediction"))
    return result


def summarize_action_reviews(records):
    records = list((records or {}).values()) if isinstance(records, dict) else list(records or [])
    decisions = Counter(item.get("group_decision", "manual") for item in records)
    statuses = Counter(item.get("inference_status", "not_run") for item in records)
    return {
        "reviewed_clips": len(records),
        "accepted_suggestions": decisions.get("accepted", 0),
        "corrected_suggestions": decisions.get("corrected", 0),
        "rejected_suggestions": decisions.get("rejected", 0),
        "needs_review": decisions.get("needs_review", 0),
        "manual_group_reviews": decisions.get("manual", 0),
        "missing_predictions": sum(not item.get("predicted_group") for item in records),
        "manually_selected_final_tags": sum(bool(item.get("final_tag_manually_selected")) for item in records),
        "inference_statuses": dict(statuses),
        "interpretation": "Reviewer decisions are not ground-truth model accuracy.",
    }


def save_review_records(path, records):
    """Atomically save JSON review metadata without copying media."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("Refusing to replace an unrecognized action-review file.") from exc
        if not isinstance(existing, dict) or existing.get("format") != REVIEW_FORMAT:
            raise ValueError("Refusing to replace an existing file not owned by Girl Packer action review.")
    fd, temporary = tempfile.mkstemp(prefix=".action-review-", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"format": REVIEW_FORMAT, "records": records}, stream,
                      ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def load_review_records(path):
    try:
        with open(path, encoding="utf-8") as stream:
            payload = json.load(stream)
        if not isinstance(payload, dict) or payload.get("format") != REVIEW_FORMAT:
            raise ValueError("The action-review sidecar has an unknown format; it was not loaded.")
        records = payload.get("records")
        return records if isinstance(records, dict) else {}
    except FileNotFoundError:
        return {}


def export_reviewed_feedback(path, records):
    """Export only explicit human decisions as versioned JSONL, leaving source records untouched."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    reviewed = []
    values = records.values() if isinstance(records, dict) else records or []
    for record in values:
        if not isinstance(record, dict):
            continue
        decision = record.get("group_decision")
        rejected_tags = record.get("rejected_tag_suggestion_keys", [])
        if (decision not in ("accepted", "corrected", "rejected")
                and not record.get("final_tag_manually_selected") and not rejected_tags):
            continue
        reviewed.append({
            "schema_version": 1,
            "decision": decision or "final_tag_selected",
            "prediction": record.get("predicted_group"),
            "prediction_confidence": record.get("prediction_confidence"),
            "final_group": record.get("human_confirmed_group"),
            "final_tag": record.get("human_confirmed_final_tag"),
            "tag_suggestion_decision": record.get("tag_suggestion_decision"),
            "selected_tag_suggestion": record.get("selected_tag_suggestion"),
            "rejected_tag_suggestion_keys": rejected_tags,
            "decision_history": record.get("decision_history", []),
            "candidate_id": record.get("candidate_id"),
            "source_clip": record.get("source_clip"),
            "source_clip_identity": record.get("source_clip_identity"),
            "source_interval": record.get("source_interval"),
            "model_provenance": record.get("model_provenance"),
            "evidence": record.get("evidence", record.get("ranked_tag_suggestions", [])),
            "reviewed_at": record.get("reviewed_at"),
            "feedback_schema": "girlpacker_action_feedback_v1",
        })
    fd, temporary = tempfile.mkstemp(prefix=".action-feedback-", suffix=".tmp",
                                    dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            for record in reviewed:
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return {"exported_records": len(reviewed), "path": str(target)}

