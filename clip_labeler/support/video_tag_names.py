"""Canonical Vid Tag filename parsing and serialization helpers."""

from __future__ import annotations

import json
from pathlib import Path


SCHEMA_VERSION = 1


def _tag_sets(tag_database=None):
    if tag_database is None:
        path = Path(__file__).resolve().parent / "resources" / "vid_tags.json"
        tag_database = json.loads(path.read_text(encoding="utf-8"))

    def flatten(value):
        if isinstance(value, dict):
            for child in value.values():
                yield from flatten(child)
        elif isinstance(value, list):
            for child in value:
                yield from flatten(child)
        elif isinstance(value, str):
            yield value

    return {
        "main": set(flatten(tag_database.get("main_tags", {})))
                | set(flatten(tag_database.get("clothing_based_main_tags", {}))),
        "sub": set(flatten(tag_database.get("clothing_tags", {})))
               | set(flatten(tag_database.get("corruption_level", {})))
               | set(flatten(tag_database.get("participants", {})))
               | set(flatten(tag_database.get("location_tags", {})))
               | set(flatten(tag_database.get("thirdparty_tags", {}))),
    }


def parse_video_tag_filename(filename, *, tag_database=None):
    """Parse the guide's `main,main-sub,sub.ext` syntax without splitting tags on hyphens."""
    stem = Path(str(filename or "")).name.rsplit(".", 1)[0]
    modifiers = {"not": False, "female": False, "lesbian": False, "orgasm": False}
    for prefix in ("not_", "female_", "lesbian_"):
        if stem.startswith(prefix):
            modifiers[prefix[:-1]] = True
            stem = stem[len(prefix):]
    main_text, separator, sub_text = stem.partition("-")
    main_tags = [tag for tag in main_text.split(",") if tag]
    sub_tags = [tag for tag in sub_text.split(",") if tag] if separator else []
    if main_tags and main_tags[-1].endswith("_orgasm"):
        main_tags[-1] = main_tags[-1][:-7]
        modifiers["orgasm"] = True
    only_suffix = bool(sub_tags) and all(tag.endswith("_only") for tag in sub_tags)
    if only_suffix:
        sub_tags = [tag[:-5] for tag in sub_tags]
    known = _tag_sets(tag_database)
    invalid_main = [tag for tag in main_tags if tag not in known["main"]]
    invalid_sub = [tag for tag in sub_tags if tag not in known["sub"]]
    if invalid_main or invalid_sub:
        raise ValueError(f"Unknown Vid tags: main={invalid_main}, subtags={invalid_sub}")
    modifiers["only_suffix"] = only_suffix
    return {"schema_version": SCHEMA_VERSION, "main_tags": main_tags,
            "sub_tags": sub_tags, "modifiers": modifiers}


def serialize_video_tag_filename(structure, extension="webm"):
    """Serialize an ordered structured tag set using comma and one main/subtag hyphen."""
    value = dict(structure or {})
    main_tags = list(value.get("main_tags", []))
    sub_tags = list(value.get("sub_tags", []))
    modifiers = dict(value.get("modifiers", {}))
    known = _tag_sets()
    invalid_main = [tag for tag in main_tags if tag not in known["main"]]
    invalid_sub = [tag for tag in sub_tags if tag not in known["sub"]]
    if invalid_main or invalid_sub:
        raise ValueError(f"Unknown Vid tags: main={invalid_main}, subtags={invalid_sub}")
    if modifiers.get("only_suffix"):
        sub_tags = [f"{tag}_only" for tag in sub_tags]
    if modifiers.get("orgasm") and main_tags:
        main_tags[-1] = f"{main_tags[-1]}_orgasm"
    main_text = ",".join(main_tags)
    sub_text = ",".join(sub_tags)
    stem = main_text + (f"-{sub_text}" if sub_text else "")
    if modifiers.get("not"):
        stem = "not_" + stem
    if modifiers.get("female"):
        stem = "female_" + stem
    if modifiers.get("lesbian"):
        stem = "lesbian_" + stem
    extension = str(extension).lstrip(".") or "webm"
    return f"{stem}.{extension}"
