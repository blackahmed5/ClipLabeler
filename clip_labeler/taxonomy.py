from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


TAXONOMY_PATH = Path(__file__).resolve().parent / "taxonomy" / "taxonomy_v2.json"
MAIN_TAG_ATTRIBUTES = ("orgasm", "female_", "lesbian_")
LEGACY_MAIN_MODIFIERS = ("not_",)
LEGACY_ONLY_SUFFIX = "_only"
MAIN_TAG_MODIFIERS = ("not", "only", "ignore")
CLOTHING_ACTIONS = ("remove_", "strip_", "tear_")
MODIFIER_MIGRATION_VERSION = 1
_TAG_CODE = re.compile(r"^[A-Za-z0-9_]+$")


@dataclass
class MainTagInstance:
    code: str
    attributes: List[str] = field(default_factory=list)
    resolved: bool = True
    raw_token: Optional[str] = None
    modifier: Optional[str] = None


@dataclass
class SubTagInstance:
    code: str
    only: bool = False
    resolved: bool = True
    raw_token: Optional[str] = None


@dataclass
class FinalTagRecord:
    main_tags: List[MainTagInstance]
    sub_tags: List[SubTagInstance]
    raw: str = ""
    provenance: str = "manual"
    review_reasons: List[str] = field(default_factory=list)

    @property
    def requires_review(self) -> bool:
        return bool(self.review_reasons) or any(
            not tag.resolved for tag in [*self.main_tags, *self.sub_tags]
        )


class TaxonomyEngine:
    """Loads a versioned taxonomy and validates structured clip labels."""

    def __init__(self, taxonomy_path: str | Path | None = None,
                 definitions: Optional[Dict[str, Any]] = None):
        self.taxonomy_path = Path(taxonomy_path) if taxonomy_path else TAXONOMY_PATH
        if definitions is None:
            definitions = json.loads(self.taxonomy_path.read_text(encoding="utf-8"))
        self.definitions = definitions
        self.taxonomy_id = str(definitions["taxonomy_id"])
        self.taxonomy_version = int(definitions["taxonomy_version"])
        self.schema_version = str(definitions["schema_version"])
        self.main_definitions = {
            entry["code"]: entry for entry in definitions["main_tags"]
        }
        self.sub_definitions = {
            entry["code"]: entry for entry in definitions["general_sub_tags"]
        }
        self.attribute_definitions = {
            entry["code"]: entry for entry in definitions["main_tag_attributes"]
        }
        self.legacy_ignore_sub_tag_codes = {
            entry["code"]
            for entry in definitions["general_sub_tags"]
            if entry.get("group") == "Ignore Tags"
        }
        self.sub_group_rules = definitions.get("sub_tag_group_rules", {})
        self.clothing_items = {
            entry["code"]: entry for entry in definitions["clothing_items"]
            if entry.get("status") == "enabled" and not entry.get("deprecated", False)
        }
        self._validate_taxonomy_document()

    def _validate_taxonomy_document(self) -> None:
        for namespace, entries in (
            ("Main Tag", self.main_definitions),
            ("General Sub Tag", self.sub_definitions),
            ("Main Tag attribute", self.attribute_definitions),
            ("Clothing item", self.clothing_items),
        ):
            for code, definition in entries.items():
                if not isinstance(code, str) or not _TAG_CODE.fullmatch(code):
                    raise ValueError(f"Invalid {namespace} code: {code!r}")
                if not definition.get("id") or not definition.get("display_name"):
                    raise ValueError(f"{namespace} {code!r} requires a stable ID and display name.")
            ids = [definition["id"] for definition in entries.values()]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate stable ID in {namespace} taxonomy.")
        if len(self.main_definitions) != len(self.definitions["main_tags"]):
            raise ValueError("Duplicate Main Tag code in taxonomy.")
        if len(self.sub_definitions) != len(self.definitions["general_sub_tags"]):
            raise ValueError("Duplicate General Sub Tag code in taxonomy.")
        if len(self.attribute_definitions) != len(self.definitions["main_tag_attributes"]):
            raise ValueError("Duplicate Main Tag attribute code in taxonomy.")

    def taxonomy_snapshot(self) -> Dict[str, Any]:
        return json.loads(json.dumps(self.definitions))

    def migrate_annotation_modifiers(
        self,
        main_tags: Sequence[Dict[str, Any]],
        sub_tags: Sequence[Dict[str, Any]],
        *,
        existing_metadata: Optional[Dict[str, Any]] = None,
        source_annotation: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return a non-destructive, idempotent view of legacy modifier values."""
        metadata = dict(existing_metadata or {})
        normalized_mains = [dict(tag) for tag in main_tags]
        normalized_subs = [dict(tag) for tag in sub_tags]

        if metadata.get("migration_version") == MODIFIER_MIGRATION_VERSION:
            return {
                "main_tags": normalized_mains,
                "sub_tags": normalized_subs,
                "metadata": metadata,
            }

        main_codes = [str(tag.get("code", "")) for tag in normalized_mains]
        evidence: List[Dict[str, Any]] = []

        def append_evidence(
            modifier: str,
            source: str,
            source_index: int,
            original_value: Dict[str, Any],
            explicit_target: Optional[str],
            has_explicit_target: bool,
        ) -> None:
            target = explicit_target
            if not has_explicit_target and len(main_codes) == 1:
                target = main_codes[0]
            evidence.append({
                "evidence_id": f"legacy-modifier-{len(evidence) + 1}",
                "modifier": modifier,
                "source": source,
                "source_index": source_index,
                "original_value": original_value,
                "target_main_tag_code": target if target in main_codes else None,
                "status": "targeted" if target in main_codes else "unresolved",
            })

        for index, tag in enumerate(normalized_mains):
            attributes = tag.get("attributes", [])
            if not isinstance(attributes, list):
                raise ValueError("Main Tag attributes must be a list.")
            if "not_" in attributes:
                append_evidence(
                    "not",
                    "main_tags_json.attributes",
                    index,
                    {"code": tag.get("code"), "attribute": "not_"},
                    str(tag.get("code", "")),
                    True,
                )
                tag["attributes"] = [
                    attribute for attribute in attributes if attribute != "not_"
                ]
            modifier = tag.get("modifier")
            if modifier is not None and modifier not in MAIN_TAG_MODIFIERS:
                raise ValueError(f"Unknown Main Tag modifier: {modifier!r}")

        for index, tag in enumerate(normalized_subs):
            code = str(tag.get("code", ""))
            if code in self.legacy_ignore_sub_tag_codes:
                append_evidence(
                    "ignore",
                    "sub_tags_json",
                    index,
                    tag,
                    None,
                    False,
                )
            if bool(tag.get("only", False)):
                append_evidence(
                    "only",
                    "sub_tags_json",
                    index,
                    tag,
                    None,
                    False,
                )

        conflicts = []
        for tag in normalized_mains:
            code = str(tag.get("code", ""))
            related = [
                item for item in evidence
                if item["target_main_tag_code"] == code
            ]
            modifiers = sorted({item["modifier"] for item in related})
            current_modifier = tag.get("modifier")
            conflicting_modifiers = set(modifiers)
            if current_modifier:
                conflicting_modifiers.add(current_modifier)
            if len(conflicting_modifiers) > 1:
                for item in related:
                    item["status"] = "conflict"
                conflicts.append({
                    "main_tag_code": code,
                    "modifiers": sorted(conflicting_modifiers),
                    "evidence_ids": [item["evidence_id"] for item in related],
                })
                tag.pop("modifier", None)
            elif current_modifier is not None:
                tag["modifier"] = current_modifier
            elif modifiers:
                tag["modifier"] = modifiers[0]

        normalized_subs = [
            {
                **tag,
                **({"only": False} if bool(tag.get("only", False)) else {}),
            }
            for tag in normalized_subs
            if str(tag.get("code", "")) not in self.legacy_ignore_sub_tag_codes
        ]
        unresolved = [
            item["evidence_id"] for item in evidence
            if item["status"] == "unresolved"
        ]
        source = {
            key: source_annotation[key]
            for key in (
                "id", "revision", "origin", "provenance", "created_by",
                "source_suggestion_id", "raw_legacy_value",
            )
            if source_annotation and source_annotation.get(key) is not None
        }
        migrated_metadata = {
            "migration_version": MODIFIER_MIGRATION_VERSION,
            "source_annotation": source,
            "evidence": evidence,
            "unresolved_evidence_ids": unresolved,
            "conflicts": conflicts,
            "status": (
                "conflict" if conflicts
                else "unresolved" if unresolved
                else "migrated" if evidence
                else "none"
            ),
            "suggested_modifiers": {
                str(tag.get("code", "")): tag.get("modifier")
                for tag in normalized_mains
            },
            "resolutions": [],
        }
        return {
            "main_tags": normalized_mains,
            "sub_tags": normalized_subs,
            "metadata": migrated_metadata,
        }

    def resolve_annotation_modifier_migration(
        self,
        migration: Dict[str, Any],
        main_tags: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Record explicit editor choices without removing the imported evidence."""
        metadata = json.loads(json.dumps(migration.get("metadata", {})))
        if metadata.get("migration_version") != MODIFIER_MIGRATION_VERSION:
            return metadata

        active = {
            str(tag.get("code", "")): tag.get("modifier")
            for tag in main_tags
        }
        suggested = metadata.get("suggested_modifiers", {})
        evidence = metadata.get("evidence", [])
        resolutions = list(metadata.get("resolutions", []))

        for code, old_modifier in suggested.items():
            selected = active.get(code)
            if selected == old_modifier:
                continue
            for item in evidence:
                if (
                    item.get("target_main_tag_code") == code
                    and item.get("status") in {"targeted", "conflict"}
                ):
                    item["status"] = "reviewed_by_user"
                    item["selected_modifier"] = selected
                    resolutions.append({
                        "evidence_id": item["evidence_id"],
                        "main_tag_code": code,
                        "selected_modifier": selected,
                        "resolution": "user_selection",
                    })

        unresolved_modifiers = {
            item["modifier"] for item in evidence
            if item.get("status") == "unresolved"
        }
        for modifier in unresolved_modifiers:
            matching = [
                code for code, selected in active.items()
                if selected == modifier
            ]
            if len(matching) != 1:
                continue
            target = matching[0]
            for item in evidence:
                if (
                    item.get("status") == "unresolved"
                    and item["modifier"] == modifier
                ):
                    item["target_main_tag_code"] = target
                    item["status"] = "reviewed_by_user"
                    item["selected_modifier"] = modifier
                    resolutions.append({
                        "evidence_id": item["evidence_id"],
                        "main_tag_code": target,
                        "selected_modifier": modifier,
                        "resolution": "user_selection",
                    })

        conflicts = {}
        for item in evidence:
            if item.get("status") == "conflict":
                code = item.get("target_main_tag_code")
                conflicts.setdefault(code, []).append(item)
        metadata["conflicts"] = [
            {
                "main_tag_code": code,
                "modifiers": sorted({item["modifier"] for item in values}),
                "evidence_ids": [item["evidence_id"] for item in values],
            }
            for code, values in conflicts.items()
        ]
        metadata["unresolved_evidence_ids"] = [
            item["evidence_id"] for item in evidence
            if item.get("status") == "unresolved"
        ]
        metadata["resolutions"] = resolutions
        metadata["status"] = (
            "conflict" if metadata["conflicts"]
            else "unresolved" if metadata["unresolved_evidence_ids"]
            else "migrated" if evidence
            else "none"
        )
        return metadata

    def generate_clothing_main_tags(self, items: Optional[Iterable[str]] = None) -> List[str]:
        selected_items = self.clothing_items.keys() if items is None else items
        generated = []
        for item in selected_items:
            code = str(item).strip().lower().replace(" ", "_")
            if code not in self.clothing_items:
                raise ValueError(f"Unknown or disabled Clothing Item: {item!r}")
            generated.extend(f"{action}{code}" for action in CLOTHING_ACTIONS)
        return generated

    def add_clothing_item(self, item_id: str, code: str, display_name: str,
                          description: str = "") -> List[str]:
        normalized = code.strip().lower()
        if not item_id.strip() or not display_name.strip():
            raise ValueError("Clothing Item requires a stable ID and display name.")
        if not _TAG_CODE.fullmatch(normalized):
            raise ValueError(f"Invalid Clothing Item code: {code!r}")
        if normalized in self.clothing_items:
            raise ValueError(f"Clothing Item already exists: {normalized}")
        item = {
            "id": item_id.strip(),
            "code": normalized,
            "display_name": display_name.strip(),
            "description": description,
            "status": "enabled",
            "deprecated": False,
        }
        self.definitions["clothing_items"].append(item)
        self.clothing_items[normalized] = item
        return [f"{action}{normalized}" for action in CLOTHING_ACTIONS]

    def is_main_tag(self, code: str) -> bool:
        definition = self.main_definitions.get(code)
        if definition is not None:
            return definition.get("status") == "active"
        prefix, separator, item = code.partition("_")
        return bool(separator and f"{prefix}_" in CLOTHING_ACTIONS and item in self.clothing_items)

    def is_sub_tag(self, code: str) -> bool:
        return code in self.sub_definitions

    def parse_final_tag(self, tag_string: str, *, provenance: str = "legacy_import",
                        preserve_unknown: bool = True) -> FinalTagRecord:
        if not isinstance(tag_string, str) or not tag_string.strip():
            raise ValueError("Final Tag string is required.")
        raw = tag_string.strip()
        if raw.count("-") > 1:
            raise ValueError("Final Tag contains more than one Main/Sub section separator.")
        main_section, separator, sub_section = raw.partition("-")
        if not main_section:
            raise ValueError("At least one Main Tag is required.")

        main_tokens = main_section.split(",")
        if any(not token for token in main_tokens):
            raise ValueError("Main Tag list contains an empty entry.")
        if len(main_tokens) > 2:
            raise ValueError("A Clip may have at most two Main Tags.")

        review_reasons: List[str] = []
        main_tags = [
            self._parse_main_tag(token, preserve_unknown, review_reasons)
            for token in main_tokens
        ]
        sub_tags: List[SubTagInstance] = []
        if separator:
            if not sub_section:
                raise ValueError("A Sub Tag separator must be followed by at least one Sub Tag.")
            for raw_token in sub_section.split(","):
                if not raw_token:
                    raise ValueError("General Sub Tag list contains an empty entry.")
                code = raw_token
                only = code.endswith(LEGACY_ONLY_SUFFIX)
                if only:
                    code = code[:-len(LEGACY_ONLY_SUFFIX)]
                resolved = self.is_sub_tag(code)
                if not resolved and not preserve_unknown:
                    raise ValueError(f"Unknown General Sub Tag: {code!r}")
                if not resolved:
                    review_reasons.append(f"Unknown legacy General Sub Tag: {code}")
                sub_tags.append(
                    SubTagInstance(code=code, only=only, resolved=resolved, raw_token=raw_token)
                )
            self._check_sub_tag_cardinality(sub_tags)
        return FinalTagRecord(
            main_tags=main_tags,
            sub_tags=sub_tags,
            raw=raw,
            provenance=provenance,
            review_reasons=review_reasons,
        )

    def _parse_main_tag(self, raw_token: str, preserve_unknown: bool,
                        review_reasons: List[str]) -> MainTagInstance:
        code = raw_token
        attributes: List[str] = []
        modifier: Optional[str] = None
        for prefix, attribute in (
            ("not_", "not_"),
            ("lesbian_", "lesbian_"),
            ("female_", "female_"),
        ):
            if code.startswith(prefix):
                if attribute == "not_":
                    modifier = "not"
                else:
                    attributes.append(attribute)
                code = code[len(prefix):]

        if code.endswith("_orgasm"):
            attributes.append("orgasm")
            code = code[:-len("_orgasm")]

        resolved = self.is_main_tag(code)
        if not resolved and not preserve_unknown:
            raise ValueError(f"Unknown Main Tag: {code!r}")
        if not resolved:
            review_reasons.append(f"Unknown legacy Main Tag: {code}")
        return MainTagInstance(
            code=code,
            attributes=attributes,
            resolved=resolved,
            raw_token=raw_token,
            modifier=modifier,
        )

    def serialize_final_tag(self, record: FinalTagRecord, *, allow_unresolved: bool = True) -> str:
        if not record.main_tags:
            raise ValueError("At least one Main Tag is required.")
        if len(record.main_tags) > 2:
            raise ValueError("A Clip may have at most two Main Tags.")
        mains = [
            self._serialize_main_tag(tag, allow_unresolved=allow_unresolved)
            for tag in record.main_tags
        ]
        subs = [
            self._serialize_sub_tag(tag, allow_unresolved=allow_unresolved)
            for tag in record.sub_tags
        ]
        main_section = ",".join(mains)
        return f"{main_section}-{','.join(subs)}" if subs else main_section

    def _serialize_main_tag(self, tag: MainTagInstance, *, allow_unresolved: bool) -> str:
        if not tag.resolved:
            if not allow_unresolved:
                raise ValueError(f"Unresolved Main Tag requires review: {tag.code}")
            return tag.raw_token or tag.code
        if not self.is_main_tag(tag.code):
            raise ValueError(f"Unknown Main Tag: {tag.code!r}")
        if tag.modifier not in (None, *MAIN_TAG_MODIFIERS):
            raise ValueError(f"Unknown Main Tag modifier: {tag.modifier!r}")
        if tag.modifier in {"only", "ignore"}:
            raise ValueError(
                f"The legacy Final Tag syntax cannot serialize the {tag.modifier!r} "
                "Main Tag modifier."
            )
        allowed_attributes = {"orgasm", "female_", "lesbian_"}
        invalid = set(tag.attributes) - allowed_attributes
        if invalid:
            raise ValueError(f"Unknown Main Tag attributes: {sorted(invalid)}")
        if {"female_", "lesbian_"} <= set(tag.attributes):
            raise ValueError(
                "Main Tag attributes cannot combine 'female_' and 'lesbian_'."
            )
        prefix = ""
        if tag.modifier == "not":
            prefix += "not_"
        prefix += "".join(
            marker for marker in ("lesbian_", "female_")
            if marker in tag.attributes
        )
        suffix = "_orgasm" if "orgasm" in tag.attributes else ""
        return f"{prefix}{tag.code}{suffix}"

    def _serialize_sub_tag(self, tag: SubTagInstance, *, allow_unresolved: bool) -> str:
        if not tag.resolved:
            if not allow_unresolved:
                raise ValueError(f"Unresolved General Sub Tag requires review: {tag.code}")
            return tag.raw_token or (tag.code + (LEGACY_ONLY_SUFFIX if tag.only else ""))
        if not self.is_sub_tag(tag.code):
            raise ValueError(f"Unknown General Sub Tag: {tag.code!r}")
        return tag.code + (LEGACY_ONLY_SUFFIX if tag.only else "")

    def validate(self, record: FinalTagRecord, *, allow_unresolved: bool = False) -> List[str]:
        errors: List[str] = []
        if not record.main_tags:
            errors.append("At least one Main Tag is required.")
        if len(record.main_tags) > 2:
            errors.append("A Clip may have at most two Main Tags.")
        for tag in record.main_tags:
            if not tag.resolved:
                errors.append(f"Unknown Main Tag requires review: {tag.code}")
            elif not self.is_main_tag(tag.code):
                errors.append(f"Unknown Main Tag: {tag.code}")
            invalid_attributes = set(tag.attributes) - {"orgasm", "female_", "lesbian_"}
            if invalid_attributes:
                errors.append(f"Unknown Main Tag attributes: {sorted(invalid_attributes)}")
            if {"female_", "lesbian_"} <= set(tag.attributes):
                errors.append(
                    f"Main Tag {tag.code!r} cannot combine 'female_' and 'lesbian_' on the same tag."
                )
            if tag.modifier not in (None, *MAIN_TAG_MODIFIERS):
                errors.append(f"Unknown Main Tag modifier: {tag.modifier!r}")
        for tag in record.sub_tags:
            if not tag.resolved:
                errors.append(f"Unknown General Sub Tag requires review: {tag.code}")
            elif not self.is_sub_tag(tag.code):
                errors.append(f"Unknown General Sub Tag: {tag.code}")
        errors.extend(self._sub_tag_cardinality_errors(record.sub_tags))
        if allow_unresolved:
            errors = [error for error in errors if "requires review" not in error]
        return errors

    def _sub_tag_cardinality_errors(self, sub_tags: Sequence[SubTagInstance]) -> List[str]:
        counts: Dict[str, int] = {}
        for tag in sub_tags:
            if not tag.resolved:
                continue
            definition = self.sub_definitions.get(tag.code)
            if definition is None:
                continue
            namespace = definition["id"].split(".", 1)[0]
            counts[namespace] = counts.get(namespace, 0) + 1
        errors = []
        for namespace, count in counts.items():
            rule = self.sub_group_rules.get(namespace, {})
            maximum = rule.get("max_values")
            if maximum is not None and count > maximum:
                errors.append(
                    f"General Sub Tag group {namespace!r} allows at most {maximum} value(s)."
                )
        return errors

    def _check_sub_tag_cardinality(self, sub_tags: Sequence[SubTagInstance]) -> None:
        errors = self._sub_tag_cardinality_errors(sub_tags)
        if errors:
            raise ValueError(errors[0])


def parse_final_tag(tag_string: str, *, provenance: str = "legacy_import",
                    preserve_unknown: bool = True) -> FinalTagRecord:
    return TaxonomyEngine().parse_final_tag(
        tag_string, provenance=provenance, preserve_unknown=preserve_unknown
    )


def serialize_final_tag(main_tags: Sequence[MainTagInstance],
                        sub_tags: Optional[Sequence[SubTagInstance]] = None) -> str:
    return TaxonomyEngine().serialize_final_tag(
        FinalTagRecord(main_tags=list(main_tags), sub_tags=list(sub_tags or []))
    )
