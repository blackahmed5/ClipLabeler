import unittest

from clip_labeler.support.model_registry import ACTION_CLASSES
from clip_labeler.action_candidates import load_action_group_main_tag_candidates
from clip_labeler.model_targets import ACTION_TARGET, YOLO_TARGET
from clip_labeler.taxonomy import (
    FinalTagRecord,
    MainTagInstance,
    SubTagInstance,
    TaxonomyEngine,
)
from clip_labeler.support.video_tag_names import parse_video_tag_filename as parse_legacy_filename
from clip_labeler.support.video_tag_names import serialize_video_tag_filename as serialize_legacy_filename


class TaxonomyRoundTripTests(unittest.TestCase):
    def setUp(self):
        self.taxonomy = TaxonomyEngine()

    def assert_round_trip(self, text):
        parsed = self.taxonomy.parse_final_tag(text)
        self.assertEqual(self.taxonomy.serialize_final_tag(parsed), text)
        self.assertEqual(self.taxonomy.validate(parsed), [])
        return parsed

    def test_approved_single_main_tag_examples(self):
        for value in (
            "fuck_pussy_orgasm",
            "female_fuck_pussy_orgasm",
            "lesbian_lick_pussy_orgasm",
        ):
            with self.subTest(value=value):
                record = self.assert_round_trip(value)
                self.assertEqual(record.main_tags[0].attributes[-1], "orgasm")

    def test_per_main_tag_attributes_and_general_subtags_remain_separate(self):
        record = self.assert_round_trip(
            "remove_bra_orgasm,tease_upper-slut,bedroom"
        )
        self.assertEqual(
            [(tag.code, tag.attributes) for tag in record.main_tags],
            [("remove_bra", ["orgasm"]), ("tease_upper", [])],
        )
        self.assertEqual([tag.code for tag in record.sub_tags], ["slut", "bedroom"])

    def test_two_main_tags_and_optional_subtags(self):
        self.assert_round_trip("fuck_pussy,slap_ass-bedroom")
        self.assert_round_trip("remove_bra")
        self.assert_round_trip("fuck_pussy-slut,bedroom")

    def test_approved_codes_and_legacy_distinctions_are_not_aliased(self):
        self.assertTrue(self.taxonomy.is_main_tag("pinch_nipple"))
        self.assertFalse(self.taxonomy.is_main_tag("pinch_nipples"))
        self.assertTrue(self.taxonomy.is_main_tag("cum_on_panties"))
        self.assertTrue(self.taxonomy.is_main_tag("cum_in_panties"))
        self.assertTrue(self.taxonomy.is_main_tag("use_mouth"))
        self.assertFalse(self.taxonomy.is_main_tag("use_face"))
        self.assertTrue(self.taxonomy.is_sub_tag("br_i"))
        self.assertFalse(self.taxonomy.is_sub_tag("solo_male"))

        generic_orgasm = self.taxonomy.parse_final_tag("orgasm").main_tags[0]
        action_orgasm = self.taxonomy.parse_final_tag("fuck_pussy_orgasm").main_tags[0]
        self.assertEqual((generic_orgasm.code, generic_orgasm.attributes), ("orgasm", []))
        self.assertFalse(generic_orgasm.resolved)
        self.assertFalse(self.taxonomy.is_main_tag("orgasm"))
        self.assertEqual(
            self.taxonomy.attribute_definitions["orgasm"]["status"],
            "active",
        )
        self.assertEqual((action_orgasm.code, action_orgasm.attributes),
                         ("fuck_pussy", ["orgasm"]))

    def test_main_tag_limit_and_required_main_tag(self):
        with self.assertRaisesRegex(ValueError, "at most two"):
            self.taxonomy.parse_final_tag("fuck_pussy,slap_ass,tease_upper")
        with self.assertRaisesRegex(ValueError, "At least one Main Tag"):
            self.taxonomy.parse_final_tag("-bedroom")

    def test_subtag_cardinality_is_per_group_not_global(self):
        self.assert_round_trip("fuck_pussy-bra,hoodie,shirt,jeans,stockings")
        with self.assertRaisesRegex(ValueError, "participants.*at most 1"):
            self.taxonomy.parse_final_tag("fuck_pussy-tp_fem,tp_male")
        with self.assertRaisesRegex(ValueError, "corruption_level.*at most 1"):
            self.taxonomy.parse_final_tag("fuck_pussy-slut,whore")

    def test_female_and_lesbian_are_mutually_exclusive_per_main_tag(self):
        record = self.taxonomy.parse_final_tag(
            "lesbian_female_fuck_pussy_orgasm,lesbian_lick_pussy"
        )
        self.assertEqual(
            record.main_tags[0].attributes,
            ["lesbian_", "female_", "orgasm"],
        )
        self.assertEqual(record.main_tags[1].attributes, ["lesbian_"])
        self.assertIn(
            "cannot combine 'female_' and 'lesbian_'",
            self.taxonomy.validate(record)[0],
        )
        with self.assertRaisesRegex(ValueError, "cannot combine 'female_' and 'lesbian_'"):
            self.taxonomy.serialize_final_tag(record)

    def test_dynamic_clothing_item_generates_each_action(self):
        generated = self.taxonomy.add_clothing_item(
            "clothing_item.blazer", "blazer", "Blazer", "User-added item"
        )
        self.assertEqual(
            generated, ["remove_blazer", "strip_blazer", "tear_blazer"]
        )
        for code in generated:
            with self.subTest(code=code):
                self.assertEqual(self.taxonomy.parse_final_tag(code).main_tags[0].code, code)

    def test_unknown_legacy_values_are_preserved_for_review(self):
        record = self.taxonomy.parse_final_tag(
            "pinch_nipples-solo_male", provenance="legacy_filename"
        )
        self.assertTrue(record.requires_review)
        self.assertEqual(
            self.taxonomy.serialize_final_tag(record),
            "pinch_nipples-solo_male",
        )
        self.assertTrue(any("pinch_nipples" in reason for reason in record.review_reasons))
        self.assertTrue(
            any("requires review" in issue for issue in self.taxonomy.validate(record))
        )

    def test_not_prefix_and_only_suffix_match_legacy_parser_contract(self):
        legacy = parse_legacy_filename("not_fuck_pussy-home_only.webm")
        self.assertTrue(legacy["modifiers"]["not"])
        self.assertTrue(legacy["modifiers"]["only_suffix"])
        self.assertEqual(
            serialize_legacy_filename(legacy),
            "not_fuck_pussy-home_only.webm",
        )

        parsed = self.taxonomy.parse_final_tag("not_fuck_pussy-home_only")
        self.assertEqual(
            self.taxonomy.serialize_final_tag(parsed),
            "not_fuck_pussy-home_only",
        )
        self.assertEqual(parsed.main_tags[0].modifier, "not")
        self.assertEqual(parsed.main_tags[0].attributes, [])
        self.assertTrue(parsed.sub_tags[0].only)
        self.assertFalse(parsed.requires_review)
        self.assertEqual(self.taxonomy.validate(parsed), [])

    def test_invalid_model_shaped_tag_is_not_accepted_as_annotation(self):
        record = FinalTagRecord(
            main_tags=[MainTagInstance("action_group_cumshot_creampie")],
            sub_tags=[],
        )
        errors = self.taxonomy.validate(record)
        self.assertTrue(any("Unknown Main Tag" in error for error in errors))

    def test_subtag_only_suffix_is_per_value(self):
        parsed = self.assert_round_trip("fuck_pussy-home_only,slut")
        self.assertTrue(parsed.sub_tags[0].only)
        self.assertFalse(parsed.sub_tags[1].only)

    def test_new_only_and_ignore_modifiers_are_not_serialized_as_legacy_tags(self):
        for modifier in ("only", "ignore"):
            record = FinalTagRecord(
                main_tags=[MainTagInstance("fuck_pussy", modifier=modifier)],
                sub_tags=[],
            )
            with self.subTest(modifier=modifier):
                with self.assertRaisesRegex(ValueError, "legacy Final Tag syntax"):
                    self.taxonomy.serialize_final_tag(record)

    def test_legacy_modifiers_migrate_only_when_main_tag_target_is_unambiguous(self):
        migration = self.taxonomy.migrate_annotation_modifiers(
            [{"code": "fuck_pussy", "attributes": ["not_", "orgasm"]}],
            [{"code": "bedroom", "only": True}],
            source_annotation={
                "id": "legacy-annotation",
                "revision": 3,
                "origin": "user_corrected",
            },
        )
        self.assertEqual(
            migration["main_tags"],
            [{"code": "fuck_pussy", "attributes": ["orgasm"]}],
        )
        self.assertEqual(migration["sub_tags"], [{"code": "bedroom", "only": False}])
        self.assertEqual(migration["metadata"]["status"], "conflict")
        self.assertEqual(
            {item["modifier"] for item in migration["metadata"]["evidence"]},
            {"not", "only"},
        )
        self.assertEqual(
            migration["metadata"]["source_annotation"],
            {
                "id": "legacy-annotation",
                "revision": 3,
                "origin": "user_corrected",
            },
        )

        one_modifier = self.taxonomy.migrate_annotation_modifiers(
            [{"code": "fuck_pussy", "attributes": ["orgasm"]}],
            [{"code": "bedroom", "only": True}],
        )
        self.assertEqual(one_modifier["main_tags"][0]["modifier"], "only")
        self.assertEqual(one_modifier["sub_tags"], [{"code": "bedroom", "only": False}])
        self.assertEqual(
            one_modifier["metadata"]["evidence"][0]["original_value"],
            {"code": "bedroom", "only": True},
        )

    def test_two_main_tags_require_user_resolution_for_legacy_association(self):
        main_tags = [
            {"code": "fuck_pussy", "attributes": []},
            {"code": "slap_ass", "attributes": []},
        ]
        ambiguous = self.taxonomy.migrate_annotation_modifiers(
            main_tags,
            [{"code": "br_i", "only": False}],
        )
        self.assertEqual(
            [tag.get("modifier") for tag in ambiguous["main_tags"]],
            [None, None],
        )
        self.assertEqual(ambiguous["metadata"]["status"], "unresolved")
        self.assertEqual(ambiguous["metadata"]["unresolved_evidence_ids"],
                         ["legacy-modifier-1"])
        self.assertEqual(ambiguous["sub_tags"], [])

        unrecognized_association = self.taxonomy.migrate_annotation_modifiers(
            main_tags,
            [{"code": "br_i", "only": False, "main_tag_index": 1}],
        )
        self.assertEqual(
            [tag.get("modifier") for tag in unrecognized_association["main_tags"]],
            [None, None],
        )
        self.assertEqual(unrecognized_association["metadata"]["status"], "unresolved")

        review_choices = self.taxonomy.resolve_annotation_modifier_migration(
            ambiguous,
            [
                {"code": "fuck_pussy", "attributes": [], "modifier": "ignore"},
                {"code": "slap_ass", "attributes": [], "modifier": "only"},
            ],
        )
        self.assertEqual(review_choices["status"], "migrated")
        self.assertEqual(
            review_choices["evidence"][0]["target_main_tag_code"],
            "fuck_pussy",
        )
        self.assertEqual(
            review_choices["evidence"][0]["status"],
            "reviewed_by_user",
        )

    def test_legacy_modifier_migration_is_idempotent(self):
        first = self.taxonomy.migrate_annotation_modifiers(
            [{"code": "fuck_pussy", "attributes": ["not_"]}],
            [{"code": "br_i", "only": False}],
        )
        second = self.taxonomy.migrate_annotation_modifiers(
            first["main_tags"],
            first["sub_tags"],
            existing_metadata=first["metadata"],
        )
        self.assertEqual(second, first)

    def test_owner_action_mapping_only_returns_active_main_tag_codes(self):
        candidates = load_action_group_main_tag_candidates(self.taxonomy)
        self.assertEqual(set(candidates), set(ACTION_CLASSES))
        self.assertIn("fuck_pussy", candidates["action_group_intercourse"])
        self.assertNotIn("pinch_nipples", candidates["action_group_manual_play"])
        self.assertTrue(
            all(
                self.taxonomy.main_definitions[code]["status"] == "active"
                for values in candidates.values()
                for code in values
            )
        )
        self.assertIn("blowjob", candidates["action_group_oral"])
        self.assertIn("use_mouth", candidates["action_group_oral"])
        self.assertIn("suck_fingers", candidates["action_group_oral"])
        self.assertIn("suck_nipples", candidates["action_group_oral"])
        self.assertIn("fuck_thighs", candidates["action_group_manual_stim"])
        self.assertNotIn("orgasm", candidates["action_group_manual_stim"])
        self.assertIn("pinch_nipple", candidates["action_group_manual_play"])
        self.assertNotIn("pinch_nipples", candidates["action_group_manual_play"])

    def test_main_tag_modifiers_are_not_model_target_labels(self):
        for target in (ACTION_TARGET, YOLO_TARGET):
            with self.subTest(target=target.target_id):
                self.assertFalse(
                    set(target.labels).intersection({"not", "only", "ignore"})
                )
                self.assertFalse(
                    {
                        "not_",
                        "only_",
                        "ignore_",
                    }.intersection(target.labels)
                )
                self.assertFalse(
                    any(
                        label.startswith(("not_", "only_", "ignore_"))
                        or label.endswith("_only")
                        for label in target.labels
                    )
                )


if __name__ == "__main__":
    unittest.main()
