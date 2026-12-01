from __future__ import annotations

from typing import TYPE_CHECKING

from .support.action_tag_taxonomy import candidate_tags, load_action_taxonomy
from .support.model_registry import ACTION_CLASSES

if TYPE_CHECKING:
    from .taxonomy import TaxonomyEngine


def load_action_group_main_tag_candidates(
    taxonomy: TaxonomyEngine,
) -> dict[str, tuple[str, ...]]:
    """Resolve owner-supplied manual candidates against active Clip Labeler tags."""
    action_taxonomy = load_action_taxonomy()
    validation = action_taxonomy["validation"]
    if not validation["valid"]:
        raise ValueError(
            "The owner-supplied Action Group mapping is invalid: "
            + "; ".join(validation["errors"])
        )

    active_main_tags = {
        code
        for code, definition in taxonomy.main_definitions.items()
        if definition.get("status") == "active"
    }
    candidates_by_group = {}
    for action_class in ACTION_CLASSES:
        candidates_by_group[action_class] = tuple(
            candidate["tag"]
            for candidate in candidate_tags(action_taxonomy, action_class)
            if candidate["manual_selectable"]
            and candidate["tag"] in active_main_tags
        )
    return candidates_by_group
