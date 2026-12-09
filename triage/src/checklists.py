"""Red-flag follow-up checklists: determines what to ask next and when questioning is complete.

Inputs:
    - `ChecklistSet` loaded and validated from `data/checklists.json`
    - Effective patient facts (`effective_facts.py`)
    - Previously asked question IDs (`CaseState.asked_questions`)

Outputs:
    - `checklist_done(...) -> bool`: signals whether mandatory red-flag checks are complete
    - `next_item(...) -> ChecklistItem | None`: selects the highest-priority unresolved question

This module defines the checklist schema, validates the JSON configuration at load time,
and evaluates pure selection logic. Question phrasing and triage level assignment are handled
by downstream layers.

Vocabulary:
    trigger      A `FactName`. When present on the patient, its checklist becomes active
                 (e.g., trigger `"headache"` activates the headache checklist).
    item         A single red-flag question, either:
                 - Presence (`attribute is None`): "Do you also have <fact>?" Resolved once
                   any status (present, absent, or uncertain) is recorded for that fact.
                 - Attribute (`onset` / `severity` / `duration`): "Did <fact> start suddenly?"
                   Resolved once that attribute is no longer `"unknown"`.
                 Any item is also treated as resolved once its `question_id` appears in
                 `asked_questions`, preventing repeated questioning on ambiguous replies.
    priority     Urgency rank (`1` = highest urgency). All items with `priority <= REQUIRED_PRIORITY`
                 must be resolved before a checklist is considered complete.
    question_id  Derived identifier (`"breathing_difficulty"` for presence items,
                 `"headache.onset"` for attribute items). Shared across checklists so duplicate
                 questions are asked at most once.
"""

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from schema import MAIN_COMPLAINTS, Attribute, Fact, FactName, Status

DEFAULT_CHECKLISTS_PATH = Path(__file__).resolve().parent.parent / "data" / "checklists.json"

# Items with priority <= REQUIRED_PRIORITY must be resolved before checklist_done() returns True.
REQUIRED_PRIORITY = 2


# --------------------------------------------------------------------------
# 1. Checklist schema
# --------------------------------------------------------------------------

class ChecklistItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    fact: FactName
    attribute: Attribute | None = None  # None indicates a presence question
    priority: int = Field(ge=1)

    @property
    def question_id(self) -> str:
        """Stable identifier recorded in `CaseState.asked_questions` and `PendingQuestion`."""
        if self.attribute is None:
            return self.fact.value
        return f"{self.fact.value}.{self.attribute.value}"

    @property
    def question_key(self) -> str:
        """Template lookup key for localized question text."""
        return "question_" + self.question_id.replace(".", "_")


class Checklist(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trigger: FactName
    items: list[ChecklistItem] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_items(self):
        if self.trigger == FactName.OTHER_COMPLAINT:
            raise ValueError("other_complaint must have NO checklist: it can never be cleared")
        seen = set()
        for item in self.items:
            if item.attribute is not None and item.fact != self.trigger:
                raise ValueError(
                    f"checklist '{self.trigger.value}': attribute question on "
                    f"'{item.fact.value}' must be about the trigger itself"
                )
            if item.attribute is None and item.fact == self.trigger:
                raise ValueError(
                    f"checklist '{self.trigger.value}': cannot ask whether the trigger is present"
                )
            if item.question_id in seen:
                raise ValueError(
                    f"checklist '{self.trigger.value}': duplicate question '{item.question_id}'"
                )
            seen.add(item.question_id)
        return self


class ChecklistSetMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    status: str


class ChecklistSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meta: ChecklistSetMeta
    checklists: list[Checklist] = Field(min_length=1)

    @model_validator(mode="after")
    def _triggers_are_unique(self):
        seen = set()
        for checklist in self.checklists:
            if checklist.trigger in seen:
                raise ValueError(f"duplicate checklist trigger: '{checklist.trigger.value}'")
            seen.add(checklist.trigger)
        return self


# --------------------------------------------------------------------------
# 2. Loader
# --------------------------------------------------------------------------

def load_checklists(path: Path | str = DEFAULT_CHECKLISTS_PATH) -> ChecklistSet:
    """Load and validate a checklists JSON file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checklists file not found: {path}")
    if path.suffix.lower() != ".json":
        raise ValueError(f"checklists file must be JSON: {path}")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return ChecklistSet.model_validate(raw)


# --------------------------------------------------------------------------
# 3. Checklist evaluation
# --------------------------------------------------------------------------

def _active_checklists(
    checklists: ChecklistSet,
    facts: dict[FactName, Fact],
) -> list[Checklist]:
    """Return checklists whose trigger fact is PRESENT, preserving file order."""
    return [
        checklist
        for checklist in checklists.checklists
        if (fact := facts.get(checklist.trigger)) is not None
        and fact.status == Status.PRESENT
    ]


def _is_resolved(
    item: ChecklistItem,
    facts: dict[FactName, Fact],
    asked_questions: Sequence[str],
) -> bool:
    """Determine whether a checklist item has already been asked or answered.

    Rules:
    1. Resolved if `item.question_id` is already in `asked_questions`.
    2. Presence item (`attribute is None`): resolved if the fact exists in `facts`
       with any status (`present`, `absent`, or `uncertain`).
    3. Attribute item: resolved if the fact exists and the target attribute is not `"unknown"`.
    """
    if item.question_id in asked_questions:
        return True
    fact = facts.get(item.fact)
    if fact is None:
        return False
    if item.attribute is None:
        return True
    attribute_value = getattr(fact, item.attribute.value)
    return attribute_value != "unknown"


def checklist_done(
    checklists: ChecklistSet,
    facts: dict[FactName, Fact],
    asked_questions: Sequence[str],
) -> bool:
    """Return True when all mandatory red-flag checks for active complaints are complete.

    Returns False when:
    A. Any present main complaint (`schema.MAIN_COMPLAINTS`) lacks a defined checklist
       (e.g., `other_complaint`, which cannot be cleared via checklist).
    B. No checklist is currently active (insufficient symptom information).
    C. Any item with `priority <= REQUIRED_PRIORITY` in an active checklist is unresolved.
    """
    triggers = {c.trigger for c in checklists.checklists}

    # A. A present main complaint with no checklist cannot be cleared.
    for name, fact in facts.items():
        if name in MAIN_COMPLAINTS and fact.status == Status.PRESENT and name not in triggers:
            return False

    # B. No active complaints identified yet.
    active = _active_checklists(checklists, facts)
    if not active:
        return False

    # C. Every mandatory item across active checklists must be resolved.
    return all(
        _is_resolved(item, facts, asked_questions)
        for checklist in active
        for item in checklist.items
        if item.priority <= REQUIRED_PRIORITY
    )


def next_item(
    checklists: ChecklistSet,
    facts: dict[FactName, Fact],
    asked_questions: Sequence[str],
) -> ChecklistItem | None:
    """Return the highest-priority unresolved item across active checklists, or None.

    Selection rules:
    - Considers unresolved items across all active checklists (regardless of priority).
    - Lowest priority number is selected first across all active complaints
      (e.g., priority 1 of every active complaint precedes any priority 2).
    - Ties preserve checklist order, then item order within each checklist.
    """
    candidates = [
        item
        for checklist in _active_checklists(checklists, facts)
        for item in checklist.items
        if not _is_resolved(item, facts, asked_questions)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda item: item.priority)