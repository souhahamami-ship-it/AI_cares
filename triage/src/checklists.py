#red-flag questions per complaint
"""Checklists (layer 1, step 4): what to ask next, and when we may stop asking.

What goes in:   a ChecklistSet (loaded from data/checklists.json)
                the effective facts (from effective_facts.py)
                the ids of the questions already asked (CaseState.asked_questions)
What comes out: checklist_done(...) -> bool              feeds decision.decide()
                next_item(...)      -> ChecklistItem|None  the next question to ask

This file does three things, in this order (same pattern as rules.py):
  1. DESCRIBE the shape of a checklist (Pydantic models)
  2. VALIDATE it when the file is loaded
  3. USE it: checklist_done and next_item          <-- YOUR PART (stubs below)

It does NOT phrase questions (templates / LLM) and does NOT choose the level.

Vocabulary
----------
trigger   A fact name. When the patient has that fact PRESENT, its checklist is
          "active". Example: trigger "headache" -> the headache checklist.
item      One red-flag question. Two kinds:
            - presence question: attribute is None.
                "Do you also have <fact>?"   Resolved when we know ANYTHING
                about that fact (present, absent or uncertain).
            - attribute question: attribute is onset / severity / duration.
                "Did the <fact> start suddenly?"   Resolved when that attribute
                of the fact is known (not "unknown").
          In both cases an item is also resolved once its question was ASKED
          (its id is in asked_questions), so a useless answer never makes us
          ask the same thing forever.
priority  1 = most dangerous, asked first. Items with priority <=
          REQUIRED_PRIORITY must be resolved before a checklist counts as done.
question_id  Derived, not stored: "breathing_difficulty" for a presence
          question, "headache.onset" for an attribute question. Two checklists
          that ask the same thing share the same id, so it is asked only once.
"""

import json
from collections.abc import Sequence
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from schema import MAIN_COMPLAINTS, Fact, FactName, Status

# data/ sits next to src/:   triage/src/checklists.py -> triage/data/checklists.json
DEFAULT_CHECKLISTS_PATH = Path(__file__).resolve().parent.parent / "data" / "checklists.json"

# Items with priority <= this must be resolved for a checklist to be "done".
# (README open item: "which priority items are mandatory".)
REQUIRED_PRIORITY = 2


# --------------------------------------------------------------------------
# 1. Shape of a checklist
# --------------------------------------------------------------------------

class Attribute(str, Enum):
    """The detail of a fact that an attribute question asks about."""
    ONSET = "onset"
    SEVERITY = "severity"
    DURATION = "duration"


class ChecklistItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    fact: FactName
    attribute: Attribute | None = None      # None = presence question
    priority: int = Field(ge=1)

    @property
    def question_id(self) -> str:
        """Stable id: goes into CaseState.asked_questions and PendingQuestion."""
        if self.attribute is None:
            return self.fact.value
        return f"{self.fact.value}.{self.attribute.value}"

    @property
    def question_key(self) -> str:
        """Key of the reviewed question template (translated once per language)."""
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
    """Read a checklists file and validate it. Raises on any problem.

    - missing file       -> FileNotFoundError
    - broken JSON syntax -> json.JSONDecodeError
    - wrong content      -> pydantic.ValidationError
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checklists file not found: {path}")    
    if path.suffix.lower() != ".json":
        raise ValueError(f"checklists file must be JSON: {path}")    
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return ChecklistSet.model_validate(raw)


# --------------------------------------------------------------------------
# 3. Using the checklists   <-- YOUR PART
#    Three small functions. Pure: never modify the arguments.
#    `facts` is the dict returned by effective_facts(state).
# --------------------------------------------------------------------------

def _active_checklists(
    checklists: ChecklistSet,
    facts: dict[FactName, Fact],
) -> list[Checklist]:
    """The checklists whose trigger the patient has PRESENT, in file order.

    Hints:
      - facts.get(name) is None when nothing is known about that name.
      - Only status == Status.PRESENT activates a checklist. An explicit
        "no headache" must NOT.
    """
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
    """Do we already have an answer for this item?

    Rules:
      1. If item.question_id is in asked_questions -> resolved.
      2. Presence item (attribute is None): resolved if the fact exists in
         `facts` with ANY status (present, absent or uncertain).
      3. Attribute item: resolved if the fact exists AND the attribute is not
         "unknown".

    Hints:
      - getattr(fact, item.attribute.value) gives the Onset / Severity /
        Duration member; all three enums use the value "unknown".
      - Missing is not negative: a fact that does not exist is NOT resolved.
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
    """Are the red-flag questions finished? (This becomes decide()'s flag.)

    Return False when:
      A. the patient has a PRESENT main complaint (schema.MAIN_COMPLAINTS)
         that has no checklist at all (this covers other_complaint: it can
         never be cleared, so the case runs into the question limit -> HIGH);
      B. there is no active checklist (vague message: we know nothing yet);
      C. any item with priority <= REQUIRED_PRIORITY, in any active checklist,
         is not resolved.
    Otherwise True.

    Hint: check A first, then B, then C. Use _active_checklists and _is_resolved.
    """

    triggers = {c.trigger for c in checklists.checklists}

    # A. a present main complaint with no checklist can never be cleared
    for name, fact in facts.items():
        if name in MAIN_COMPLAINTS and fact.status == Status.PRESENT and name not in triggers:
            return False

    # B. nothing active: we know nothing yet
    active = _active_checklists(checklists, facts)
    if not active:
        return False

    # C. every required item must be resolved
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
    """The next question to ask, or None if there is nothing left to ask.

    - Candidates: unresolved items of the ACTIVE checklists (any priority).
    - Lowest priority number first, across ALL active checklists
      (priority 1 of every complaint comes before any priority 2).
    - Ties: file order (checklist order, then item order).
    - Several checklists may contain the same question_id: that is fine, it is
      only returned once because asking it makes it resolved.

    Hint: build the list of candidates in file order, then min(candidates,
    key=lambda item: item.priority). Python's min() returns the FIRST of
    several equal minimums, which is exactly the tie rule. Remember min() of an
    empty list raises ValueError: handle the empty case first.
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