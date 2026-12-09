"""Patient intake: validates, parses, and applies demographic and chronic condition data.

Inputs:
    - `IntakeAnswers`: structured selections collected from the UI intake step
    - Current `CaseState`

Output:
    - A new `CaseState` with `patient` metadata populated and `intake_done=True`

This module defines and validates intake data, parses free-text age input, and applies
pure state transitions without coupling to UI rendering, rule matching, or decision logic.

Design decisions:
1. Atomic submission: the UI collects age, sex, and chronic conditions together and hands
   them over once as a single `IntakeAnswers` payload (no partial intake states).
2. Explicit unknown vs. negative semantics:
     - `age is None`                -> "I don't know"
     - `chronic_conditions is None` -> "I don't know"
     - `chronic_conditions == []`   -> explicit "none"
     - `sex == Sex.UNKNOWN`         -> "prefer not to say" or "I don't know"
   Unknown answers are valid clinical states, never validation errors.
3. Unstructured "other" conditions: free text is preserved for human/clinician review and
   is never evaluated by deterministic rules. If only "other" is selected,
   `chronic_conditions` is stored as `[]`.
4. Patient-scoped: intake attributes always describe the patient, independent of who is
   operating the chat.
"""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from schema import CaseState, ChronicCondition, Sex

MAX_OTHER_TEXT_LENGTH = 200


# --------------------------------------------------------------------------
# 1. Intake schema and validation
# --------------------------------------------------------------------------

class IntakeAnswers(BaseModel):
    """Structured intake responses collected from the user interface."""
    model_config = ConfigDict(extra="forbid")

    age: int | None = Field(default=None, ge=0, le=120)
    sex: Sex = Sex.UNKNOWN
    chronic_conditions: list[ChronicCondition] | None = None
    other_conditions_text: str | None = None

    @field_validator("chronic_conditions")
    @classmethod
    def _no_duplicates(cls, value):
        if value is None:
            return None
        return list(dict.fromkeys(value))

    @field_validator("other_conditions_text")
    @classmethod
    def _clean_text(cls, value):
        if value is None:
            return None
        value = value.strip()
        if not value:
            return None
        if len(value) > MAX_OTHER_TEXT_LENGTH:
            raise ValueError(f"at most {MAX_OTHER_TEXT_LENGTH} characters")
        return value


# --------------------------------------------------------------------------
# 2. Age parsing
# --------------------------------------------------------------------------

def parse_age(raw: str | None) -> int | None:
    """Parse a raw age string into a valid integer (`0..120`), or return `None`.

    Accepts Western and Arabic-Indic digits (e.g., `"34"`, `"٣٤"`), ignoring surrounding
    whitespace. Rejects decimals, negative numbers, units, and out-of-range values
    without raising exceptions.
    """
    if raw is None:
        return None
    text = raw.strip()
    if not text.isdecimal():
        return None
    age = int(text)
    return age if 0 <= age <= 120 else None


# --------------------------------------------------------------------------
# 3. State transitions
# --------------------------------------------------------------------------

def apply_intake(state: CaseState, answers: IntakeAnswers) -> CaseState:
    """Return a new `CaseState` with patient intake fields populated and `intake_done=True`.

    Preserves all existing conversation state (`facts`, `turn_count`, `pending_question`,
    `asked_questions`, `language`, `patient.reporter`) and copies `chronic_conditions`
    defensively to avoid shared mutable references.
    """
    new_patient = state.patient.model_copy(
        update={
            "age": answers.age,
            "sex": answers.sex,
            "chronic_conditions": (
                list(answers.chronic_conditions)
                if answers.chronic_conditions is not None
                else None
            ),
            "other_conditions_text": answers.other_conditions_text,
        }
    )
    return state.model_copy(
        deep=True,
        update={
            "patient": new_patient,
            "intake_done": True,
        },
    )


def intake_needed(state: CaseState, emergency: bool) -> bool:
    """Return True if intake should be prompted (skipped when already done or on immediate emergency)."""
    return not (state.intake_done or emergency)