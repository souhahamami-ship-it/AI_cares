#age, sex, chronic diseases, and the yes/no dictionary
"""Intake (layer 1, step 5): age, sex and chronic diseases, from the buttons.

What goes in:   an IntakeAnswers (what the three button screens produced)
                the CaseState before intake
What comes out: a NEW CaseState whose `patient` is filled and intake_done=True

This file does three things, in this order (same pattern as rules.py):
  1. DESCRIBE and VALIDATE the answers (IntakeAnswers)
  2. PARSE a typed age (parse_age)                  <-- YOUR PART
  3. APPLY the answers to a state (apply_intake,
     intake_needed)                                 <-- YOUR PART

It does NOT draw buttons or phrase texts (that is the interface and the fixed
texts, later) and it does NOT touch the facts or the level.

Decisions behind this file
--------------------------
1. The three button screens are collected by the interface and handed over
   ONCE, as one IntakeAnswers. The core never has "half an intake".
2. MISSING IS NOT NEGATIVE, again:
     age is None                   -> "I don't know"
     chronic_conditions is None    -> "I don't know"
     chronic_conditions == []      -> the patient said "none"
     sex UNKNOWN                   -> "prefer not to say" or "I don't know"
   "I don't know" is stored as unknown. It is NEVER an error.
3. The "other" button: the free text is kept for humans (the explanation, a
   clinician). NO rule reads it. If it is the only thing chosen, the list of
   known conditions is [] (none of the closed list).
4. Intake describes the PATIENT, not the person typing.
5. CaseState needs one new field, so the pipeline can tell that intake already
   happened:   intake_done: bool = False      (see the schema change).
"""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from schema import CaseState, ChronicCondition, Sex

MAX_OTHER_TEXT_LENGTH = 200


# --------------------------------------------------------------------------
# 1. The answers (complete: same style as the models you already know)
# --------------------------------------------------------------------------

class IntakeAnswers(BaseModel):
    """What the three button screens produced. Everything defaults to unknown."""
    model_config = ConfigDict(extra="forbid")

    age: int | None = Field(default=None, ge=0, le=120)      # None = "I don't know"
    sex: Sex = Sex.UNKNOWN                                    # "prefer not to say" -> UNKNOWN
    # None = "I don't know", [] = "none", otherwise the chosen conditions
    chronic_conditions: list[ChronicCondition] | None = None
    other_conditions_text: str | None = None                  # the "other" button

    @field_validator("chronic_conditions")
    @classmethod
    def _no_duplicates(cls, value):
        if value is None:
            return None
        return list(dict.fromkeys(value))     # removes repeats, keeps the order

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
# 2. Typed age   <-- YOUR PART
# --------------------------------------------------------------------------

def parse_age(raw: str | None) -> int | None:
    """Turn what the patient typed into an age, or None. NEVER raises.

    Rules:
      - Surrounding spaces are ignored: " 34 " -> 34.
      - Only a whole number from 0 to 120 is accepted.
      - Arabic-Indic digits work too: "٣٤" -> 34.
      - Anything else is "unknown": None. That includes "", "abc", "-5",
        "12.5", "34 ans", "121" and None itself. (Strict on purpose: the
        interface should offer a numeric field.)

    Hints:
      - str.isdecimal() is True for "34" and for "٣٤", and False for "-5" and
        "12.5". (str.isdigit() also accepts characters like "²" that int()
        cannot read: avoid it.)
      - int("٣٤") works in Python.
    """
    if raw is None:
        return None
    text = raw.strip()
    if not text.isdecimal():
        return None
    age = int(text)
    return age if 0 <= age <= 120 else None
    


# --------------------------------------------------------------------------
# 3. Applying the answers   <-- YOUR PART
#    Pure functions: never modify the arguments.
# --------------------------------------------------------------------------

def apply_intake(state: CaseState, answers: IntakeAnswers) -> CaseState:
    """Return a NEW state with the patient fields filled and intake_done=True.

    Must:
      - set patient.age, sex, chronic_conditions and other_conditions_text from
        the answers;
      - KEEP everything else: patient.reporter, the facts, turn_count,
        pending_question, asked_questions, language;
      - not share the answers' list with the state (copy it), so changing the
        answers later cannot change the case;
      - leave the `state` argument untouched;
      - overwrite a previous intake if there was one (a patient may correct
        their age).

    Hints:
      - state.patient.model_copy(update={...}) builds a new PatientInfo.
      - state.model_copy(deep=True, update={...}) builds a new CaseState.
      - chronic_conditions can be None: only copy with list(...) when it is a list.
    """
    new_patient = state.patient.model_copy(update={
        "age": answers.age,
        "sex": answers.sex,
        "chronic_conditions": list(answers.chronic_conditions) if answers.chronic_conditions is not None else None,
        "other_conditions_text": answers.other_conditions_text
    })
    new_state = state.model_copy(deep=True, update={
        "patient": new_patient,
        "intake_done": True
    })
    return new_state


def intake_needed(state: CaseState, emergency: bool) -> bool:
    """Should the interface show the intake buttons now?

    No if intake is already done, or if the first message was already an
    emergency (README: "intake is skipped"). Yes otherwise.

    `emergency` is True when the decision is a final EMERGENCY. (Passed as a
    plain bool, so this file does not need to import decision.py.)
    """
    return not (state.intake_done or emergency)