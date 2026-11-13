"""Tests for intake.py (layer 1, step 5).

Run from the folder that contains schema.py and intake.py:
    pytest test_intake.py -v
"""

import pytest
from pydantic import ValidationError

from intake import (
    MAX_OTHER_TEXT_LENGTH,
    IntakeAnswers,
    apply_intake,
    intake_needed,
    parse_age,
)
from schema import (
    CaseState,
    ChronicCondition,
    Fact,
    FactName,
    Language,
    PatientInfo,
    Reporter,
    Sex,
    Source,
    Status,
)

C = ChronicCondition


def make_fact(name=FactName.FEVER):
    return Fact(name=name, status=Status.PRESENT, evidence="test", source=Source.CHAT, turn=0)


# --------------------------------------------------------------------------
# schema change: CaseState.intake_done
# --------------------------------------------------------------------------

def test_new_case_has_no_intake_yet():
    assert CaseState().intake_done is False


# --------------------------------------------------------------------------
# parse_age
# --------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("34", 34),
    (" 34 ", 34),
    ("0", 0),
    ("120", 120),
    ("٣٤", 34),                 # Arabic-Indic digits
])
def test_parse_age_valid(raw, expected):
    assert parse_age(raw) == expected


@pytest.mark.parametrize("raw", [
    "121", "-5", "12.5", "abc", "", "   ", "I don't know", "34 ans", "²", None,
])
def test_parse_age_unknown_never_raises(raw):
    assert parse_age(raw) is None


# --------------------------------------------------------------------------
# IntakeAnswers (validation)
# --------------------------------------------------------------------------

def test_everything_defaults_to_unknown():
    a = IntakeAnswers()
    assert a.age is None
    assert a.sex == Sex.UNKNOWN
    assert a.chronic_conditions is None
    assert a.other_conditions_text is None


@pytest.mark.parametrize("age", [-1, 121])
def test_age_out_of_range_rejected(age):
    with pytest.raises(ValidationError):
        IntakeAnswers(age=age)


def test_age_zero_is_valid():
    assert IntakeAnswers(age=0).age == 0


def test_none_is_an_empty_list_not_a_condition():
    assert IntakeAnswers(chronic_conditions=[]).chronic_conditions == []
    with pytest.raises(ValidationError):
        IntakeAnswers(chronic_conditions=["none"])


def test_unknown_condition_rejected():
    with pytest.raises(ValidationError):
        IntakeAnswers(chronic_conditions=["tummy_thing"])


def test_duplicate_conditions_removed_in_order():
    a = IntakeAnswers(chronic_conditions=[C.HEART_DISEASE, C.DIABETES, C.HEART_DISEASE])
    assert a.chronic_conditions == [C.HEART_DISEASE, C.DIABETES]


def test_prefer_not_to_say_is_not_a_sex_value():
    with pytest.raises(ValidationError):
        IntakeAnswers(sex="prefer_not_to_say")      # the interface maps it to "unknown"


def test_extra_field_rejected():
    with pytest.raises(ValidationError):
        IntakeAnswers(typo=1)


def test_other_text_is_stripped():
    assert IntakeAnswers(other_conditions_text="  thyroid  ").other_conditions_text == "thyroid"


def test_blank_other_text_becomes_none():
    assert IntakeAnswers(other_conditions_text="   ").other_conditions_text is None


def test_other_text_length_limit():
    assert IntakeAnswers(other_conditions_text="x" * MAX_OTHER_TEXT_LENGTH)
    with pytest.raises(ValidationError):
        IntakeAnswers(other_conditions_text="x" * (MAX_OTHER_TEXT_LENGTH + 1))


# --------------------------------------------------------------------------
# apply_intake
# --------------------------------------------------------------------------

def test_apply_fills_the_patient_and_marks_intake_done():
    answers = IntakeAnswers(age=34, sex=Sex.FEMALE, chronic_conditions=[C.LUNG_DISEASE])
    new = apply_intake(CaseState(), answers)
    assert new.patient.age == 34
    assert new.patient.sex == Sex.FEMALE
    assert new.patient.chronic_conditions == answers.chronic_conditions
    assert new.intake_done is True


def test_i_dont_know_is_stored_as_unknown():
    new = apply_intake(CaseState(), IntakeAnswers())
    assert new.patient.age is None
    assert new.patient.sex == Sex.UNKNOWN
    assert new.patient.chronic_conditions is None
    assert new.intake_done is True                    # "I don't know" still finishes intake


def test_none_and_unknown_stay_different():
    none_said = apply_intake(CaseState(), IntakeAnswers(chronic_conditions=[]))
    unknown = apply_intake(CaseState(), IntakeAnswers(chronic_conditions=None))
    assert none_said.patient.chronic_conditions == []
    assert unknown.patient.chronic_conditions is None


def test_other_only_gives_empty_list_plus_text():
    new = apply_intake(CaseState(), IntakeAnswers(chronic_conditions=[], other_conditions_text="thyroid"))
    assert new.patient.chronic_conditions == []
    assert new.patient.other_conditions_text == "thyroid"


def test_input_state_is_not_modified():
    state = CaseState()
    apply_intake(state, IntakeAnswers(age=34, sex=Sex.MALE, chronic_conditions=[C.DIABETES]))
    assert state.patient.age is None
    assert state.patient.sex == Sex.UNKNOWN
    assert state.patient.chronic_conditions is None
    assert state.intake_done is False


def test_everything_else_is_kept():
    state = CaseState(
        patient=PatientInfo(reporter=Reporter.OTHER),
        facts=[make_fact()],
        turn_count=3,
        asked_questions=["confusion"],
        language=Language.FR,
    )
    new = apply_intake(state, IntakeAnswers(age=70))
    assert new.patient.reporter == Reporter.OTHER
    assert new.facts == state.facts
    assert new.turn_count == 3
    assert new.asked_questions == ["confusion"]
    assert new.language == Language.FR
    assert new.pending_question is None


def test_answers_list_is_copied_not_shared():
    conditions = [C.DIABETES]
    answers = IntakeAnswers(chronic_conditions=conditions)
    new = apply_intake(CaseState(), answers)
    assert new.patient.chronic_conditions is not answers.chronic_conditions
    answers.chronic_conditions.append(C.KIDNEY_DISEASE)
    assert new.patient.chronic_conditions == [C.DIABETES]


def test_a_second_intake_overwrites_the_first():
    first = apply_intake(CaseState(), IntakeAnswers(age=30, sex=Sex.MALE))
    second = apply_intake(first, IntakeAnswers(age=31, sex=Sex.MALE))
    assert second.patient.age == 31
    assert first.patient.age == 30


# --------------------------------------------------------------------------
# intake_needed
# --------------------------------------------------------------------------

def test_fresh_case_needs_intake():
    assert intake_needed(CaseState(), emergency=False) is True


def test_emergency_skips_intake():                         # README test 1
    assert intake_needed(CaseState(), emergency=True) is False


def test_done_intake_is_not_asked_again():
    done = apply_intake(CaseState(), IntakeAnswers())
    assert intake_needed(done, emergency=False) is False


def test_done_and_emergency():
    done = apply_intake(CaseState(), IntakeAnswers())
    assert intake_needed(done, emergency=True) is False