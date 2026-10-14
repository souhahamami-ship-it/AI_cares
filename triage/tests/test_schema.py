"""Tests for schema.py (layer 1, step 1).

Run from the project root:   pytest -q

Imports assume the layout  src/triage/schema.py  and tests/test_schema.py.
Either install the project (pip install -e .) or tell pytest where the code
lives by adding this to pytest.ini:

    [pytest]
    pythonpath = src

If schema.py sits next to this file instead, change the import to:
    from schema import ...
"""

import pytest
from pydantic import ValidationError

from triage.schema import (
    MAIN_COMPLAINTS,
    SUPPORTING_SIGNS,
    CaseState,
    ChronicCondition,
    Duration,
    Experiencer,
    Fact,
    FactName,
    Language,
    Onset,
    PatientInfo,
    PendingQuestion,
    Reporter,
    Severity,
    Sex,
    Source,
    Status,
)


def make_fact(**overrides) -> Fact:
    """A valid fact; tests override only the field they care about."""
    data = dict(
        name=FactName.CHEST_PAIN,
        status=Status.PRESENT,
        evidence="3andi wja3 fi sadri",
        source=Source.CHAT,
        turn=1,
    )
    data.update(overrides)
    return Fact(**data)


# --------------------------------------------------------------------------
# Fact: valid and invalid input
# --------------------------------------------------------------------------

def test_valid_fact_is_accepted():
    fact = make_fact()
    assert fact.name == FactName.CHEST_PAIN
    assert fact.status == Status.PRESENT


def test_fact_defaults_mean_unknown_not_negative():
    fact = make_fact()
    assert fact.onset == Onset.UNKNOWN
    assert fact.severity == Severity.UNKNOWN
    assert fact.duration == Duration.UNKNOWN
    assert fact.experiencer == Experiencer.PATIENT


def test_fact_accepts_plain_strings_for_enum_fields():
    # This is what the LLM's JSON will look like.
    fact = Fact(
        name="headache",
        status="present",
        onset="sudden",
        severity="severe",
        duration="under_1h",
        experiencer="patient",
        evidence="worst headache of my life",
        source="chat",
        turn=2,
    )
    assert fact.name is FactName.HEADACHE
    assert fact.onset is Onset.SUDDEN


@pytest.mark.parametrize("bad_status", ["banana", "", "PRESENT ", None, 1])
def test_fact_with_invalid_status_is_rejected(bad_status):
    with pytest.raises(ValidationError):
        make_fact(status=bad_status)


@pytest.mark.parametrize("bad_name", ["chest pain", "stroke_signs", "pregnancy", "", None])
def test_fact_with_name_outside_vocabulary_is_rejected(bad_name):
    with pytest.raises(ValidationError):
        make_fact(name=bad_name)


@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("onset", "fast"),
        ("severity", "very_bad"),
        ("duration", "short"),        # old bucket names must not sneak back in
        ("experiencer", "doctor"),
        ("source", "image"),          # not available until layer 4
    ],
)
def test_fact_with_invalid_enum_value_is_rejected(field, bad_value):
    with pytest.raises(ValidationError):
        make_fact(**{field: bad_value})


@pytest.mark.parametrize("bad_evidence", ["", None])
def test_fact_requires_evidence(bad_evidence):
    with pytest.raises(ValidationError):
        make_fact(evidence=bad_evidence)


def test_fact_rejects_negative_turn():
    with pytest.raises(ValidationError):
        make_fact(turn=-1)


def test_fact_rejects_unknown_fields():
    # extra="forbid": invented fields in the LLM output are errors, not noise.
    with pytest.raises(ValidationError):
        make_fact(confidence=0.9)


def test_fact_is_frozen():
    fact = make_fact()
    with pytest.raises(ValidationError):
        fact.status = Status.ABSENT


# --------------------------------------------------------------------------
# PatientInfo: missing is not negative
# --------------------------------------------------------------------------

def test_patient_info_defaults_are_unknown():
    info = PatientInfo()
    assert info.age is None
    assert info.sex == Sex.UNKNOWN
    assert info.chronic_conditions is None        # unknown / not asked yet
    assert info.other_conditions_text is None
    assert info.reporter == Reporter.SELF


@pytest.mark.parametrize("age", [0, 1, 30, 65, 120])
def test_valid_ages_are_accepted(age):
    assert PatientInfo(age=age).age == age


@pytest.mark.parametrize("age", [-1, 121, 500])
def test_invalid_ages_are_rejected(age):
    with pytest.raises(ValidationError):
        PatientInfo(age=age)


def test_no_chronic_conditions_differs_from_unknown():
    unknown = PatientInfo()
    none_at_all = PatientInfo(chronic_conditions=[])
    assert unknown.chronic_conditions is None
    assert none_at_all.chronic_conditions == []
    assert unknown != none_at_all


def test_chronic_condition_must_come_from_closed_list():
    ok = PatientInfo(chronic_conditions=["diabetes", "blood_thinners"])
    assert ok.chronic_conditions == [ChronicCondition.DIABETES, ChronicCondition.BLOOD_THINNERS]
    with pytest.raises(ValidationError):
        PatientInfo(chronic_conditions=["cancer"])


def test_invalid_sex_is_rejected():
    with pytest.raises(ValidationError):
        PatientInfo(sex="unspecified")


# --------------------------------------------------------------------------
# PendingQuestion
# --------------------------------------------------------------------------

def test_pending_question_default_yes_no_meaning():
    q = PendingQuestion(question_id="q1", target=FactName.BREATHING_DIFFICULTY, asked_at_turn=2)
    assert q.yes_status == Status.PRESENT
    assert q.no_status == Status.ABSENT


def test_pending_question_can_flip_meaning_of_yes():
    # "Can you breathe normally?"  yes -> breathing difficulty is ABSENT
    q = PendingQuestion(
        question_id="q2",
        target=FactName.BREATHING_DIFFICULTY,
        yes_status=Status.ABSENT,
        no_status=Status.PRESENT,
        asked_at_turn=3,
    )
    assert q.yes_status == Status.ABSENT
    assert q.no_status == Status.PRESENT


def test_pending_question_target_must_be_in_vocabulary():
    with pytest.raises(ValidationError):
        PendingQuestion(question_id="q3", target="pregnancy", asked_at_turn=1)


# --------------------------------------------------------------------------
# CaseState
# --------------------------------------------------------------------------

def test_empty_case_state_defaults():
    state = CaseState()
    assert state.facts == []
    assert state.turn_count == 0
    assert state.pending_question is None
    assert state.asked_questions == []
    assert state.language is None
    assert state.questions_asked == 0


def test_two_empty_states_do_not_share_lists():
    a, b = CaseState(), CaseState()
    a.facts.append(make_fact())
    a.asked_questions.append("q1")
    assert b.facts == []
    assert b.asked_questions == []


def test_empty_state_round_trips_through_json():
    state = CaseState()
    assert CaseState.model_validate_json(state.model_dump_json()) == state


def test_full_state_round_trips_through_json():
    state = CaseState(
        patient=PatientInfo(
            age=67,
            sex=Sex.MALE,
            chronic_conditions=[ChronicCondition.HEART_DISEASE],
            other_conditions_text="gout",
            reporter=Reporter.OTHER,
        ),
        facts=[
            make_fact(),
            make_fact(
                name=FactName.BREATHING_DIFFICULTY,
                status=Status.ABSENT,
                evidence="no",
                turn=2,
            ),
            make_fact(
                name=FactName.HEADACHE,
                onset=Onset.SUDDEN,
                severity=Severity.SEVERE,
                duration=Duration.UNDER_1H,
                experiencer=Experiencer.OTHER,
                evidence="my father has a sudden terrible headache",
                turn=3,
            ),
        ],
        turn_count=3,
        pending_question=PendingQuestion(
            question_id="q4", target=FactName.NECK_STIFFNESS, asked_at_turn=3
        ),
        asked_questions=["q1", "q2", "q3"],
        language=Language.DARIJA,
    )
    restored = CaseState.model_validate_json(state.model_dump_json())
    assert restored == state
    assert restored.facts[2].onset is Onset.SUDDEN
    assert restored.patient.chronic_conditions == [ChronicCondition.HEART_DISEASE]


def test_state_serializes_to_plain_values():
    # Enums must appear as plain strings in JSON, so rules files can use them.
    data = CaseState(facts=[make_fact()]).model_dump(mode="json")
    assert data["facts"][0]["name"] == "chest_pain"
    assert data["facts"][0]["status"] == "present"


def test_questions_asked_is_derived_from_the_list():
    state = CaseState(asked_questions=["q1", "q2"])
    assert state.questions_asked == 2
    state.asked_questions.append("q3")
    assert state.questions_asked == 3


def test_state_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        CaseState(number_asked_questions=2)


def test_deep_copy_leaves_original_untouched():
    # The pipeline is stateless: work on a copy, return the new state.
    original = CaseState(facts=[make_fact()])
    new = original.model_copy(deep=True)
    new.facts.append(make_fact(name=FactName.FEVER, evidence="fever", turn=2))
    new.turn_count += 1
    assert len(original.facts) == 1
    assert original.turn_count == 0


# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------

def test_tiers_do_not_overlap():
    assert MAIN_COMPLAINTS.isdisjoint(SUPPORTING_SIGNS)


def test_tiers_cover_every_name():
    assert MAIN_COMPLAINTS | SUPPORTING_SIGNS == set(FactName)


def test_other_complaint_is_a_main_complaint():
    assert FactName.OTHER_COMPLAINT in MAIN_COMPLAINTS


def test_stroke_is_expressed_through_supporting_signs():
    assert {
        FactName.FACE_DROOPING,
        FactName.LIMB_WEAKNESS,
        FactName.SPEECH_DIFFICULTY,
    } <= SUPPORTING_SIGNS
    assert "stroke_signs" not in {name.value for name in FactName}


def test_names_are_stable_identifiers():
    # Rules in JSON refer to these strings: no spaces, lowercase.
    for name in FactName:
        assert name.value == name.value.lower()
        assert " " not in name.value


def test_enum_members_compare_equal_to_their_strings():
    assert FactName("chest_pain") is FactName.CHEST_PAIN
    assert FactName.CHEST_PAIN == "chest_pain"
    with pytest.raises(ValueError):
        Status("banana")