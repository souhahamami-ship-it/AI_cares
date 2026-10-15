"""Tests for effective_facts.py (layer 1, step 2a).

Run from the project root:   pytest -q
"""

from effective_facts import effective_facts
from schema import (
    CaseState,
    Duration,
    Experiencer,
    Fact,
    FactName,
    Onset,
    Severity,
    Source,
    Status,
)


def fact(name, status, turn, **overrides) -> Fact:
    """A valid fact; each test overrides only what it cares about."""
    data = dict(
        name=name,
        status=status,
        evidence=f"quote at turn {turn}",
        source=Source.CHAT,
        turn=turn,
    )
    data.update(overrides)
    return Fact(**data)


def state_with(*facts: Fact) -> CaseState:
    return CaseState(facts=list(facts))


BREATH = FactName.BREATHING_DIFFICULTY
HEADACHE = FactName.HEADACHE


# --------------------------------------------------------------------------
# Basics
# --------------------------------------------------------------------------

def test_empty_state_gives_empty_result():
    assert effective_facts(CaseState()) == {}


def test_single_fact_comes_back_unchanged():
    f = fact(FactName.FEVER, Status.PRESENT, 1, severity=Severity.MODERATE)
    assert effective_facts(state_with(f)) == {FactName.FEVER: f}


def test_names_are_resolved_independently():
    result = effective_facts(
        state_with(
            fact(FactName.FEVER, Status.PRESENT, 1),
            fact(FactName.COUGH_OR_COLD, Status.ABSENT, 2),
        )
    )
    assert result[FactName.FEVER].status == Status.PRESENT
    assert result[FactName.COUGH_OR_COLD].status == Status.ABSENT


def test_missing_name_is_not_in_the_result():
    # Missing is not negative: no fact means "unknown", never "absent".
    result = effective_facts(state_with(fact(FactName.FEVER, Status.PRESENT, 1)))
    assert BREATH not in result


# --------------------------------------------------------------------------
# Rule 1: only the patient's own facts
# --------------------------------------------------------------------------

def test_facts_about_someone_else_are_ignored():
    result = effective_facts(
        state_with(fact(FactName.CHEST_PAIN, Status.PRESENT, 1, experiencer=Experiencer.OTHER))
    )
    assert result == {}


def test_fact_about_someone_else_does_not_override_the_patient():
    result = effective_facts(
        state_with(
            fact(FactName.CHEST_PAIN, Status.PRESENT, 1, experiencer=Experiencer.OTHER),
            fact(FactName.CHEST_PAIN, Status.ABSENT, 2),
        )
    )
    assert result[FactName.CHEST_PAIN].status == Status.ABSENT


# --------------------------------------------------------------------------
# Rule 3: which status wins
# --------------------------------------------------------------------------

def test_present_then_absent_stays_present():
    result = effective_facts(
        state_with(fact(BREATH, Status.PRESENT, 1), fact(BREATH, Status.ABSENT, 3))
    )
    assert result[BREATH].status == Status.PRESENT


def test_absent_then_present_is_present():
    # "no breathing problems", later "actually I can't breathe"
    result = effective_facts(
        state_with(fact(BREATH, Status.ABSENT, 1), fact(BREATH, Status.PRESENT, 3))
    )
    assert result[BREATH].status == Status.PRESENT


def test_present_absent_present_is_present():
    result = effective_facts(
        state_with(
            fact(BREATH, Status.PRESENT, 1),
            fact(BREATH, Status.ABSENT, 2),
            fact(BREATH, Status.PRESENT, 3),
        )
    )
    assert result[BREATH].status == Status.PRESENT


def test_uncertain_then_absent_is_absent():
    result = effective_facts(
        state_with(fact(BREATH, Status.UNCERTAIN, 1), fact(BREATH, Status.ABSENT, 2))
    )
    assert result[BREATH].status == Status.ABSENT


def test_absent_then_uncertain_is_uncertain():
    result = effective_facts(
        state_with(fact(BREATH, Status.ABSENT, 1), fact(BREATH, Status.UNCERTAIN, 2))
    )
    assert result[BREATH].status == Status.UNCERTAIN


def test_uncertain_then_present_is_present():
    result = effective_facts(
        state_with(fact(BREATH, Status.UNCERTAIN, 1), fact(BREATH, Status.PRESENT, 2))
    )
    assert result[BREATH].status == Status.PRESENT


def test_repeated_absent_stays_absent():
    result = effective_facts(
        state_with(fact(BREATH, Status.ABSENT, 1), fact(BREATH, Status.ABSENT, 4))
    )
    assert result[BREATH].status == Status.ABSENT


# --------------------------------------------------------------------------
# Ordering
# --------------------------------------------------------------------------

def test_order_comes_from_turn_not_from_list_position():
    # Listed out of order: the turn-3 fact is the latest, so ABSENT wins.
    result = effective_facts(
        state_with(fact(BREATH, Status.ABSENT, 3), fact(BREATH, Status.UNCERTAIN, 1))
    )
    assert result[BREATH].status == Status.ABSENT


def test_same_turn_ties_are_broken_by_list_order():
    result = effective_facts(
        state_with(fact(BREATH, Status.UNCERTAIN, 2), fact(BREATH, Status.ABSENT, 2))
    )
    assert result[BREATH].status == Status.ABSENT


# --------------------------------------------------------------------------
# Rule 4: merging onset / severity / duration
# --------------------------------------------------------------------------

def test_later_onset_fills_an_earlier_unknown():
    result = effective_facts(
        state_with(
            fact(HEADACHE, Status.PRESENT, 2),
            fact(HEADACHE, Status.PRESENT, 4, onset=Onset.SUDDEN),
        )
    )
    assert result[HEADACHE].onset == Onset.SUDDEN


def test_later_unknown_does_not_erase_a_known_value():
    result = effective_facts(
        state_with(
            fact(HEADACHE, Status.PRESENT, 2, onset=Onset.SUDDEN),
            fact(HEADACHE, Status.PRESENT, 4),
        )
    )
    assert result[HEADACHE].onset == Onset.SUDDEN


def test_later_known_value_replaces_an_earlier_known_value():
    result = effective_facts(
        state_with(
            fact(HEADACHE, Status.PRESENT, 2, onset=Onset.GRADUAL),
            fact(HEADACHE, Status.PRESENT, 4, onset=Onset.SUDDEN),
        )
    )
    assert result[HEADACHE].onset == Onset.SUDDEN


def test_each_attribute_is_merged_separately():
    result = effective_facts(
        state_with(
            fact(HEADACHE, Status.PRESENT, 1, severity=Severity.SEVERE),
            fact(HEADACHE, Status.PRESENT, 2, onset=Onset.SUDDEN),
            fact(HEADACHE, Status.PRESENT, 3, duration=Duration.UNDER_1H),
        )
    )
    merged = result[HEADACHE]
    assert merged.severity == Severity.SEVERE
    assert merged.onset == Onset.SUDDEN
    assert merged.duration == Duration.UNDER_1H


def test_attributes_of_losing_facts_do_not_leak_in():
    # The absent fact lost, so its onset must not contaminate the present one.
    result = effective_facts(
        state_with(
            fact(HEADACHE, Status.PRESENT, 1, onset=Onset.GRADUAL),
            fact(HEADACHE, Status.ABSENT, 2, onset=Onset.SUDDEN),
        )
    )
    assert result[HEADACHE].status == Status.PRESENT
    assert result[HEADACHE].onset == Onset.GRADUAL


def test_unknown_stays_unknown_when_nothing_is_known():
    result = effective_facts(state_with(fact(HEADACHE, Status.PRESENT, 1)))
    assert result[HEADACHE].onset == Onset.UNKNOWN
    assert result[HEADACHE].severity == Severity.UNKNOWN
    assert result[HEADACHE].duration == Duration.UNKNOWN


# --------------------------------------------------------------------------
# Evidence and turn of the merged fact
# --------------------------------------------------------------------------

def test_evidence_comes_from_the_earliest_contributing_fact():
    # The first fact holds the patient's own words; the later one is just "yes".
    result = effective_facts(
        state_with(
            fact(BREATH, Status.PRESENT, 1, evidence="ma najamch netnaffes"),
            fact(BREATH, Status.PRESENT, 3, evidence="yes"),
        )
    )
    assert result[BREATH].evidence == "ma najamch netnaffes"


def test_turn_is_the_latest_contributing_turn():
    result = effective_facts(
        state_with(fact(BREATH, Status.PRESENT, 1), fact(BREATH, Status.PRESENT, 3))
    )
    assert result[BREATH].turn == 3


def test_evidence_of_a_losing_fact_is_never_used():
    result = effective_facts(
        state_with(
            fact(BREATH, Status.ABSENT, 1, evidence="no breathing problems"),
            fact(BREATH, Status.PRESENT, 3, evidence="I can't breathe"),
        )
    )
    assert result[BREATH].evidence == "I can't breathe"


# --------------------------------------------------------------------------
# Purity
# --------------------------------------------------------------------------

def test_input_state_is_not_modified():
    state = state_with(
        fact(HEADACHE, Status.PRESENT, 2),
        fact(HEADACHE, Status.PRESENT, 4, onset=Onset.SUDDEN),
        fact(BREATH, Status.ABSENT, 1),
    )
    snapshot = state.model_copy(deep=True)
    effective_facts(state)
    assert state == snapshot
    assert [f.turn for f in state.facts] == [2, 4, 1]   # list order untouched
