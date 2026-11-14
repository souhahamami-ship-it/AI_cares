"""Tests for answers.py (layer 1, step 6).

Run from the folder that contains schema.py, effective_facts.py and answers.py:
    pytest test_answers.py -v
"""

import copy
import json

import pytest
from pydantic import ValidationError

from answers import (
    DEFAULT_SHORT_ANSWERS_PATH,
    Answer,
    ShortAnswerFile,
    apply_short_answer,
    build_lookup,
    classify,
    facts_from_answer,
    load_short_answers,
    normalize,
)
from effective_facts import effective_facts
from schema import (
    Attribute,
    CaseState,
    Duration,
    Experiencer,
    Fact,
    FactName,
    Onset,
    PatientInfo,
    PendingQuestion,
    Severity,
    Source,
    Status,
)

N = FactName


@pytest.fixture(scope="module")
def lookup():
    return load_short_answers()


def pending(target=N.BREATHING_DIFFICULTY, attribute=None, **kw):
    question_id = target.value if attribute is None else f"{target.value}.{attribute.value}"
    return PendingQuestion(question_id=question_id, target=target, attribute=attribute,
                           asked_at_turn=1, **kw)


def make_fact(name=N.HEADACHE, status=Status.PRESENT, turn=0, **details):
    return Fact(name=name, status=status, evidence="my head hurts", source=Source.CHAT,
                turn=turn, **details)


# --------------------------------------------------------------------------
# schema changes
# --------------------------------------------------------------------------

def test_attribute_enum_lives_in_schema():
    assert {a.value for a in Attribute} == {"onset", "severity", "duration"}


def test_pending_question_attribute_defaults_to_none():
    assert pending().attribute is None


def test_pending_question_accepts_an_attribute():
    assert pending(N.HEADACHE, Attribute.ONSET).attribute == Attribute.ONSET


# --------------------------------------------------------------------------
# normalize
# --------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("  Yes!!  ", "yes"),
    ("YESSSS", "yes"),
    ("Oui.", "oui"),
    ("laaaa", "la"),
    ("نعم؟", "نعم"),
    ("لَا", "لا"),                    # with a diacritic
    ("إيه", "ايه"),                   # hamza dropped
    ("peut-être", "peut etre"),
    ("don't", "dont"),
    ("a   b", "a b"),
    ("ma na3refch", "ma na3refch"),   # the digit 3 (Arabizi) must survive
    ("", ""),
    ("!!!", ""),
    ("👍", ""),
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected


# --------------------------------------------------------------------------
# dictionary file
# --------------------------------------------------------------------------

def test_default_file_loads(lookup):
    assert len(lookup) > 0


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_short_answers(tmp_path / "nope.json")


def test_broken_json_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{ nope", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_short_answers(bad)


@pytest.fixture
def raw():
    with open(DEFAULT_SHORT_ANSWERS_PATH, encoding="utf-8") as f:
        return json.load(f)


def test_extra_key_rejected(raw):
    raw["typo"] = []
    with pytest.raises(ValidationError):
        ShortAnswerFile.model_validate(raw)


def test_empty_list_rejected(raw):
    raw["yes"] = []
    with pytest.raises(ValidationError):
        ShortAnswerFile.model_validate(raw)


def test_word_in_two_categories_rejected(raw):
    raw["no"].append("Yes!")                       # normalizes to "yes"
    with pytest.raises(ValueError):
        build_lookup(ShortAnswerFile.model_validate(raw))


def test_word_empty_after_normalization_rejected(raw):
    raw["yes"].append("!!!")
    with pytest.raises(ValueError):
        build_lookup(ShortAnswerFile.model_validate(raw))


def test_every_word_in_the_file_classifies_as_its_own_category(raw, lookup):
    """Round trip: nothing in the file is mis-filed or unreachable."""
    for category in ("yes", "no", "unsure"):
        for word in raw[category]:
            assert classify(word, lookup) == Answer(category), (category, word)


# --------------------------------------------------------------------------
# classify
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "yes", "Yes!", "YESSS", "y", "oui", "Oui.", "ouais", "ey", "Ey!", "iyeh",
    "نعم", "نعم؟", "ايه", "إيه",
])
def test_clear_yes(text, lookup):
    assert classify(text, lookup) == Answer.YES


@pytest.mark.parametrize("text", [
    "no", "No.", "non", "Nooo", "la", "laaa", "لا", "لَا", "لا!!",
])
def test_clear_no(text, lookup):
    assert classify(text, lookup) == Answer.NO


@pytest.mark.parametrize("text", [
    "maybe", "I don't know", "idk", "je ne sais pas", "peut-être", "ma na3refch", "لا أعرف",
])
def test_unsure(text, lookup):
    assert classify(text, lookup) == Answer.UNSURE


@pytest.mark.parametrize("text", [
    "", "   ", "!!!", "👍",
    "yes but only at night",          # nuance: the LLM's job
    "no, I mean yes",                 # must never be read as "no"
    "yes no",
    "my chest hurts",
    "ok",
])
def test_not_a_short_answer(text, lookup):
    assert classify(text, lookup) is None


# --------------------------------------------------------------------------
# facts_from_answer: presence questions
# --------------------------------------------------------------------------

def test_presence_yes():
    [f] = facts_from_answer(pending(), Answer.YES, " yes ", turn=3)
    assert (f.name, f.status) == (N.BREATHING_DIFFICULTY, Status.PRESENT)
    assert f.evidence == "yes"                  # stripped
    assert f.source == Source.CHAT
    assert f.turn == 3
    assert f.experiencer == Experiencer.PATIENT


def test_presence_no():
    [f] = facts_from_answer(pending(), Answer.NO, "la", turn=2)
    assert f.status == Status.ABSENT


def test_presence_unsure():
    [f] = facts_from_answer(pending(), Answer.UNSURE, "idk", turn=2)
    assert f.status == Status.UNCERTAIN


def test_inverted_question_uses_yes_and_no_status():
    """"Can you breathe normally?" -> yes means the difficulty is ABSENT."""
    q = pending(yes_status=Status.ABSENT, no_status=Status.PRESENT)
    [yes] = facts_from_answer(q, Answer.YES, "yes", turn=1)
    [no] = facts_from_answer(q, Answer.NO, "no", turn=1)
    assert yes.status == Status.ABSENT
    assert no.status == Status.PRESENT


def test_unsure_stays_uncertain_even_on_an_inverted_question():
    q = pending(yes_status=Status.ABSENT, no_status=Status.PRESENT)
    [f] = facts_from_answer(q, Answer.UNSURE, "maybe", turn=1)
    assert f.status == Status.UNCERTAIN


# --------------------------------------------------------------------------
# facts_from_answer: attribute questions
# --------------------------------------------------------------------------

def test_onset_yes_is_sudden():
    [f] = facts_from_answer(pending(N.HEADACHE, Attribute.ONSET), Answer.YES, "yes", turn=2)
    assert (f.name, f.status, f.onset) == (N.HEADACHE, Status.PRESENT, Onset.SUDDEN)


def test_onset_no_is_gradual():
    [f] = facts_from_answer(pending(N.HEADACHE, Attribute.ONSET), Answer.NO, "no", turn=2)
    assert (f.status, f.onset) == (Status.PRESENT, Onset.GRADUAL)


def test_severity_yes_is_severe():
    [f] = facts_from_answer(pending(N.HEADACHE, Attribute.SEVERITY), Answer.YES, "yes", turn=2)
    assert f.severity == Severity.SEVERE
    assert f.onset == Onset.UNKNOWN              # nothing else is touched


def test_severity_no_invents_nothing():
    assert facts_from_answer(pending(N.HEADACHE, Attribute.SEVERITY), Answer.NO, "no", turn=2) == []


def test_duration_yes_is_one_day_or_more():
    q = pending(N.VOMITING_OR_DIARRHEA, Attribute.DURATION)
    [f] = facts_from_answer(q, Answer.YES, "yes", turn=2)
    assert f.duration == Duration.D1_TO_7D


def test_duration_no_invents_nothing():
    q = pending(N.VOMITING_OR_DIARRHEA, Attribute.DURATION)
    assert facts_from_answer(q, Answer.NO, "no", turn=2) == []


@pytest.mark.parametrize("attribute", list(Attribute))
def test_attribute_unsure_learns_nothing(attribute):
    q = pending(N.HEADACHE, attribute)
    assert facts_from_answer(q, Answer.UNSURE, "idk", turn=2) == []


# --------------------------------------------------------------------------
# apply_short_answer
# --------------------------------------------------------------------------

def test_no_pending_question_returns_none(lookup):
    assert apply_short_answer(CaseState(), "yes", turn=1, lookup=lookup) is None


def test_not_a_short_answer_returns_none(lookup):
    state = CaseState(pending_question=pending())
    assert apply_short_answer(state, "yes but only at night", turn=1, lookup=lookup) is None


def test_yes_adds_a_fact_and_clears_the_pending_question(lookup):
    state = CaseState(pending_question=pending())
    new = apply_short_answer(state, "Yes!", turn=2, lookup=lookup)
    assert new.pending_question is None
    assert len(new.facts) == 1
    assert (new.facts[0].name, new.facts[0].status) == (N.BREATHING_DIFFICULTY, Status.PRESENT)
    assert new.facts[0].evidence == "Yes!"
    assert new.facts[0].turn == 2


def test_input_state_is_not_modified(lookup):
    state = CaseState(pending_question=pending())
    apply_short_answer(state, "yes", turn=2, lookup=lookup)
    assert state.facts == []
    assert state.pending_question is not None


def test_new_fact_goes_after_existing_facts(lookup):
    earlier = make_fact(N.CHEST_PAIN)
    state = CaseState(facts=[earlier], pending_question=pending())
    new = apply_short_answer(state, "no", turn=2, lookup=lookup)
    assert [f.name for f in new.facts] == [N.CHEST_PAIN, N.BREATHING_DIFFICULTY]
    assert new.facts[0] == earlier


def test_everything_else_is_kept(lookup):
    state = CaseState(
        patient=PatientInfo(age=40),
        turn_count=2,
        asked_questions=["breathing_difficulty"],
        intake_done=True,
        pending_question=pending(),
    )
    new = apply_short_answer(state, "yes", turn=2, lookup=lookup)
    assert new.patient.age == 40
    assert new.turn_count == 2
    assert new.asked_questions == ["breathing_difficulty"]     # this file never touches it
    assert new.intake_done is True


def test_attribute_no_without_a_value_still_clears_the_pending_question(lookup):
    state = CaseState(facts=[make_fact()], pending_question=pending(N.HEADACHE, Attribute.SEVERITY))
    new = apply_short_answer(state, "no", turn=2, lookup=lookup)
    assert new.pending_question is None
    assert len(new.facts) == 1                                  # nothing added


def test_darija_answer_works_end_to_end(lookup):
    state = CaseState(pending_question=pending())
    for word, status in [("ey", Status.PRESENT), ("la", Status.ABSENT),
                         ("ma na3refch", Status.UNCERTAIN), ("نعم", Status.PRESENT)]:
        new = apply_short_answer(state, word, turn=1, lookup=lookup)
        assert new.facts[0].status == status, word


# --------------------------------------------------------------------------
# link with effective_facts (step 1): the answer completes the earlier fact
# --------------------------------------------------------------------------

def test_onset_answer_completes_the_earlier_headache_fact(lookup):
    state = CaseState(
        facts=[make_fact(N.HEADACHE, turn=0)],                  # onset still unknown
        pending_question=pending(N.HEADACHE, Attribute.ONSET),
    )
    new = apply_short_answer(state, "yes", turn=1, lookup=lookup)
    headache = effective_facts(new)[N.HEADACHE]
    assert headache.status == Status.PRESENT
    assert headache.onset == Onset.SUDDEN
    assert headache.evidence == "my head hurts"                 # the patient's own words are kept


def test_present_beats_a_later_no(lookup):
    """"Actually I can't breathe" is not undone by a later "no"."""
    state = CaseState(
        facts=[make_fact(N.BREATHING_DIFFICULTY, turn=0)],
        pending_question=pending(),
    )
    new = apply_short_answer(state, "no", turn=1, lookup=lookup)
    assert effective_facts(new)[N.BREATHING_DIFFICULTY].status == Status.PRESENT