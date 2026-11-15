"""Tests for questions.py (layer 1, step 7).

Run from the folder that contains schema.py, effective_facts.py, checklists.py,
answers.py, decision.py and questions.py:
    pytest test_questions.py -v

(Needs the step 6 schema changes: Attribute in schema.py and
PendingQuestion.attribute.)
"""

import pytest

from answers import apply_short_answer, load_short_answers
from checklists import checklist_done, load_checklists
from decision import Level, Reason, decide
from effective_facts import effective_facts
from questions import (
    OPEN_AGAIN_KEY,
    OPEN_QUESTION_KEY,
    NextQuestion,
    _count_open_questions,
    all_question_keys,
    ask_next,
)
from schema import (
    Attribute,
    CaseState,
    Fact,
    FactName,
    Language,
    Onset,
    PatientInfo,
    PendingQuestion,
    Source,
    Status,
)

N = FactName


@pytest.fixture(scope="module")
def cs():
    return load_checklists()


@pytest.fixture(scope="module")
def lookup():
    return load_short_answers()


def make_fact(name, status=Status.PRESENT, turn=0, **details):
    return Fact(name=name, status=status, evidence="test", source=Source.CHAT,
                turn=turn, **details)


def headache_state(**kw):
    return CaseState(facts=[make_fact(N.HEADACHE)], **kw)


# --------------------------------------------------------------------------
# all_question_keys (complete in the skeleton, still worth a test)
# --------------------------------------------------------------------------

def test_all_question_keys_contains_open_and_checklist_keys(cs):
    keys = all_question_keys(cs)
    assert OPEN_QUESTION_KEY in keys
    assert OPEN_AGAIN_KEY in keys
    assert "question_headache_onset" in keys
    assert "question_cold_sweat" in keys


def test_all_question_keys_are_unique_template_names(cs):
    keys = all_question_keys(cs)
    assert all(k.startswith("question_") for k in keys)
    assert all(" " not in k and "." not in k for k in keys)


# --------------------------------------------------------------------------
# _count_open_questions
# --------------------------------------------------------------------------

@pytest.mark.parametrize("asked, expected", [
    ([], 0),
    (["fever"], 0),
    (["open.1"], 1),
    (["fever", "open.1", "open.2"], 2),
    (["open.1", "headache.onset", "open.2", "open.3"], 3),
])
def test_count_open_questions(asked, expected):
    assert _count_open_questions(asked) == expected


# --------------------------------------------------------------------------
# ask_next: a checklist question
# --------------------------------------------------------------------------

def test_attribute_question(cs):
    new, question = ask_next(headache_state(), cs, turn=3)
    assert question.key == "question_headache_onset"
    assert question.pending.question_id == "headache.onset"
    assert question.pending.target == N.HEADACHE
    assert question.pending.attribute == Attribute.ONSET
    assert question.pending.asked_at_turn == 3
    assert new.asked_questions == ["headache.onset"]


def test_presence_question(cs):
    state = CaseState(facts=[make_fact(N.FEVER)])
    new, question = ask_next(state, cs, turn=1)
    assert question.key == "question_confusion"
    assert question.pending.question_id == "confusion"
    assert question.pending.target == N.CONFUSION
    assert question.pending.attribute is None
    assert question.pending.yes_status == Status.PRESENT      # defaults kept
    assert question.pending.no_status == Status.ABSENT


def test_state_and_result_share_the_same_pending_question(cs):
    new, question = ask_next(headache_state(), cs, turn=1)
    assert new.pending_question == question.pending
    assert question.pending is not None


def test_already_asked_question_is_skipped(cs):
    state = headache_state(asked_questions=["headache.onset"])
    _, question = ask_next(state, cs, turn=2)
    assert question.pending.question_id == "headache.severity"


def test_already_known_fact_is_not_asked(cs):
    state = CaseState(facts=[make_fact(N.FEVER), make_fact(N.CONFUSION, Status.ABSENT)])
    _, question = ask_next(state, cs, turn=2)
    assert question.pending.question_id == "neck_stiffness"


def test_a_new_question_replaces_a_stale_pending_question(cs):
    stale = PendingQuestion(question_id="fever", target=N.FEVER, asked_at_turn=1)
    state = headache_state(pending_question=stale, asked_questions=["fever"])
    new, question = ask_next(state, cs, turn=2)
    assert new.pending_question.question_id == "headache.onset"


def test_questions_asked_grows_by_exactly_one(cs):
    state = headache_state()
    new, _ = ask_next(state, cs, turn=1)
    assert state.questions_asked == 0
    assert new.questions_asked == 1


def test_checklist_questions_come_out_in_checklist_order_without_repeats(cs):
    state = headache_state()
    ids = []
    for turn in range(1, 7):
        state, question = ask_next(state, cs, turn=turn)
        ids.append(question.pending.question_id)
    assert ids == ["headache.onset", "headache.severity",
                   "fever", "neck_stiffness", "confusion", "vision_change"]


# --------------------------------------------------------------------------
# ask_next: the open question
# --------------------------------------------------------------------------

def test_vague_message_gets_the_open_question(cs):
    new, question = ask_next(CaseState(), cs, turn=1)
    assert question.key == OPEN_QUESTION_KEY
    assert question.pending is None
    assert new.pending_question is None
    assert new.asked_questions == ["open.1"]


def test_open_question_second_time_uses_the_other_wording(cs):
    state, first = ask_next(CaseState(), cs, turn=1)
    state, second = ask_next(state, cs, turn=2)
    state, third = ask_next(state, cs, turn=3)
    assert first.key == OPEN_QUESTION_KEY
    assert second.key == OPEN_AGAIN_KEY
    assert third.key == OPEN_AGAIN_KEY
    assert state.asked_questions == ["open.1", "open.2", "open.3"]


def test_other_complaint_gets_the_open_question(cs):
    state = CaseState(facts=[make_fact(N.OTHER_COMPLAINT)])
    new, question = ask_next(state, cs, turn=1)
    assert question.key == OPEN_QUESTION_KEY
    assert new.asked_questions == ["open.1"]


def test_open_question_clears_a_stale_pending_question(cs):
    stale = PendingQuestion(question_id="fever", target=N.FEVER, asked_at_turn=1)
    state = CaseState(pending_question=stale, asked_questions=["fever"])
    new, question = ask_next(state, cs, turn=2)
    assert question.pending is None
    assert new.pending_question is None


def test_checklist_questions_then_open_questions(cs):
    """After the checklist is exhausted, the open question takes over."""
    state = CaseState(facts=[make_fact(N.FEVER)])
    keys = []
    for turn in range(1, 5):
        state, question = ask_next(state, cs, turn=turn)
        keys.append(question.key)
    assert keys == ["question_confusion", "question_neck_stiffness",
                    OPEN_QUESTION_KEY, OPEN_AGAIN_KEY]


def test_ask_next_never_checks_the_limit(cs):
    """decide() owns the limit. ask_next keeps working past 6."""
    state = CaseState()
    for turn in range(1, 11):
        state, question = ask_next(state, cs, turn=turn)
    assert state.asked_questions == [f"open.{i}" for i in range(1, 11)]


# --------------------------------------------------------------------------
# purity: nothing else changes
# --------------------------------------------------------------------------

def test_input_state_is_not_modified(cs):
    state = headache_state(asked_questions=["fever"])
    before = state.model_copy(deep=True)
    ask_next(state, cs, turn=2)
    assert state == before


def test_everything_else_is_kept(cs):
    state = CaseState(
        patient=PatientInfo(age=40),
        facts=[make_fact(N.HEADACHE)],
        turn_count=4,
        language=Language.FR,
        intake_done=True,
    )
    new, _ = ask_next(state, cs, turn=4)
    assert new.patient.age == 40
    assert new.facts == state.facts
    assert new.turn_count == 4
    assert new.language == Language.FR
    assert new.intake_done is True


def test_next_question_is_immutable():
    question = NextQuestion(key="question_open", pending=None)
    with pytest.raises(Exception):
        question.key = "other"


# --------------------------------------------------------------------------
# the loop: step 7 (ask) + step 6 (read the answer)
# --------------------------------------------------------------------------

def test_ask_then_answer_completes_the_fact(cs, lookup):
    state = headache_state()
    state, question = ask_next(state, cs, turn=1)             # "did it start suddenly?"
    state = apply_short_answer(state, "yes", turn=2, lookup=lookup)
    headache = effective_facts(state)[N.HEADACHE]
    assert headache.onset == Onset.SUDDEN
    assert state.pending_question is None
    assert state.asked_questions == ["headache.onset"]         # still recorded as asked


def test_a_no_to_severity_still_counts_as_asked(cs, lookup):
    state = CaseState(facts=[make_fact(N.HEADACHE, onset=Onset.GRADUAL)])
    state, question = ask_next(state, cs, turn=1)
    assert question.pending.question_id == "headache.severity"
    state = apply_short_answer(state, "no", turn=2, lookup=lookup)
    _, next_question = ask_next(state, cs, turn=2)
    assert next_question.pending.question_id == "fever"        # moved on, not asked again


def test_questions_asked_includes_checklist_and_open_questions(cs):
    state = CaseState(facts=[make_fact(N.FEVER)])
    for turn in range(1, 5):
        state, _ = ask_next(state, cs, turn=turn)
    assert state.questions_asked == 4


# --------------------------------------------------------------------------
# README test 8: a vague patient ends in HIGH after the limit
# --------------------------------------------------------------------------

def test_vague_patient_ends_in_high_after_six_questions(cs):
    state = CaseState()
    for turn in range(1, 6):
        state, _ = ask_next(state, cs, turn=turn)
        decision = decide([], checklist_done=checklist_done(cs, effective_facts(state), state.asked_questions),
                          questions_asked=state.questions_asked)
        assert decision.level is None and decision.final is False     # still asking
    state, _ = ask_next(state, cs, turn=6)
    decision = decide([], checklist_done=checklist_done(cs, effective_facts(state), state.asked_questions),
                      questions_asked=state.questions_asked)
    assert state.questions_asked == 6
    assert decision.level == Level.HIGH
    assert decision.final is True
    assert decision.reason == Reason.INSUFFICIENT_INFORMATION


def test_other_complaint_also_ends_in_high(cs):
    state = CaseState(facts=[make_fact(N.OTHER_COMPLAINT)])
    for turn in range(1, 7):
        state, _ = ask_next(state, cs, turn=turn)
    decision = decide([], checklist_done=checklist_done(cs, effective_facts(state), state.asked_questions),
                      questions_asked=state.questions_asked)
    assert decision.level == Level.HIGH
    assert decision.reason == Reason.INSUFFICIENT_INFORMATION