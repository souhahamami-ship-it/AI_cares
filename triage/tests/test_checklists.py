"""Tests for checklists.py (layer 1, step 4).

Run from the folder that contains schema.py and checklists.py:
    pytest test_checklists.py -v
"""

import copy
import json

import pytest
from pydantic import ValidationError

from checklists import (
    DEFAULT_CHECKLISTS_PATH,
    REQUIRED_PRIORITY,
    Attribute,
    ChecklistItem,
    ChecklistSet,
    _active_checklists,
    _is_resolved,
    checklist_done,
    load_checklists,
    next_item,
)
from schema import Duration, Fact, FactName, Onset, Severity, Source, Status

N = FactName


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def fact(name, status=Status.PRESENT, **details):
    """Build a valid Fact. details: onset=..., severity=..., duration=..."""
    return Fact(name=name, status=status, evidence="test", source=Source.CHAT, turn=0, **details)


def facts_of(*facts):
    """The dict that effective_facts() would return: one fact per name."""
    return {f.name: f for f in facts}


@pytest.fixture(scope="module")
def cs():
    return load_checklists()


def drain(cs, facts, asked=None):
    """Ask every question in order, return the list of question ids."""
    asked = list(asked or [])
    order = []
    while (item := next_item(cs, facts, asked)) is not None:
        order.append(item.question_id)
        asked.append(item.question_id)
    return order


# --------------------------------------------------------------------------
# loader and validation
# --------------------------------------------------------------------------

def test_default_file_loads(cs):
    assert len(cs.checklists) > 0


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checklists(tmp_path / "nope.json")


def test_broken_json_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_checklists(bad)


@pytest.fixture
def raw():
    with open(DEFAULT_CHECKLISTS_PATH, encoding="utf-8") as f:
        return json.load(f)


def _rejects(raw, mutate):
    data = copy.deepcopy(raw)
    mutate(data)
    with pytest.raises(ValidationError):
        ChecklistSet.model_validate(data)


def test_rejects_presence_question_on_the_trigger(raw):
    _rejects(raw, lambda d: d["checklists"][0]["items"].append(
        {"fact": d["checklists"][0]["trigger"], "priority": 1}))


def test_rejects_attribute_question_on_another_fact(raw):
    _rejects(raw, lambda d: d["checklists"][0]["items"].append(
        {"fact": "fever", "attribute": "onset", "priority": 1}))


def test_rejects_other_complaint_checklist(raw):
    _rejects(raw, lambda d: d["checklists"].append(
        {"trigger": "other_complaint", "items": [{"fact": "fever", "priority": 1}]}))


def test_rejects_duplicate_trigger(raw):
    _rejects(raw, lambda d: d["checklists"].append(copy.deepcopy(d["checklists"][0])))


def test_rejects_duplicate_question_in_one_checklist(raw):
    _rejects(raw, lambda d: d["checklists"][0]["items"].append(
        copy.deepcopy(d["checklists"][0]["items"][0])))


def test_rejects_unknown_fact_name(raw):
    _rejects(raw, lambda d: d["checklists"][0]["items"].append(
        {"fact": "tummy_thing", "priority": 1}))


def test_rejects_priority_zero(raw):
    _rejects(raw, lambda d: d["checklists"][0]["items"][0].update({"priority": 0}))


def test_rejects_extra_key(raw):
    _rejects(raw, lambda d: d["checklists"][0]["items"][0].update({"typo": 1}))


def test_rejects_empty_items(raw):
    _rejects(raw, lambda d: d["checklists"][0].update({"items": []}))


# --------------------------------------------------------------------------
# ChecklistItem
# --------------------------------------------------------------------------

def test_question_id_and_key():
    presence = ChecklistItem(fact=N.COLD_SWEAT, priority=2)
    attribute = ChecklistItem(fact=N.HEADACHE, attribute=Attribute.ONSET, priority=1)
    assert presence.question_id == "cold_sweat"
    assert attribute.question_id == "headache.onset"
    assert presence.question_key == "question_cold_sweat"
    assert attribute.question_key == "question_headache_onset"


# --------------------------------------------------------------------------
# _active_checklists
# --------------------------------------------------------------------------

def test_absent_trigger_does_not_activate(cs):
    assert _active_checklists(cs, facts_of(fact(N.HEADACHE, Status.ABSENT))) == []


def test_uncertain_trigger_does_not_activate(cs):
    assert _active_checklists(cs, facts_of(fact(N.HEADACHE, Status.UNCERTAIN))) == []


def test_present_trigger_activates(cs):
    active = _active_checklists(cs, facts_of(fact(N.HEADACHE)))
    assert [c.trigger for c in active] == [N.HEADACHE]


def test_supporting_sign_can_be_a_trigger(cs):
    active = _active_checklists(cs, facts_of(fact(N.FACE_DROOPING)))
    assert [c.trigger for c in active] == [N.FACE_DROOPING]


def test_trigger_without_checklist_is_ignored(cs):
    assert _active_checklists(cs, facts_of(fact(N.OTHER_COMPLAINT))) == []


def test_active_checklists_keep_file_order(cs):
    file_order = [c.trigger for c in cs.checklists]
    facts = facts_of(fact(N.COUGH_OR_COLD), fact(N.HEADACHE), fact(N.CHEST_PAIN))
    active = [c.trigger for c in _active_checklists(cs, facts)]
    assert active == [t for t in file_order if t in active]
    assert set(active) == {N.COUGH_OR_COLD, N.HEADACHE, N.CHEST_PAIN}


# --------------------------------------------------------------------------
# _is_resolved
# --------------------------------------------------------------------------

PRESENCE = ChecklistItem(fact=N.BREATHING_DIFFICULTY, priority=1)
ONSET = ChecklistItem(fact=N.HEADACHE, attribute=Attribute.ONSET, priority=1)


def test_asked_question_is_resolved_even_without_a_fact():
    assert _is_resolved(PRESENCE, {}, ["breathing_difficulty"]) is True
    assert _is_resolved(ONSET, {}, ["headache.onset"]) is True


def test_missing_fact_is_not_resolved():
    assert _is_resolved(PRESENCE, {}, []) is False
    assert _is_resolved(ONSET, {}, []) is False


@pytest.mark.parametrize("status", [Status.PRESENT, Status.ABSENT, Status.UNCERTAIN])
def test_presence_item_resolved_by_any_status(status):
    facts = facts_of(fact(N.BREATHING_DIFFICULTY, status))
    assert _is_resolved(PRESENCE, facts, []) is True


def test_attribute_item_unknown_is_not_resolved():
    assert _is_resolved(ONSET, facts_of(fact(N.HEADACHE)), []) is False


def test_attribute_item_known_is_resolved():
    facts = facts_of(fact(N.HEADACHE, onset=Onset.SUDDEN))
    assert _is_resolved(ONSET, facts, []) is True


def test_other_attribute_does_not_resolve_this_one():
    facts = facts_of(fact(N.HEADACHE, severity=Severity.SEVERE))   # onset still unknown
    assert _is_resolved(ONSET, facts, []) is False


# --------------------------------------------------------------------------
# checklist_done
# --------------------------------------------------------------------------

def test_done_false_when_nothing_known(cs):                       # vague message
    assert checklist_done(cs, {}, []) is False


def test_done_false_when_only_absent_facts(cs):
    assert checklist_done(cs, facts_of(fact(N.CHEST_PAIN, Status.ABSENT)), []) is False


def test_done_false_with_unresolved_required_items(cs):
    assert checklist_done(cs, facts_of(fact(N.HEADACHE)), []) is False


def test_done_false_when_complaint_has_no_checklist(cs):
    facts = facts_of(fact(N.OTHER_COMPLAINT))
    assert checklist_done(cs, facts, []) is False


def test_other_complaint_blocks_an_otherwise_finished_checklist(cs):
    finished = [
        fact(N.COUGH_OR_COLD),
        fact(N.BREATHING_DIFFICULTY, Status.ABSENT),
        fact(N.CHEST_PAIN, Status.ABSENT),
        fact(N.FEVER, Status.ABSENT),
    ]
    assert checklist_done(cs, facts_of(*finished), []) is True
    assert checklist_done(cs, facts_of(*finished, fact(N.OTHER_COMPLAINT)), []) is False


def test_headache_all_no_is_done(cs):                              # README test 6
    facts = facts_of(
        fact(N.HEADACHE, onset=Onset.GRADUAL, severity=Severity.MILD),
        fact(N.FEVER, Status.ABSENT),
        fact(N.NECK_STIFFNESS, Status.ABSENT),
        fact(N.CONFUSION, Status.ABSENT),
        fact(N.VISION_CHANGE, Status.ABSENT),
    )
    assert checklist_done(cs, facts, []) is True


def test_asked_questions_count_even_without_facts(cs):
    facts = facts_of(fact(N.FEVER))
    assert checklist_done(cs, facts, []) is False
    assert checklist_done(cs, facts, ["confusion", "neck_stiffness"]) is True


def test_done_returns_a_real_bool(cs):
    assert checklist_done(cs, {}, []) is False
    assert checklist_done(cs, facts_of(fact(N.FEVER)), ["confusion", "neck_stiffness"]) is True


def test_every_checklist_can_be_finished(cs):
    """For each checklist: trigger only -> not done; everything answered -> done."""
    for checklist in cs.checklists:
        trigger_only = facts_of(
            fact(checklist.trigger, onset=Onset.UNKNOWN, severity=Severity.UNKNOWN,
                 duration=Duration.UNKNOWN)
        )
        assert checklist_done(cs, trigger_only, []) is False, checklist.trigger

        answered = {
            checklist.trigger: fact(
                checklist.trigger, onset=Onset.GRADUAL,
                severity=Severity.MILD, duration=Duration.UNDER_1H,
            )
        }
        for item in checklist.items:
            if item.attribute is None:
                answered[item.fact] = fact(item.fact, Status.ABSENT)
        assert checklist_done(cs, answered, []) is True, checklist.trigger
        assert next_item(cs, answered, []) is None, checklist.trigger


# --------------------------------------------------------------------------
# next_item
# --------------------------------------------------------------------------

def test_next_item_none_when_nothing_active(cs):                   # vague message
    assert next_item(cs, {}, []) is None


def test_next_item_first_is_priority_one(cs):
    item = next_item(cs, facts_of(fact(N.HEADACHE)), [])
    assert item.question_id == "headache.onset"
    assert item.priority == 1


def test_headache_question_order(cs):
    assert drain(cs, facts_of(fact(N.HEADACHE))) == [
        "headache.onset", "headache.severity",
        "fever", "neck_stiffness", "confusion", "vision_change",
    ]


def test_priority_one_comes_before_priority_two_across_complaints(cs):
    facts = facts_of(fact(N.CHEST_PAIN), fact(N.HEADACHE))
    asked, priorities = [], []
    while (item := next_item(cs, facts, asked)) is not None:
        priorities.append(item.priority)
        asked.append(item.question_id)
    assert priorities == sorted(priorities)
    assert priorities[0] == 1


def test_ties_follow_file_order(cs):
    facts = facts_of(fact(N.CHEST_PAIN), fact(N.HEADACHE))        # chest_pain is first in the file
    assert next_item(cs, facts, []).question_id == "breathing_difficulty"


def test_asked_question_is_never_returned_again(cs):
    facts = facts_of(fact(N.FEVER))
    assert next_item(cs, facts, ["confusion"]).question_id == "neck_stiffness"


def test_known_fact_is_not_asked_again(cs):
    facts = facts_of(fact(N.FEVER), fact(N.CONFUSION, Status.ABSENT))
    assert next_item(cs, facts, []).question_id == "neck_stiffness"


def test_negation_is_respected(cs):                                # README test 3
    facts = facts_of(
        fact(N.COUGH_OR_COLD),
        fact(N.CHEST_PAIN, Status.ABSENT),
    )
    assert "chest_pain" not in drain(cs, facts)


def test_shared_question_is_asked_once(cs):
    """cough_or_cold and chest_pain both ask about breathing_difficulty."""
    facts = facts_of(fact(N.COUGH_OR_COLD), fact(N.CHEST_PAIN))
    assert drain(cs, facts).count("breathing_difficulty") == 1


def test_stroke_sign_asks_about_onset(cs):
    assert next_item(cs, facts_of(fact(N.FACE_DROOPING)), []).question_id == "face_drooping.onset"


def test_next_item_returns_none_when_everything_is_resolved(cs):
    facts = facts_of(fact(N.FEVER), fact(N.CONFUSION, Status.ABSENT),
                     fact(N.NECK_STIFFNESS, Status.ABSENT))
    assert next_item(cs, facts, []) is None


# --------------------------------------------------------------------------
# purity: the functions must not modify their arguments
# --------------------------------------------------------------------------

def test_functions_do_not_modify_arguments(cs):
    facts = facts_of(fact(N.HEADACHE), fact(N.FEVER))
    asked = ["headache.onset"]
    facts_before, asked_before = dict(facts), list(asked)
    checklist_done(cs, facts, asked)
    next_item(cs, facts, asked)
    _active_checklists(cs, facts)
    assert facts == facts_before
    assert asked == asked_before


def test_required_priority_is_a_sane_number():
    assert REQUIRED_PRIORITY >= 1