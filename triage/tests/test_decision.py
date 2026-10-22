"""Tests for decision.py (layer 1, step 3).

Run from the project root:   pytest -q tests/test_decision.py

The decision policy takes the rules that fired (from the matcher) and decides
the level. These tests build RuleMatch objects by hand: no facts, no
patient, no rules.json. That is the point of keeping the policy separate.

Tip while you build, one group at a time:
    pytest -q tests/test_decision.py -k "critical" -x --tb=short
    pytest -q tests/test_decision.py -k "high_only" -x --tb=short
    pytest -q tests/test_decision.py -k "nothing_fired" -x --tb=short
    pytest -q tests/test_decision.py -x --tb=short
"""

import dataclasses

import pytest

from decision import DEFAULT_MAX_QUESTIONS, Decision, Level, Reason, decide
from matcher import RuleMatch
from rules import Rule, RuleSeverity


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def make_match(severity: str, rule_id: str) -> RuleMatch:
    data = {
        "id": rule_id,
        "severity": severity,
        "description": f"test rule {rule_id}",
        "when": {"fact": "fever"},
        "reason_key": f"reason_{rule_id}",
    }
    if severity == "critical":
        data["advice_key"] = "advice_test"
    return RuleMatch(rule=Rule.model_validate(data), evidence=())


def critical(rule_id="crit") -> RuleMatch:
    return make_match("critical", rule_id)


def high(rule_id="hi") -> RuleMatch:
    return make_match("high", rule_id)


def ids(decision: Decision) -> list:
    return [m.rule.id for m in decision.matches]


# --------------------------------------------------------------------------
# The vocabulary of the policy
# --------------------------------------------------------------------------

def test_levels_have_the_names_used_in_the_design():
    assert {level.value for level in Level} == {"EMERGENCY", "HIGH", "LOW"}


def test_default_question_limit_is_six():
    assert DEFAULT_MAX_QUESTIONS == 6


# --------------------------------------------------------------------------
# A critical rule fired
# --------------------------------------------------------------------------

def test_critical_rule_gives_a_final_emergency():
    d = decide([critical("c1")], checklist_done=True, questions_asked=0)
    assert d.level == Level.EMERGENCY
    assert d.final is True
    assert d.reason == Reason.CRITICAL_RULE
    assert ids(d) == ["c1"]


def test_critical_rule_is_final_even_when_the_checklist_is_not_done():
    d = decide([critical()], checklist_done=False, questions_asked=0)
    assert d.level == Level.EMERGENCY
    assert d.final is True


def test_critical_rule_is_final_when_the_question_limit_is_reached():
    d = decide([critical()], checklist_done=False, questions_asked=6)
    assert d.level == Level.EMERGENCY
    assert d.final is True


def test_critical_beats_high_and_only_critical_matches_are_kept():
    d = decide(
        [high("h1"), critical("c1"), high("h2"), critical("c2")],
        checklist_done=False,
        questions_asked=2,
    )
    assert d.level == Level.EMERGENCY
    assert d.reason == Reason.CRITICAL_RULE
    assert ids(d) == ["c1", "c2"]          # supporting matches only, in order


# --------------------------------------------------------------------------
# Only high rules fired
# --------------------------------------------------------------------------

def test_high_only_with_checklist_done_is_a_final_high():
    d = decide([high("h1")], checklist_done=True, questions_asked=3)
    assert d.level == Level.HIGH
    assert d.final is True
    assert d.reason == Reason.HIGH_RULE
    assert ids(d) == ["h1"]


def test_high_only_with_checklist_not_done_is_provisional():
    # A critical rule could still appear once the red-flag questions are answered.
    d = decide([high("h1")], checklist_done=False, questions_asked=1)
    assert d.level == Level.HIGH
    assert d.final is False
    assert d.reason == Reason.HIGH_RULE


def test_high_only_becomes_final_when_the_question_limit_is_reached():
    d = decide([high("h1")], checklist_done=False, questions_asked=6)
    assert d.level == Level.HIGH
    assert d.final is True
    assert d.reason == Reason.HIGH_RULE


def test_several_high_rules_are_all_kept_in_order():
    d = decide([high("h1"), high("h2"), high("h3")], checklist_done=True, questions_asked=2)
    assert ids(d) == ["h1", "h2", "h3"]


# --------------------------------------------------------------------------
# Nothing fired
# --------------------------------------------------------------------------

def test_nothing_fired_and_checklist_done_is_a_final_low():
    d = decide([], checklist_done=True, questions_asked=3)
    assert d.level == Level.LOW
    assert d.final is True
    assert d.reason == Reason.NOTHING_FIRED
    assert d.matches == ()


def test_nothing_fired_and_checklist_not_done_means_keep_asking():
    d = decide([], checklist_done=False, questions_asked=2)
    assert d.level is None
    assert d.final is False
    assert d.reason == Reason.NEED_MORE_INFORMATION
    assert d.matches == ()


def test_nothing_fired_before_any_question_means_keep_asking():
    d = decide([], checklist_done=False, questions_asked=0)
    assert d.level is None
    assert d.final is False


def test_nothing_fired_at_the_limit_with_unfinished_checklist_defaults_to_high():
    # The cautious default: not enough information to rule a problem out.
    d = decide([], checklist_done=False, questions_asked=6)
    assert d.level == Level.HIGH
    assert d.final is True
    assert d.reason == Reason.INSUFFICIENT_INFORMATION
    assert d.matches == ()


def test_nothing_fired_with_checklist_done_beats_the_question_limit():
    # All the red-flag questions were answered and nothing fired: that is LOW,
    # even if the number of questions happens to equal the limit.
    d = decide([], checklist_done=True, questions_asked=6)
    assert d.level == Level.LOW
    assert d.reason == Reason.NOTHING_FIRED


# --------------------------------------------------------------------------
# The question limit
# --------------------------------------------------------------------------

@pytest.mark.parametrize("asked, reached", [(0, False), (5, False), (6, True), (7, True)])
def test_default_limit_boundary(asked, reached):
    d = decide([], checklist_done=False, questions_asked=asked)
    assert d.final is reached


def test_custom_limit_is_respected():
    assert decide([], checklist_done=False, questions_asked=2, max_questions=3).final is False
    assert decide([], checklist_done=False, questions_asked=3, max_questions=3).final is True


def test_negative_question_count_is_rejected():
    with pytest.raises(ValueError):
        decide([], checklist_done=False, questions_asked=-1)


@pytest.mark.parametrize("bad_limit", [0, -3])
def test_limit_below_one_is_rejected(bad_limit):
    with pytest.raises(ValueError):
        decide([], checklist_done=False, questions_asked=0, max_questions=bad_limit)


# --------------------------------------------------------------------------
# The shape of the result
# --------------------------------------------------------------------------

def test_matches_are_returned_as_a_tuple():
    d = decide([critical()], checklist_done=True, questions_asked=0)
    assert isinstance(d.matches, tuple)


def test_decision_is_immutable():
    d = decide([critical()], checklist_done=True, questions_asked=0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.level = Level.LOW


def test_accepts_any_sequence_of_matches():
    assert decide((critical(),), checklist_done=True, questions_asked=0).level == Level.EMERGENCY


def test_inputs_are_not_modified():
    matches = [high("h1"), critical("c1")]
    snapshot = list(matches)
    decide(matches, checklist_done=False, questions_asked=1)
    assert matches == snapshot


def test_decide_is_deterministic():
    matches = [critical("c1"), high("h1")]
    first = decide(matches, checklist_done=False, questions_asked=2)
    second = decide(matches, checklist_done=False, questions_asked=2)
    assert first == second


# --------------------------------------------------------------------------
# With the real matcher output of the chest pain example
# --------------------------------------------------------------------------

def test_the_chest_pain_example_is_a_provisional_high():
    # Only "chest_pain_any" fired (high). The breathing and cold-sweat
    # questions have not been asked, so the decision is not final yet.
    d = decide([high("chest_pain_any")], checklist_done=False, questions_asked=1)
    assert (d.level, d.final) == (Level.HIGH, False)


def test_the_chest_pain_with_cold_sweat_example_is_an_emergency():
    d = decide(
        [critical("chest_pain_with_cold_sweat_or_radiation"), high("chest_pain_any")],
        checklist_done=False,
        questions_asked=2,
    )
    assert (d.level, d.final) == (Level.EMERGENCY, True)
    assert ids(d) == ["chest_pain_with_cold_sweat_or_radiation"]


def test_rule_severity_is_what_decides_not_the_rule_name():
    # A rule called "critical_looking" but with severity high must not trigger EMERGENCY.
    m = make_match("high", "critical_looking")
    assert m.rule.severity == RuleSeverity.HIGH
    assert decide([m], checklist_done=True, questions_asked=0).level == Level.HIGH
