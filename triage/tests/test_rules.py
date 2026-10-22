"""Tests for rules.py (layer 1, step 2b).

Run from the project root:   pytest -q
"""

import copy
import json

import pytest
from pydantic import ValidationError

from rules import (
    DEFAULT_RULES_PATH,
    AllCondition,
    AnyCondition,
    FactCondition,
    PatientCondition,
    Rule,
    RuleSet,
    RuleSeverity,
    load_rules,
)
from schema import ChronicCondition, FactName, Onset, Severity, Status


# --------------------------------------------------------------------------
# Helpers: a tiny valid rule file that each test breaks in ONE way
# --------------------------------------------------------------------------

def rule_dict(**overrides) -> dict:
    data = {
        "id": "r1",
        "severity": "high",
        "description": "test rule",
        "when": {"fact": "fever"},
        "reason_key": "reason_r1",
    }
    data.update(overrides)
    return data


def ruleset_dict(*rules, meta=None) -> dict:
    return {
        "meta": meta if meta is not None else {"version": 1, "status": "test"},
        "rules": list(rules) if rules else [rule_dict()],
    }


def rule_by_id(ruleset: RuleSet, rule_id: str) -> Rule:
    return next(r for r in ruleset.rules if r.id == rule_id)


def fact_names_used(node) -> set:
    """All fact names mentioned anywhere in a condition tree."""
    if isinstance(node, FactCondition):
        return {node.fact}
    if isinstance(node, PatientCondition):
        return set()
    children = node.all_ if isinstance(node, AllCondition) else node.any_
    return set().union(*(fact_names_used(c) for c in children))


# --------------------------------------------------------------------------
# The real rules file
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_rules() -> RuleSet:
    return load_rules()


def test_default_path_points_at_an_existing_file():
    assert DEFAULT_RULES_PATH.name == "rules.json"
    assert DEFAULT_RULES_PATH.exists()


def test_real_rules_file_loads(real_rules):
    # 11 critical + 9 high. Update this number when you add or remove a rule.
    assert len(real_rules.rules) == 20
    assert sum(r.severity == RuleSeverity.CRITICAL for r in real_rules.rules) == 11
    assert sum(r.severity == RuleSeverity.HIGH for r in real_rules.rules) == 9


def test_every_critical_rule_has_advice_and_no_high_rule_does(real_rules):
    for rule in real_rules.rules:
        if rule.severity == RuleSeverity.CRITICAL:
            assert rule.advice_key
        else:
            assert rule.advice_key is None


def test_real_rule_ids_are_unique(real_rules):
    ids = [r.id for r in real_rules.rules]
    assert len(ids) == len(set(ids))


def test_stroke_rule_has_the_expected_structure(real_rules):
    rule = rule_by_id(real_rules, "stroke_signs_sudden")
    assert rule.severity == RuleSeverity.CRITICAL
    assert isinstance(rule.when, AnyCondition)
    assert len(rule.when.any_) == 3
    for child in rule.when.any_:
        assert isinstance(child, FactCondition)
        assert child.onset == [Onset.SUDDEN]
        assert child.status == Status.PRESENT


def test_nested_rule_parses_all_four_node_types(real_rules):
    rule = rule_by_id(real_rules, "persistent_vomiting_or_diarrhea_child_or_elderly")
    assert isinstance(rule.when, AllCondition)
    first, second, third = rule.when.all_
    assert isinstance(first, FactCondition)
    assert isinstance(second, AnyCondition)
    assert isinstance(third, AnyCondition)
    assert isinstance(third.any_[0], PatientCondition)
    assert third.any_[0].patient.age_max == 12
    assert third.any_[1].patient.age_min == 65


def test_blood_thinner_rule_uses_a_chronic_condition(real_rules):
    rule = rule_by_id(real_rules, "head_injury_on_blood_thinners")
    patient_leaf = rule.when.all_[1]
    assert isinstance(patient_leaf, PatientCondition)
    assert patient_leaf.patient.chronic_condition == ChronicCondition.BLOOD_THINNERS


def test_every_critical_rule_with_a_limit_has_a_high_fallback(real_rules):
    # Strict matching needs a looser twin where a critical rule depends on a
    # detail that may be unknown. These three are the ones we designed.
    ids = {r.id for r in real_rules.rules}
    assert {"stroke_signs_any_onset", "breathing_difficulty_any", "headache_sudden_or_severe"} <= ids
    assert rule_by_id(real_rules, "stroke_signs_any_onset").severity == RuleSeverity.HIGH


def test_vocabulary_names_never_used_by_a_rule_are_the_expected_ones(real_rules):
    used = set()
    for rule in real_rules.rules:
        used |= fact_names_used(rule.when)
    unused = set(FactName) - used
    # These end as LOW (nothing fired) or HIGH (insufficient information).
    assert unused == {
        FactName.COUGH_OR_COLD,
        FactName.MINOR_INJURY_OR_BURN,
        FactName.OTHER_COMPLAINT,
    }


def test_real_rules_round_trip_through_json(real_rules):
    dumped = real_rules.model_dump(by_alias=True, mode="json")
    assert RuleSet.model_validate(dumped) == real_rules


# --------------------------------------------------------------------------
# Condition nodes: defaults and shape
# --------------------------------------------------------------------------

def test_fact_leaf_defaults_to_present_with_no_limits():
    rule = Rule.model_validate(rule_dict(when={"fact": "headache"}))
    leaf = rule.when
    assert isinstance(leaf, FactCondition)
    assert leaf.status == Status.PRESENT
    assert leaf.onset is None and leaf.severity is None and leaf.duration is None


def test_fact_leaf_can_require_absent():
    rule = Rule.model_validate(rule_dict(when={"fact": "fever", "status": "absent"}))
    assert rule.when.status == Status.ABSENT


def test_limits_are_parsed_into_enum_lists():
    rule = Rule.model_validate(
        rule_dict(when={"fact": "headache", "onset": ["sudden"], "severity": ["severe", "moderate"]})
    )
    assert rule.when.onset == [Onset.SUDDEN]
    assert rule.when.severity == [Severity.SEVERE, Severity.MODERATE]


def test_all_and_any_use_their_json_keys():
    rule = Rule.model_validate(
        rule_dict(when={"all": [{"fact": "fever"}, {"any": [{"fact": "confusion"}, {"fact": "neck_stiffness"}]}]})
    )
    assert isinstance(rule.when, AllCondition)
    assert isinstance(rule.when.all_[1], AnyCondition)


# --------------------------------------------------------------------------
# Validation: every one of these must fail loudly
# --------------------------------------------------------------------------

def test_minimal_valid_file_is_accepted():
    RuleSet.model_validate(ruleset_dict())


def test_misspelled_fact_name_is_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(when={"fact": "chest_pian"})))


def test_misspelled_leaf_key_is_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(when={"fact": "headache", "onsett": ["sudden"]})))


def test_invalid_limit_value_is_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(when={"fact": "headache", "onset": ["fast"]})))


def test_empty_limit_list_is_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(when={"fact": "headache", "onset": []})))


def test_empty_all_is_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(when={"all": []})))


def test_empty_any_is_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(when={"any": []})))


def test_invalid_node_inside_a_nested_condition_is_rejected():
    bad = {"all": [{"fact": "fever"}, {"any": [{"fact": "not_a_fact"}]}]}
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(when=bad)))


def test_node_mixing_two_types_is_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(when={"fact": "fever", "all": [{"fact": "headache"}]})))


def test_patient_condition_without_any_limit_is_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(when={"patient": {}})))


def test_patient_age_min_above_age_max_is_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(when={"patient": {"age_min": 70, "age_max": 60}})))


@pytest.mark.parametrize(
    "limits",
    [
        {"age_min": -1},
        {"age_max": 500},
        {"sex": "robot"},
        {"chronic_condition": "cancer"},
        {"height": 180},
    ],
)
def test_invalid_patient_limits_are_rejected(limits):
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(when={"patient": limits})))


def test_valid_patient_limits_are_accepted():
    rule = Rule.model_validate(
        rule_dict(when={"patient": {"age_min": 65, "age_max": 120, "sex": "female", "chronic_condition": "diabetes"}})
    )
    assert rule.when.patient.age_min == 65


def test_critical_rule_without_advice_key_is_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(severity="critical")))


def test_critical_rule_with_advice_key_is_accepted():
    RuleSet.model_validate(ruleset_dict(rule_dict(severity="critical", advice_key="advice_x")))


def test_high_rule_with_advice_key_is_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(severity="high", advice_key="advice_x")))


def test_unknown_rule_severity_is_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(severity="moderate")))


@pytest.mark.parametrize("field", ["id", "description", "reason_key"])
def test_empty_text_fields_are_rejected(field):
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(**{field: ""})))


@pytest.mark.parametrize("field", ["id", "severity", "description", "when", "reason_key"])
def test_missing_required_rule_field_is_rejected(field):
    data = rule_dict()
    del data[field]
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(data))


def test_unknown_rule_field_is_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(weight=0.5)))


def test_duplicate_rule_ids_are_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate(ruleset_dict(rule_dict(), rule_dict()))


def test_empty_rule_list_is_rejected():
    with pytest.raises(ValidationError):
        RuleSet.model_validate({"meta": {"version": 1, "status": "test"}, "rules": []})


def test_missing_meta_is_rejected():
    data = ruleset_dict()
    del data["meta"]
    with pytest.raises(ValidationError):
        RuleSet.model_validate(data)


# --------------------------------------------------------------------------
# load_rules(): files, not just dictionaries
# --------------------------------------------------------------------------

def test_load_rules_reads_a_custom_file(tmp_path):
    path = tmp_path / "mini_rules.json"
    path.write_text(json.dumps(ruleset_dict()), encoding="utf-8")
    loaded = load_rules(path)
    assert [r.id for r in loaded.rules] == ["r1"]


def test_load_rules_accepts_a_string_path(tmp_path):
    path = tmp_path / "mini_rules.json"
    path.write_text(json.dumps(ruleset_dict()), encoding="utf-8")
    assert len(load_rules(str(path)).rules) == 1


def test_load_rules_reads_utf8_content(tmp_path):
    path = tmp_path / "mini_rules.json"
    data = ruleset_dict(rule_dict(description="douleur thoracique, \u0623\u0644\u0645 \u0641\u064a \u0627\u0644\u0635\u062f\u0631"))
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert "\u0623\u0644\u0645" in load_rules(path).rules[0].description


def test_load_rules_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_rules(tmp_path / "nope.json")


def test_load_rules_broken_json_raises(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"meta": ', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_rules(path)


def test_load_rules_invalid_content_raises(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(ruleset_dict(rule_dict(when={"fact": "chest_pian"}))), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_rules(path)


def test_validation_does_not_modify_the_input_dictionary():
    data = ruleset_dict()
    snapshot = copy.deepcopy(data)
    RuleSet.model_validate(data)
    assert data == snapshot
