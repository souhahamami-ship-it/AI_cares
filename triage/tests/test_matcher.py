"""Tests for matcher.py (layer 1, step 2c).

Run from the project root:   pytest -q tests/test_matcher.py

These tests only use the PUBLIC API: match_rules(...) and RuleMatch.
How you split the work into helper functions inside matcher.py is up to you.

Tip while you build: run one group at a time, in this order.
    pytest -q tests/test_matcher.py -k "fact_leaf"
    pytest -q tests/test_matcher.py -k "patient_leaf"
    pytest -q tests/test_matcher.py -k "all_node"
    pytest -q tests/test_matcher.py -k "any_node"
    pytest -q tests/test_matcher.py -k "evidence"
    pytest -q tests/test_matcher.py -k "match_rules"
    pytest -q tests/test_matcher.py -k "real_rules"
"""

import pytest

from matcher import RuleMatch, match_rules
from rules import RuleSet, RuleSeverity, load_rules
from schema import (
    ChronicCondition,
    Duration,
    Fact,
    FactName,
    Onset,
    PatientInfo,
    Severity,
    Sex,
    Source,
    Status,
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def fact(name, status=Status.PRESENT, turn=1, **overrides) -> Fact:
    data = dict(
        name=name,
        status=status,
        evidence=f"{name.value} said at turn {turn}",
        source=Source.CHAT,
        turn=turn,
    )
    data.update(overrides)
    return Fact(**data)


def facts_dict(*facts: Fact) -> dict:
    """What effective_facts() returns: one fact per name."""
    return {f.name: f for f in facts}


def rule_dict(when: dict, rule_id: str = "r1", severity: str = "high") -> dict:
    data = {
        "id": rule_id,
        "severity": severity,
        "description": "test rule",
        "when": when,
        "reason_key": f"reason_{rule_id}",
    }
    if severity == "critical":
        data["advice_key"] = "advice_test"
    return data


def ruleset(*rules: dict) -> RuleSet:
    return RuleSet.model_validate(
        {"meta": {"version": 1, "status": "test"}, "rules": list(rules)}
    )


def evaluate(when: dict, facts=(), patient=None):
    """Match ONE rule built from `when`. Returns its RuleMatch, or None."""
    matches = match_rules(
        ruleset(rule_dict(when)),
        facts_dict(*facts),
        patient if patient is not None else PatientInfo(),
    )
    assert len(matches) <= 1
    return matches[0] if matches else None


def evidence_names(match: RuleMatch) -> list:
    return [f.name for f in match.evidence]


FEVER = FactName.FEVER
HEADACHE = FactName.HEADACHE
CONFUSION = FactName.CONFUSION
NECK = FactName.NECK_STIFFNESS
CHEST = FactName.CHEST_PAIN
BREATH = FactName.BREATHING_DIFFICULTY


# --------------------------------------------------------------------------
# Fact leaf
# --------------------------------------------------------------------------

def test_fact_leaf_matches_a_present_fact_and_returns_it_as_evidence():
    f = fact(FEVER)
    match = evaluate({"fact": "fever"}, [f])
    assert match is not None
    assert match.evidence == (f,)


def test_fact_leaf_does_not_match_a_missing_fact():
    assert evaluate({"fact": "fever"}, []) is None


def test_fact_leaf_does_not_match_a_different_fact():
    assert evaluate({"fact": "fever"}, [fact(HEADACHE)]) is None


def test_fact_leaf_present_does_not_match_an_absent_fact():
    assert evaluate({"fact": "fever"}, [fact(FEVER, Status.ABSENT)]) is None


def test_fact_leaf_present_does_not_match_an_uncertain_fact():
    assert evaluate({"fact": "fever"}, [fact(FEVER, Status.UNCERTAIN)]) is None


def test_fact_leaf_can_require_absent():
    assert evaluate({"fact": "fever", "status": "absent"}, [fact(FEVER, Status.ABSENT)]) is not None


def test_fact_leaf_requiring_absent_does_not_match_a_missing_fact():
    # Missing is not negative: nobody said "no fever", so it is not absent.
    assert evaluate({"fact": "fever", "status": "absent"}, []) is None


def test_fact_leaf_onset_limit_matches_a_listed_value():
    f = fact(HEADACHE, onset=Onset.SUDDEN)
    assert evaluate({"fact": "headache", "onset": ["sudden"]}, [f]) is not None


def test_fact_leaf_onset_limit_rejects_another_value():
    f = fact(HEADACHE, onset=Onset.GRADUAL)
    assert evaluate({"fact": "headache", "onset": ["sudden"]}, [f]) is None


def test_fact_leaf_onset_limit_never_matches_an_unknown_value():
    # Strict matching: an unknown detail cannot satisfy a limit.
    f = fact(HEADACHE)   # onset defaults to unknown
    assert evaluate({"fact": "headache", "onset": ["sudden"]}, [f]) is None


def test_fact_leaf_limit_with_several_allowed_values():
    rule = {"fact": "headache", "severity": ["moderate", "severe"]}
    assert evaluate(rule, [fact(HEADACHE, severity=Severity.MODERATE)]) is not None
    assert evaluate(rule, [fact(HEADACHE, severity=Severity.SEVERE)]) is not None
    assert evaluate(rule, [fact(HEADACHE, severity=Severity.MILD)]) is None


def test_fact_leaf_duration_limit():
    rule = {"fact": "vomiting_or_diarrhea", "duration": ["1d_to_7d", "over_7d"]}
    long_ = fact(FactName.VOMITING_OR_DIARRHEA, duration=Duration.D1_TO_7D)
    short = fact(FactName.VOMITING_OR_DIARRHEA, duration=Duration.UNDER_1H)
    assert evaluate(rule, [long_]) is not None
    assert evaluate(rule, [short]) is None


def test_fact_leaf_with_several_limits_needs_all_of_them():
    rule = {"fact": "headache", "onset": ["sudden"], "severity": ["severe"]}
    both = fact(HEADACHE, onset=Onset.SUDDEN, severity=Severity.SEVERE)
    only_onset = fact(HEADACHE, onset=Onset.SUDDEN)
    only_severity = fact(HEADACHE, severity=Severity.SEVERE)
    assert evaluate(rule, [both]) is not None
    assert evaluate(rule, [only_onset]) is None
    assert evaluate(rule, [only_severity]) is None


# --------------------------------------------------------------------------
# Patient leaf
# --------------------------------------------------------------------------

def test_patient_leaf_age_min_is_inclusive():
    rule = {"patient": {"age_min": 65}}
    assert evaluate(rule, patient=PatientInfo(age=65)) is not None
    assert evaluate(rule, patient=PatientInfo(age=64)) is None
    assert evaluate(rule, patient=PatientInfo(age=90)) is not None


def test_patient_leaf_age_max_is_inclusive():
    rule = {"patient": {"age_max": 1}}
    assert evaluate(rule, patient=PatientInfo(age=0)) is not None
    assert evaluate(rule, patient=PatientInfo(age=1)) is not None
    assert evaluate(rule, patient=PatientInfo(age=2)) is None


def test_patient_leaf_age_range():
    rule = {"patient": {"age_min": 18, "age_max": 64}}
    assert evaluate(rule, patient=PatientInfo(age=17)) is None
    assert evaluate(rule, patient=PatientInfo(age=18)) is not None
    assert evaluate(rule, patient=PatientInfo(age=64)) is not None
    assert evaluate(rule, patient=PatientInfo(age=65)) is None


@pytest.mark.parametrize("limits", [{"age_min": 0}, {"age_max": 120}, {"age_min": 0, "age_max": 120}])
def test_patient_leaf_unknown_age_never_matches_an_age_limit(limits):
    assert evaluate({"patient": limits}, patient=PatientInfo(age=None)) is None


def test_patient_leaf_sex():
    rule = {"patient": {"sex": "female"}}
    assert evaluate(rule, patient=PatientInfo(sex=Sex.FEMALE)) is not None
    assert evaluate(rule, patient=PatientInfo(sex=Sex.MALE)) is None
    assert evaluate(rule, patient=PatientInfo(sex=Sex.UNKNOWN)) is None


def test_patient_leaf_chronic_condition_present_in_the_list():
    rule = {"patient": {"chronic_condition": "blood_thinners"}}
    info = PatientInfo(chronic_conditions=[ChronicCondition.DIABETES, ChronicCondition.BLOOD_THINNERS])
    assert evaluate(rule, patient=info) is not None


def test_patient_leaf_chronic_condition_absent_from_the_list():
    rule = {"patient": {"chronic_condition": "blood_thinners"}}
    assert evaluate(rule, patient=PatientInfo(chronic_conditions=[ChronicCondition.DIABETES])) is None


def test_patient_leaf_chronic_condition_unknown_or_none_never_matches():
    rule = {"patient": {"chronic_condition": "blood_thinners"}}
    assert evaluate(rule, patient=PatientInfo(chronic_conditions=None)) is None   # not asked
    assert evaluate(rule, patient=PatientInfo(chronic_conditions=[])) is None     # said "none"


def test_patient_leaf_with_two_limits_needs_both():
    rule = {"patient": {"age_min": 65, "sex": "female"}}
    assert evaluate(rule, patient=PatientInfo(age=70, sex=Sex.FEMALE)) is not None
    assert evaluate(rule, patient=PatientInfo(age=70, sex=Sex.MALE)) is None
    assert evaluate(rule, patient=PatientInfo(age=40, sex=Sex.FEMALE)) is None


def test_patient_leaf_matches_with_no_evidence():
    # A patient condition can be true without being backed by any fact:
    # it is a MATCH with an EMPTY evidence list. Not the same as "no match".
    match = evaluate({"patient": {"age_min": 65}}, patient=PatientInfo(age=80))
    assert match is not None
    assert match.evidence == ()


# --------------------------------------------------------------------------
# all node
# --------------------------------------------------------------------------

def test_all_node_matches_when_every_child_matches():
    rule = {"all": [{"fact": "chest_pain"}, {"fact": "breathing_difficulty"}]}
    match = evaluate(rule, [fact(CHEST), fact(BREATH)])
    assert match is not None
    assert evidence_names(match) == [CHEST, BREATH]   # in the order of the rule


def test_all_node_fails_when_one_child_fails():
    rule = {"all": [{"fact": "chest_pain"}, {"fact": "breathing_difficulty"}]}
    assert evaluate(rule, [fact(CHEST)]) is None
    assert evaluate(rule, [fact(BREATH)]) is None
    assert evaluate(rule, [fact(CHEST), fact(BREATH, Status.ABSENT)]) is None


def test_all_node_with_a_patient_leaf_and_a_fact_leaf():
    rule = {"all": [{"fact": "fever"}, {"patient": {"age_min": 65}}]}
    match = evaluate(rule, [fact(FEVER)], PatientInfo(age=70))
    assert match is not None
    assert evidence_names(match) == [FEVER]           # the patient leaf adds no fact
    assert evaluate(rule, [fact(FEVER)], PatientInfo(age=30)) is None
    assert evaluate(rule, [fact(FEVER)], PatientInfo(age=None)) is None


# --------------------------------------------------------------------------
# any node
# --------------------------------------------------------------------------

def test_any_node_matches_when_one_child_matches():
    rule = {"any": [{"fact": "confusion"}, {"fact": "neck_stiffness"}]}
    assert evaluate(rule, [fact(CONFUSION)]) is not None
    assert evaluate(rule, [fact(NECK)]) is not None


def test_any_node_fails_when_no_child_matches():
    rule = {"any": [{"fact": "confusion"}, {"fact": "neck_stiffness"}]}
    assert evaluate(rule, []) is None
    assert evaluate(rule, [fact(HEADACHE)]) is None
    assert evaluate(rule, [fact(CONFUSION, Status.ABSENT)]) is None


def test_any_node_collects_evidence_from_every_child_that_matches():
    rule = {"any": [{"fact": "confusion"}, {"fact": "neck_stiffness"}]}
    match = evaluate(rule, [fact(CONFUSION), fact(NECK)])
    assert evidence_names(match) == [CONFUSION, NECK]


def test_any_node_evidence_only_comes_from_matching_children():
    rule = {"any": [{"fact": "confusion"}, {"fact": "neck_stiffness"}]}
    match = evaluate(rule, [fact(CONFUSION)])
    assert evidence_names(match) == [CONFUSION]


def test_any_node_with_only_a_patient_match_has_empty_evidence():
    rule = {"any": [{"patient": {"age_max": 1}}, {"patient": {"age_min": 65}}]}
    match = evaluate(rule, patient=PatientInfo(age=70))
    assert match is not None
    assert match.evidence == ()
    assert evaluate(rule, patient=PatientInfo(age=30)) is None


def test_all_of_any_nested_conditions():
    # chest pain AND (cold sweat OR pain spreading to arm/jaw)
    rule = {
        "all": [
            {"fact": "chest_pain"},
            {"any": [{"fact": "cold_sweat"}, {"fact": "pain_spreading_arm_jaw"}]},
        ]
    }
    sweat = fact(FactName.COLD_SWEAT)
    assert evaluate(rule, [fact(CHEST), sweat]) is not None
    assert evaluate(rule, [fact(CHEST)]) is None
    assert evaluate(rule, [sweat]) is None


# --------------------------------------------------------------------------
# Evidence
# --------------------------------------------------------------------------

def test_evidence_is_deduplicated_when_a_fact_matches_in_several_branches():
    # The same headache fact satisfies both leaves, but is listed once.
    rule = {
        "all": [
            {"fact": "headache"},
            {"any": [
                {"fact": "headache", "onset": ["sudden"]},
                {"fact": "headache", "severity": ["severe"]},
            ]},
        ]
    }
    f = fact(HEADACHE, onset=Onset.SUDDEN, severity=Severity.SEVERE)
    match = evaluate(rule, [f])
    assert match.evidence == (f,)


def test_evidence_facts_are_the_ones_given_not_copies_with_other_values():
    f = fact(FEVER, turn=7, evidence="I have a fever since yesterday")
    match = evaluate({"fact": "fever"}, [f])
    assert match.evidence[0].evidence == "I have a fever since yesterday"
    assert match.evidence[0].turn == 7


# --------------------------------------------------------------------------
# match_rules: several rules at once
# --------------------------------------------------------------------------

def test_match_rules_returns_only_rules_that_fire_in_file_order():
    rules = ruleset(
        rule_dict({"fact": "fever"}, rule_id="a"),
        rule_dict({"fact": "headache"}, rule_id="b"),
        rule_dict({"fact": "confusion"}, rule_id="c"),
    )
    matches = match_rules(rules, facts_dict(fact(CONFUSION), fact(FEVER)), PatientInfo())
    assert [m.rule.id for m in matches] == ["a", "c"]


def test_match_rules_returns_an_empty_list_when_nothing_fires():
    rules = ruleset(rule_dict({"fact": "fever"}, rule_id="a"))
    assert match_rules(rules, {}, PatientInfo()) == []


def test_match_rules_keeps_the_rule_object_and_its_severity():
    rules = ruleset(rule_dict({"fact": "seizure"}, rule_id="s", severity="critical"))
    (match,) = match_rules(rules, facts_dict(fact(FactName.SEIZURE)), PatientInfo())
    assert match.rule.id == "s"
    assert match.rule.severity == RuleSeverity.CRITICAL


def test_match_rules_does_not_modify_its_inputs():
    rules = ruleset(rule_dict({"fact": "fever"}))
    facts = facts_dict(fact(FEVER))
    patient = PatientInfo(age=30)
    rules_before = rules.model_copy(deep=True)
    facts_before = dict(facts)
    patient_before = patient.model_copy(deep=True)
    match_rules(rules, facts, patient)
    assert rules == rules_before
    assert facts == facts_before
    assert patient == patient_before


# --------------------------------------------------------------------------
# The real rules.json: scenarios, including the strict + fallback design
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_rules() -> RuleSet:
    return load_rules()


@pytest.fixture
def fired(real_rules):
    """fired(facts, patient) -> set of rule ids that fire on the real rules."""
    def _fired(facts, patient=None):
        matches = match_rules(
            real_rules,
            facts_dict(*facts),
            patient if patient is not None else PatientInfo(),
        )
        return {m.rule.id for m in matches}
    return _fired


def test_real_rules_nothing_fires_without_facts(fired):
    assert fired([]) == set()
    assert fired([], PatientInfo(age=70, chronic_conditions=[ChronicCondition.BLOOD_THINNERS])) == set()


def test_real_rules_absent_facts_fire_nothing(fired):
    assert fired([fact(CHEST, Status.ABSENT), fact(BREATH, Status.ABSENT)]) == set()


def test_real_rules_chest_pain_with_breathing_difficulty(fired):
    assert fired([fact(CHEST), fact(BREATH)]) == {
        "chest_pain_with_breathing_difficulty",   # critical
        "chest_pain_any",                         # high
        "breathing_difficulty_any",               # high (fallback)
    }


def test_real_rules_stroke_sign_with_sudden_onset(fired):
    sign = fact(FactName.FACE_DROOPING, onset=Onset.SUDDEN)
    assert fired([sign]) == {"stroke_signs_sudden", "stroke_signs_any_onset"}


def test_real_rules_stroke_sign_with_unknown_onset_only_fires_the_fallback(fired):
    # Strict matching: onset unknown, so the critical rule does NOT fire,
    # but the high fallback does. This is the gap the fallback exists for.
    sign = fact(FactName.FACE_DROOPING)
    assert fired([sign]) == {"stroke_signs_any_onset"}


def test_real_rules_sudden_severe_headache(fired):
    f = fact(HEADACHE, onset=Onset.SUDDEN, severity=Severity.SEVERE)
    assert fired([f]) == {"sudden_severe_headache", "headache_sudden_or_severe"}


def test_real_rules_headache_with_only_one_known_detail_fires_the_fallback(fired):
    assert fired([fact(HEADACHE, onset=Onset.SUDDEN)]) == {"headache_sudden_or_severe"}
    assert fired([fact(HEADACHE, severity=Severity.SEVERE)]) == {"headache_sudden_or_severe"}


def test_real_rules_plain_headache_fires_nothing(fired):
    assert fired([fact(HEADACHE)]) == set()
    assert fired([fact(HEADACHE, onset=Onset.GRADUAL, severity=Severity.MILD)]) == set()


def test_real_rules_severe_breathing_difficulty(fired):
    assert fired([fact(BREATH, severity=Severity.SEVERE)]) == {
        "severe_breathing_difficulty_or_bluish_lips",
        "breathing_difficulty_any",
    }


def test_real_rules_single_fact_critical_rules(fired):
    assert fired([fact(FactName.LOSS_OF_CONSCIOUSNESS)]) == {"loss_of_consciousness"}
    assert fired([fact(FactName.HEAVY_BLEEDING)]) == {"heavy_bleeding"}
    assert fired([fact(FactName.SEIZURE)]) == {"seizure"}
    assert fired([fact(FactName.MAJOR_TRAUMA)]) == {"major_trauma"}


def test_real_rules_fever_depends_on_age(fired):
    f = fact(FEVER)
    assert fired([f], PatientInfo(age=70)) == {"fever_very_young_or_elderly"}
    assert fired([f], PatientInfo(age=1)) == {"fever_very_young_or_elderly"}
    assert fired([f], PatientInfo(age=2)) == set()
    assert fired([f], PatientInfo(age=30)) == set()
    assert fired([f], PatientInfo(age=None)) == set()      # unknown age never matches


def test_real_rules_fever_with_confusion_is_critical(fired):
    assert fired([fact(FEVER), fact(CONFUSION)]) == {"fever_with_neck_stiffness_or_confusion"}


def test_real_rules_several_rules_fire_together(fired):
    result = fired([fact(FEVER), fact(NECK)], PatientInfo(age=70))
    assert result == {"fever_with_neck_stiffness_or_confusion", "fever_very_young_or_elderly"}


def test_real_rules_abdominal_pain_needs_a_known_severe_level(fired):
    assert fired([fact(FactName.ABDOMINAL_PAIN, severity=Severity.SEVERE)]) == {
        "severe_abdominal_pain_or_gi_bleeding"
    }
    assert fired([fact(FactName.ABDOMINAL_PAIN)]) == set()
    assert fired([fact(FactName.BLOOD_IN_VOMIT_OR_STOOL)]) == {"severe_abdominal_pain_or_gi_bleeding"}


def test_real_rules_head_injury_on_blood_thinners(fired):
    injury = fact(FactName.HEAD_INJURY)
    on_thinners = PatientInfo(chronic_conditions=[ChronicCondition.BLOOD_THINNERS])
    assert fired([injury], on_thinners) == {"head_injury_on_blood_thinners"}
    assert fired([injury], PatientInfo(chronic_conditions=None)) == set()
    assert fired([injury], PatientInfo(chronic_conditions=[])) == set()
    assert fired([injury], PatientInfo(chronic_conditions=[ChronicCondition.DIABETES])) == set()


def test_real_rules_persistent_vomiting_in_a_child(fired):
    long_vomiting = fact(FactName.VOMITING_OR_DIARRHEA, duration=Duration.D1_TO_7D)
    assert fired([long_vomiting], PatientInfo(age=8)) == {"persistent_vomiting_or_diarrhea_child_or_elderly"}
    assert fired([long_vomiting], PatientInfo(age=30)) == set()
    assert fired([long_vomiting], PatientInfo(age=None)) == set()


def test_real_rules_short_vomiting_with_dehydration_signs_in_an_elderly_patient(fired):
    short = fact(FactName.VOMITING_OR_DIARRHEA, duration=Duration.H1_TO_24H)
    dehydrated = fact(FactName.DEHYDRATION_SIGNS)
    assert fired([short], PatientInfo(age=70)) == set()
    assert fired([short, dehydrated], PatientInfo(age=70)) == {"persistent_vomiting_or_diarrhea_child_or_elderly"}


def test_real_rules_evidence_carries_the_patients_words(real_rules):
    f = fact(CHEST, evidence="3andi wja3 fi sadri")
    b = fact(BREATH, evidence="ma najamch netnaffes")
    matches = match_rules(real_rules, facts_dict(f, b), PatientInfo())
    critical = next(m for m in matches if m.rule.id == "chest_pain_with_breathing_difficulty")
    assert [e.evidence for e in critical.evidence] == ["3andi wja3 fi sadri", "ma najamch netnaffes"]
