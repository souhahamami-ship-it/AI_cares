"""Tests for explain.py (layer 1, step 10b).

Run from the folder that contains the project files:
    pytest test_explain.py -v

The decisions come from the REAL pipeline (step 9) with a scripted extractor,
so these tests also check that steps 1 to 9 and step 10 fit together.
"""

import pytest

from decision import Level, Reason
from explain import (
    MAX_ADVICE,
    MAX_QUOTES,
    MAX_REASONS,
    Explanation,
    Section,
    build_explanation,
    render_text,
    _advice_keys,
    _quotes,
    _reason_keys,
)
from intake import IntakeAnswers
from pipeline import handle_intake, handle_message, load_pipeline
from schema import CaseState, Language, Sex
from text import (
    CALL_IF_KEYS,
    EMERGENCY_STEP_KEYS,
    HIGH_STEP_KEYS,
    LOW_STEP_KEYS,
    LOW_WHY_KEYS,
    OPERATOR_IF_KEYS,
    find_forbidden,
    get_text,
    load_texts,
)

LANGUAGES = list(Language)


# --------------------------------------------------------------------------
# helpers: real decisions from the real pipeline
# --------------------------------------------------------------------------

class Scripted:
    def __init__(self, *outputs):
        self.outputs = list(outputs)

    def __call__(self, message, state):
        return self.outputs.pop(0) if self.outputs else {"facts": []}


def fact(name, evidence, status="present", **extra):
    return {"name": name, "status": status, "evidence": evidence, **extra}


def pipeline_for(*outputs):
    return load_pipeline(Scripted(*outputs))


def intake(age=30, **kw):
    return IntakeAnswers(age=age, sex=Sex.FEMALE, chronic_conditions=[], **kw)


@pytest.fixture(scope="module")
def texts():
    return load_texts()


def emergency_result():
    """chest pain + severe breathing difficulty + cold sweat: THREE critical rules."""
    p = pipeline_for({"facts": [
        fact("chest_pain", "chest pain"),
        fact("breathing_difficulty", "can't breathe", severity="severe"),
        fact("cold_sweat", "sweating cold"),
    ]})
    r = handle_message(p, CaseState(), "I have chest pain, I can't breathe and I'm sweating cold")
    return p, r


def high_result():
    p = pipeline_for({"facts": [fact("fever", "a fever")]})
    r = handle_message(p, CaseState(), "my baby has a fever")
    r = handle_intake(p, r.state, intake(age=1))
    r = handle_message(p, r.state, "no")
    r = handle_message(p, r.state, "no")
    return p, r


def low_result():
    p = pipeline_for({"facts": [fact("fever", "a fever")]})
    r = handle_message(p, CaseState(), "I have a fever")
    r = handle_intake(p, r.state, intake(age=30))
    r = handle_message(p, r.state, "no")
    r = handle_message(p, r.state, "no")
    return p, r


def insufficient_result():
    p = pipeline_for()
    r = handle_message(p, CaseState(), "I feel bad")
    r = handle_intake(p, r.state, intake())
    for _ in range(10):
        if r.decision.final:
            break
        r = handle_message(p, r.state, "hmm")
    return p, r


def build(p, r, texts, language=Language.EN):
    return build_explanation(r.decision, language, texts, p.lookup)


def headings(explanation):
    return [section.heading for section in explanation.sections]


def section(explanation, heading):
    return next(s for s in explanation.sections if s.heading == heading)


# --------------------------------------------------------------------------
# refusing to explain an unfinished decision
# --------------------------------------------------------------------------

def test_a_decision_without_a_level_is_refused(texts):
    p = pipeline_for({"facts": []})
    r = handle_message(p, CaseState(), "hello")
    assert r.decision.level is None
    with pytest.raises(ValueError):
        build(p, r, texts)


def test_a_non_final_decision_is_refused(texts):
    p = pipeline_for({"facts": [fact("chest_pain", "chest pain")]})
    r = handle_message(p, CaseState(), "chest pain")
    assert r.decision.level == Level.HIGH and r.decision.final is False
    with pytest.raises(ValueError):
        build(p, r, texts)


# --------------------------------------------------------------------------
# EMERGENCY
# --------------------------------------------------------------------------

def test_emergency_structure(texts):
    p, r = emergency_result()
    e = build(p, r, texts)
    assert e.level == Level.EMERGENCY
    assert e.language == Language.EN
    assert e.level_label == "EMERGENCY"
    assert e.title == "EMERGENCY: call 190 now"
    assert headings(e) == ["Why", "What was reported", "What to do now", "Tell the operator at once if"]
    assert e.disclaimer == get_text(texts, "disclaimer", Language.EN)


def test_emergency_steps_are_the_five_universal_steps_then_advice(texts):
    p, r = emergency_result()
    steps = section(build(p, r, texts), "What to do now")
    assert steps.numbered is True
    universal = tuple(get_text(texts, k, Language.EN) for k in EMERGENCY_STEP_KEYS)
    assert steps.lines[:5] == universal
    assert 5 < len(steps.lines) <= 5 + MAX_ADVICE
    assert steps.lines[0].startswith("Call 190")


def test_emergency_operator_section(texts):
    p, r = emergency_result()
    operator = section(build(p, r, texts), "Tell the operator at once if")
    assert operator.lines == tuple(get_text(texts, k, Language.EN) for k in OPERATOR_IF_KEYS)


def test_reasons_are_capped_and_in_rule_order(texts):
    p, r = emergency_result()
    keys = {m.rule.id for m in r.decision.matches}
    assert len(keys) >= 3                                   # three critical rules fired
    assert len(_reason_keys(r.decision)) == MAX_REASONS
    why = section(build(p, r, texts), "Why")
    assert len(why.lines) == MAX_REASONS


def test_advice_is_capped_and_deduplicated(texts):
    p, r = emergency_result()
    advice = _advice_keys(r.decision)
    assert len(advice) == len(set(advice)) <= MAX_ADVICE
    assert advice[0] == "advice_chest_pain"                 # two chest rules share it: once


def test_the_patients_own_words_are_quoted(texts):
    p, r = emergency_result()
    reported = section(build(p, r, texts), "What was reported")
    assert reported.quoted is True
    assert "chest pain" in reported.lines
    assert "can't breathe" in reported.lines


def test_bare_short_answers_are_not_quoted(texts):
    """README test 2: chest pain, then a bare 'yes' to breathing difficulty."""
    p = pipeline_for({"facts": [fact("chest_pain", "chest pain")]})
    r = handle_message(p, CaseState(), "I have chest pain")
    r = handle_intake(p, r.state, intake(age=55))
    r = handle_message(p, r.state, "yes")
    assert r.decision.level == Level.EMERGENCY
    assert _quotes(r.decision, p.lookup) == ("chest pain",)


def test_emergency_never_shows_a_medication(texts):
    p, r = emergency_result()
    assert find_forbidden(render_text(build(p, r, texts))) == []


# --------------------------------------------------------------------------
# HIGH
# --------------------------------------------------------------------------

def test_high_structure(texts):
    p, r = high_result()
    assert r.decision.level == Level.HIGH and r.decision.reason == Reason.HIGH_RULE
    e = build(p, r, texts)
    assert e.level == Level.HIGH
    assert e.title == "Go to an emergency department today"
    assert headings(e) == ["Why", "What was reported", "What to do now", "Call 190 now if"]


def test_high_content(texts):
    p, r = high_result()
    e = build(p, r, texts)
    why = section(e, "Why")
    assert why.lines == (get_text(texts, "reason_fever_very_young_or_elderly", Language.EN),)
    assert section(e, "What was reported").lines == ("a fever",)
    steps = section(e, "What to do now")
    assert steps.numbered is True
    assert steps.lines == tuple(get_text(texts, k, Language.EN) for k in HIGH_STEP_KEYS)
    assert section(e, "Call 190 now if").lines == tuple(get_text(texts, k, Language.EN) for k in CALL_IF_KEYS)


def test_high_has_no_operator_section(texts):
    p, r = high_result()
    assert "Tell the operator at once if" not in headings(build(p, r, texts))


def test_high_from_missing_information_is_honest(texts):
    p, r = insufficient_result()
    assert r.decision.level == Level.HIGH
    assert r.decision.reason == Reason.INSUFFICIENT_INFORMATION
    e = build(p, r, texts)
    assert section(e, "Why").lines == (get_text(texts, "reason_insufficient_information", Language.EN),)
    assert "What was reported" not in headings(e)            # nothing to quote: no invented reason


# --------------------------------------------------------------------------
# LOW
# --------------------------------------------------------------------------

def test_low_structure_and_content(texts):
    p, r = low_result()
    assert r.decision.level == Level.LOW
    e = build(p, r, texts)
    assert e.title == "No warning signs found"
    assert headings(e) == ["Why", "What to do now", "Call 190 now if"]
    assert section(e, "Why").lines == tuple(get_text(texts, k, Language.EN) for k in LOW_WHY_KEYS)
    steps = section(e, "What to do now")
    assert steps.numbered is False
    assert steps.lines == tuple(get_text(texts, k, Language.EN) for k in LOW_STEP_KEYS)


def test_low_says_it_is_not_a_proof_and_is_unvalidated(texts):
    p, r = low_result()
    rendered = render_text(build(p, r, texts))
    assert "does not prove" in rendered
    assert "not been clinically validated" in rendered
    assert "190" in rendered                                 # the escalation line is always there


# --------------------------------------------------------------------------
# languages
# --------------------------------------------------------------------------

@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("make", [emergency_result, high_result, low_result, insufficient_result])
def test_every_level_renders_in_every_language(texts, make, language):
    p, r = make()
    e = build(p, r, texts, language)
    assert e.language == language
    assert all(isinstance(line, str) and line.strip() for s in e.sections for line in s.lines)
    rendered = render_text(e)
    assert e.title in rendered
    assert find_forbidden(rendered) == []


@pytest.mark.parametrize("language", LANGUAGES)
def test_emergency_contains_190_in_every_language(texts, language):
    p, r = emergency_result()
    assert "190" in render_text(build(p, r, texts, language))
    assert "190" in build(p, r, texts, language).title


def test_unknown_language_uses_the_default_french(texts):
    p, r = emergency_result()
    e = build_explanation(r.decision, None, texts, p.lookup)
    assert e.language == Language.FR
    assert e.title == "URGENCE : appelez le 190 maintenant"
    assert e.level_label == "URGENCE VITALE"


def test_french_and_english_differ(texts):
    p, r = low_result()
    assert build(p, r, texts, Language.EN).title != build(p, r, texts, Language.FR).title


def test_the_language_of_the_conversation_can_be_used(texts):
    p = pipeline_for({"language": "fr", "facts": [fact("breathing_difficulty", "pas de souffle", severity="severe")]})
    r = handle_message(p, CaseState(), "il n'a plus de pas de souffle")
    e = build_explanation(r.decision, r.state.language, texts, p.lookup)
    assert e.language == Language.FR


# --------------------------------------------------------------------------
# quotes
# --------------------------------------------------------------------------

def test_quotes_are_deduplicated_and_capped(texts):
    # many different facts with different quotes, all feeding critical rules
    p = pipeline_for({"facts": [
        fact("chest_pain", "chest pain"),
        fact("breathing_difficulty", "can't breathe", severity="severe"),
        fact("cold_sweat", "cold sweat"),
        fact("pain_spreading_arm_jaw", "pain in my arm"),
        fact("bluish_lips", "blue lips"),
    ]})
    r = handle_message(p, CaseState(), "chest pain, can't breathe, cold sweat, pain in my arm, blue lips")
    quotes = _quotes(r.decision, p.lookup)
    assert len(quotes) == len(set(quotes))
    assert len(quotes) <= MAX_QUOTES
    assert len(quotes) == MAX_QUOTES


def test_one_quote_shared_by_two_facts_appears_once(texts):
    p = pipeline_for({"facts": [
        fact("chest_pain", "chest pain and cant breathe"),
        fact("breathing_difficulty", "chest pain and cant breathe"),
    ]})
    r = handle_message(p, CaseState(), "chest pain and cant breathe")
    assert _quotes(r.decision, p.lookup) == ("chest pain and cant breathe",)


# --------------------------------------------------------------------------
# the renderer
# --------------------------------------------------------------------------

def test_render_text_layout(texts):
    p, r = high_result()
    rendered = render_text(build(p, r, texts))
    lines = rendered.split("\n")
    assert lines[0] == "Go to an emergency department today"
    assert lines[1] == ""
    assert "Why" in lines
    assert "- " + get_text(texts, "reason_fever_very_young_or_elderly", Language.EN) in lines
    assert "- \u201ca fever\u201d" in lines                    # quoted words
    assert "1. " + get_text(texts, "high_step_go", Language.EN) in lines    # numbered steps
    assert lines[-1] == get_text(texts, "disclaimer", Language.EN)


def test_render_text_is_deterministic(texts):
    p, r = high_result()
    assert render_text(build(p, r, texts)) == render_text(build(p, r, texts))


def test_render_text_of_a_hand_built_explanation():
    e = Explanation(
        level=Level.LOW, language=Language.EN, level_label="LOW", title="T",
        sections=(
            Section("H1", ("a", "b")),
            Section("H2", ("x", "y"), numbered=True),
            Section("H3", ("q",), quoted=True),
        ),
        disclaimer="D",
    )
    assert render_text(e) == "T\n\nH1\n- a\n- b\n\nH2\n1. x\n2. y\n\nH3\n- \u201cq\u201d\n\nD"


def test_explanation_is_immutable(texts):
    p, r = low_result()
    e = build(p, r, texts)
    with pytest.raises(Exception):
        e.title = "other"
    assert isinstance(e.sections, tuple)


def test_building_does_not_modify_the_decision(texts):
    p, r = emergency_result()
    before = (r.decision.level, r.decision.final, r.decision.reason, tuple(m.rule.id for m in r.decision.matches))
    build(p, r, texts)
    after = (r.decision.level, r.decision.final, r.decision.reason, tuple(m.rule.id for m in r.decision.matches))
    assert before == after


# --------------------------------------------------------------------------
# the scenario of the recap: fever + confusion in a 70-year-old (French)
# --------------------------------------------------------------------------

def test_recap_scenario_end_to_end_in_french(texts):
    p = pipeline_for(
        {"language": "fr", "reporter": "other", "facts": [
            fact("fever", "de la fièvre", duration={"amount": 1, "unit": "day"}),
            fact("headache", "maux de tête"),
        ]},
        {"facts": [fact("confusion", "il est un peu perdu")]},
    )
    r = handle_message(p, CaseState(), "Mon père a de la fièvre depuis hier et il se plaint de maux de tête.")
    r = handle_intake(p, r.state, IntakeAnswers(age=70, sex=Sex.MALE, chronic_conditions=[]))
    r = handle_message(p, r.state, "oui")
    r = handle_message(p, r.state, "non")
    r = handle_message(p, r.state, "oui, il est un peu perdu")
    assert r.decision.level == Level.EMERGENCY

    e = build_explanation(r.decision, r.state.language, texts, p.lookup)
    out = render_text(e)
    assert e.title == "URGENCE : appelez le 190 maintenant"
    assert get_text(texts, "reason_fever_with_neck_stiffness_or_confusion", Language.FR) in out
    assert "\u201cde la fièvre\u201d" in out
    assert "\u201cil est un peu perdu\u201d" in out
    assert "\u201coui\u201d" not in out                       # bare answers are never quoted
    assert get_text(texts, "advice_fever_neurological", Language.FR) in out