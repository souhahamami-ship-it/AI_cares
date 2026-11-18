"""Tests for texts.py (layer 1, step 10a).

Run from the folder that contains the project files:
    pytest test_texts.py -v
"""

import copy
import json
import re

import pytest
from pydantic import ValidationError

from checklists import load_checklists
from rules import load_rules
from schema import Language
from text import (
    DEFAULT_LANGUAGE,
    DEFAULT_TEXTS_PATH,
    FIXED_KEYS,
    Texts,
    find_forbidden,
    get_text,
    load_texts,
    missing_keys,
    required_keys,
)

ARABIC_LETTERS = re.compile(r"[\u0600-\u06FF]")
LANGUAGES = [language.value for language in Language]


@pytest.fixture(scope="module")
def texts():
    return load_texts()


@pytest.fixture(scope="module")
def ruleset():
    return load_rules()


@pytest.fixture(scope="module")
def checklists():
    return load_checklists()


@pytest.fixture
def raw():
    with open(DEFAULT_TEXTS_PATH, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# the file: loading and validation
# --------------------------------------------------------------------------

def test_default_file_loads(texts):
    assert len(texts.texts) > 0


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_texts(tmp_path / "nope.json")


def test_broken_json_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{ nope", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_texts(bad)


def test_a_missing_language_is_rejected(raw):
    del raw["texts"]["disclaimer"]["darija"]
    with pytest.raises(ValidationError):
        Texts.model_validate(raw)


def test_an_extra_language_is_rejected(raw):
    raw["texts"]["disclaimer"]["klingon"] = "nuqneH"
    with pytest.raises(ValidationError):
        Texts.model_validate(raw)


def test_an_empty_text_is_rejected(raw):
    raw["texts"]["disclaimer"]["fr"] = "   "
    with pytest.raises(ValidationError):
        Texts.model_validate(raw)


def test_an_extra_top_level_key_is_rejected(raw):
    raw["typo"] = 1
    with pytest.raises(ValidationError):
        Texts.model_validate(raw)


def test_the_file_says_it_is_a_draft(texts):
    assert "DRAFT" in texts.meta.status
    assert "native" in texts.meta.status.lower()


# --------------------------------------------------------------------------
# completeness: nothing missing, nothing unused
# --------------------------------------------------------------------------

def test_required_keys_contains_the_three_families(ruleset, checklists):
    keys = required_keys(ruleset, checklists)
    assert "reason_chest_pain_any" in keys                  # a rule reason
    assert "advice_stroke" in keys                          # a critical rule advice
    assert "question_headache_onset" in keys                # a checklist question
    assert "question_open_again" in keys                    # the open question
    assert FIXED_KEYS <= keys                               # the fixed keys


def test_required_keys_has_one_reason_per_rule(ruleset, checklists):
    keys = required_keys(ruleset, checklists)
    assert {rule.reason_key for rule in ruleset.rules} <= keys


def test_required_keys_has_the_advice_of_critical_rules_only(ruleset, checklists):
    keys = required_keys(ruleset, checklists)
    advice = {rule.advice_key for rule in ruleset.rules if rule.advice_key}
    assert advice <= keys
    assert all(rule.advice_key is None for rule in ruleset.rules if rule.severity.value == "high")


def test_required_keys_has_no_duplicates_for_shared_advice(ruleset, checklists):
    """Two chest-pain rules share advice_chest_pain: a set holds it once."""
    keys = required_keys(ruleset, checklists)
    assert isinstance(keys, set)
    assert "advice_chest_pain" in keys


def test_the_texts_are_complete(texts, ruleset, checklists):
    """THE guard: no rule or checklist item can exist without its text."""
    assert missing_keys(texts, ruleset, checklists) == []


def test_there_are_no_unused_texts(texts, ruleset, checklists):
    """A typo in a key shows up here (the typo'd key is unused AND the real one is missing)."""
    assert set(texts.texts) - required_keys(ruleset, checklists) == set()


def test_missing_keys_detects_a_hole(texts, ruleset, checklists):
    holes = copy.deepcopy(texts)
    del holes.texts["reason_seizure"]
    del holes.texts["question_open"]
    assert missing_keys(holes, ruleset, checklists) == ["question_open", "reason_seizure"]   # sorted


def test_missing_keys_returns_a_list(texts, ruleset, checklists):
    assert isinstance(missing_keys(texts, ruleset, checklists), list)


# --------------------------------------------------------------------------
# get_text
# --------------------------------------------------------------------------

def test_get_text_in_each_language(texts):
    assert get_text(texts, "heading_why", Language.EN) == "Why"
    assert get_text(texts, "heading_why", Language.FR) == "Pourquoi"
    assert ARABIC_LETTERS.search(get_text(texts, "heading_why", Language.AR))
    assert ARABIC_LETTERS.search(get_text(texts, "heading_why", Language.DARIJA))


def test_get_text_without_a_language_uses_the_default(texts):
    assert get_text(texts, "heading_why", None) == get_text(texts, "heading_why", DEFAULT_LANGUAGE)


def test_the_default_language_is_french():
    assert DEFAULT_LANGUAGE == Language.FR


def test_an_unknown_key_raises_key_error(texts):
    with pytest.raises(KeyError):
        get_text(texts, "no_such_key", Language.EN)


def test_languages_are_really_different(texts):
    for key in ("disclaimer", "title_high", "reason_seizure"):
        values = {get_text(texts, key, language) for language in Language}
        assert len(values) == 4, key


# --------------------------------------------------------------------------
# safety and quality of the content
# --------------------------------------------------------------------------

@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("key", ["title_emergency", "emergency_step_call", "heading_call_if"])
def test_emergency_texts_contain_190_in_every_language(texts, key, language):
    assert "190" in texts.texts[key][language]


def test_no_text_names_a_medication_or_a_dose(texts):
    for key, by_language in texts.texts.items():
        for language, text in by_language.items():
            assert find_forbidden(text) == [], (key, language)


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_question_is_a_question(texts, language):
    for key, by_language in texts.texts.items():
        if key.startswith("question_"):
            assert by_language[language].strip().endswith(("?", "؟")), (key, language)


@pytest.mark.parametrize("language", ["en", "fr"])
def test_latin_languages_contain_no_arabic_letters(texts, language):
    for key, by_language in texts.texts.items():
        assert not ARABIC_LETTERS.search(by_language[language]), key


@pytest.mark.parametrize("language", ["ar", "darija"])
def test_arabic_languages_contain_arabic_letters(texts, language):
    for key, by_language in texts.texts.items():
        if key.startswith("level_") or key == "heading_why":
            continue
        assert ARABIC_LETTERS.search(by_language[language]), key


def test_no_text_is_too_long_for_a_screen(texts):
    for key, by_language in texts.texts.items():
        for language, text in by_language.items():
            assert len(text) <= 300, (key, language, len(text))


def test_reasons_do_not_state_a_diagnosis(texts):
    """Reasons say 'can be a sign of', never 'you have'."""
    for key, by_language in texts.texts.items():
        if key.startswith("reason_"):
            for text in (by_language["en"],):
                lowered = text.lower()
                assert "you have" not in lowered, key
                assert "the patient has" not in lowered, key


def test_the_honest_default_says_it_could_not_rule_out_a_problem(texts):
    assert "could not" in texts.texts["reason_insufficient_information"]["en"]


# --------------------------------------------------------------------------
# find_forbidden (complete in the skeleton, still worth a test)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Take paracetamol", "Prenez de l'ibuprofène", "give aspirin", "an antibiotic",
    "take 500 mg", "10ml twice", "خذ باراسيتامول", "use adrenaline",
])
def test_find_forbidden_catches_medications_and_doses(text):
    assert find_forbidden(text) != []


@pytest.mark.parametrize("text", [
    "Call 190 now.", "Bring a list of current medicines.", "See a doctor within 48 hours.",
    "Do not give any medicine unless the operator tells you to.", "",
])
def test_find_forbidden_lets_clean_text_through(text):
    assert find_forbidden(text) == []