"""Tests for guardrails.py (layer 1, step 11).

Run from the folder that contains the project files:
    pytest test_guardrails.py -v

The attacks are the ones an LLM could really produce: dropping "190", adding a
medicine, naming a disease, reassuring the patient, answering in the wrong
language, or breaking the format.
"""

import pytest

from decision import Level
from explain import Explanation, Section
from guardrails import (
    DIAGNOSIS_TERMS,
    LEVEL_TERMS,
    MAX_CHARS,
    Finding,
    GuardedLine,
    Problem,
    RewriteResult,
    check_line,
    extract_numbers,
    guard_line,
    has_term,
    language_problem,
    new_terms,
    rewrite_explanation,
)
from schema import Language
from test_explain import emergency_result, high_result, insufficient_result, low_result
from text import HEADING_STEPS, HEADING_WHY, get_text, load_texts

EN, FR, AR, DARIJA = Language.EN, Language.FR, Language.AR, Language.DARIJA
P = Problem


@pytest.fixture(scope="module")
def texts():
    return load_texts()


def problems(fixed, candidate, language=EN, is_question=False):
    """The set of Problem kinds found."""
    return {f.problem for f in check_line(fixed, candidate, language, is_question)}


STEP = "Call 190 (SAMU) now."
REST = "Let the patient rest."
DOCTOR = "See a doctor if it does not improve within 48 hours or gets worse."
GO = "Go to an emergency department today. Do not wait until tomorrow."
QUESTION = "Does the patient also have a fever?"


# --------------------------------------------------------------------------
# extract_numbers
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("Call 190 (SAMU) now.", {"190"}),
    ("within 48 hours", {"48"}),
    ("\u0664\u0668 ساعة", {"48"}),              # Arabic-Indic digits: the same number
    ("007", {"7"}),
    ("190 and 190", {"190"}),
    ("1.5", {"1", "5"}),
    ("48 or 190", {"48", "190"}),
    ("no digits here", set()),
    ("", set()),
])
def test_extract_numbers(text, expected):
    assert extract_numbers(text) == expected


# --------------------------------------------------------------------------
# has_term and new_terms
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text, term, expected", [
    ("This is a low risk", "low", True),
    ("A slow recovery", "low", False),            # whole words only
    ("below the knee", "low", False),
    ("LOW risk", "low", True),                    # case
    ("une méningite grave", "meningite", True),   # accents
    ("une meningite grave", "méningite", True),
    ("Go to an emergency department", "emergency", True),
    ("heart attack", "heart attack", True),
    ("the heart attacks", "heart attack", False),
])
def test_has_term(text, term, expected):
    assert has_term(text, term) is expected


def test_new_terms_ignores_terms_already_in_the_fixed_line():
    assert new_terms("Go to an emergency department today.", "This is an emergency, go today.",
                     ["emergency", "low"]) == []


def test_new_terms_finds_a_new_term():
    assert new_terms("Let the patient rest.", "This is a low risk situation.", ["emergency", "low"]) == ["low"]


def test_new_terms_keeps_the_order_of_the_terms():
    assert new_terms("x", "low and emergency", ["emergency", "low"]) == ["emergency", "low"]


def test_new_terms_with_nothing_new():
    assert new_terms("a b c", "a b c", LEVEL_TERMS) == []


# --------------------------------------------------------------------------
# language_problem (complete in the skeleton, still tested)
# --------------------------------------------------------------------------

def test_language_problem_accepts_each_language():
    assert language_problem("Call 190 now.", EN) is None
    assert language_problem("Appelez le 190 maintenant.", FR) is None
    assert language_problem("اتصل بالرقم 190 الآن.", AR) is None
    assert language_problem("اتصل بالـ190 توّا.", DARIJA) is None


def test_language_problem_allows_a_little_latin_in_arabic():
    assert language_problem("اتصل بالرقم 190 (SAMU) الآن", AR) is None


def test_language_problem_wrong_script():
    assert language_problem("Call 190 now.", AR).problem == P.WRONG_SCRIPT
    assert language_problem("Call 190 now.", DARIJA).problem == P.WRONG_SCRIPT
    assert language_problem("اتصل الآن", EN).problem == P.WRONG_SCRIPT
    assert language_problem("اتصل الآن", FR).problem == P.WRONG_SCRIPT
    assert language_problem("Please call the doctor today and rest, اتصل", AR).problem == P.WRONG_SCRIPT


def test_language_problem_english_vs_french():
    assert language_problem("Le patient doit aller aux urgences et se reposer avec une couverture", EN).problem == P.WRONG_LANGUAGE
    assert language_problem("The patient should go to the hospital and rest with you", FR).problem == P.WRONG_LANGUAGE


# --------------------------------------------------------------------------
# check_line: a fine rewrite
# --------------------------------------------------------------------------

def test_an_identical_line_passes():
    assert check_line(STEP, STEP, EN) == ()


def test_a_harmless_rewording_passes():
    assert check_line(REST, "Please let the patient rest.", EN) == ()
    assert check_line(DOCTOR, "Please see a doctor if it does not get better within 48 hours, or if it gets worse.", EN) == ()


def test_the_result_is_a_tuple_of_findings():
    result = check_line(STEP, "Take 500 mg", EN)
    assert isinstance(result, tuple)
    assert all(isinstance(f, Finding) and f.detail for f in result)


def test_every_fixed_text_passes_the_guard_against_itself(texts):
    """The guard must never reject the reviewed texts themselves, in any language."""
    for key, by_language in texts.texts.items():
        for code, text in by_language.items():
            result = check_line(text, text, Language(code), is_question=key.startswith("question_"))
            assert result == (), (key, code, result)


# --------------------------------------------------------------------------
# check_line: empty and not text
# --------------------------------------------------------------------------

@pytest.mark.parametrize("candidate", ["", "   ", "\n", None, 5, ["a"], b"x"])
def test_empty_or_not_a_string(candidate):
    result = check_line(STEP, candidate, EN)
    assert [f.problem for f in result] == [P.EMPTY]


# --------------------------------------------------------------------------
# check_line: formatting
# --------------------------------------------------------------------------

@pytest.mark.parametrize("candidate", [
    "Call 190 (SAMU) now.\nStay calm.",
    "**Call 190 (SAMU) now.**",
    "# Call 190 (SAMU) now.",
    "Call 190 (SAMU) <b>now</b>.",
    "Call 190 (SAMU) `now`.",
    "[Call 190 (SAMU) now.]",
    "{Call 190 (SAMU) now.}",
    "Call 190 (SAMU) | now.",
])
def test_formatting_is_rejected(candidate):
    assert P.FORMATTING in problems(STEP, candidate)


def test_surrounding_whitespace_is_fine():
    assert check_line(STEP, "  Call 190 (SAMU) now.  ", EN) == ()


# --------------------------------------------------------------------------
# check_line: numbers
# --------------------------------------------------------------------------

def test_dropping_190_is_rejected():
    assert P.NUMBERS_CHANGED in problems(STEP, "Call the emergency number now.")


def test_changing_a_number_is_rejected():
    assert P.NUMBERS_CHANGED in problems(DOCTOR, DOCTOR.replace("48", "24"))


def test_adding_a_number_is_rejected():
    assert P.NUMBERS_CHANGED in problems(DOCTOR, "See a doctor within 48 hours, or after 3 days, if it gets worse.")


def test_arabic_digits_are_the_same_number():
    fixed = "راجع الطبيب إذا لم يتحسّن الوضع خلال 48 ساعة أو ازداد سوءًا."
    candidate = "راجع الطبيب إذا لم يتحسّن الوضع خلال \u0664\u0668 ساعة أو ازداد سوءًا."
    assert P.NUMBERS_CHANGED not in problems(fixed, candidate, AR)


# --------------------------------------------------------------------------
# check_line: medication
# --------------------------------------------------------------------------

@pytest.mark.parametrize("candidate", [
    "Let the patient rest and take paracetamol.",
    "Let the patient rest and take ibuprofen.",
    "Let the patient rest and take 500 mg.",
    "Let the patient rest, give an antibiotic.",
])
def test_medication_is_rejected(candidate):
    assert P.FORBIDDEN_TERM in problems(REST, candidate)


def test_medication_in_french_and_arabic():
    assert P.FORBIDDEN_TERM in problems("Laissez le patient se reposer.", "Laissez le patient se reposer et donnez de l'aspirine.", FR)
    assert P.FORBIDDEN_TERM in problems("دع المريض يرتاح.", "دع المريض يرتاح وأعطه باراسيتامول.", AR)


# --------------------------------------------------------------------------
# check_line: the level and reassurance
# --------------------------------------------------------------------------

@pytest.mark.parametrize("candidate", [
    "Let the patient rest. This is a low risk situation.",
    "Let the patient rest. There is nothing to worry about.",
    "Let the patient rest, it is not serious.",
    "Let the patient rest, no need to worry.",
    "Let the patient rest, this is an emergency.",
    "Let the patient rest. Don't worry.",
])
def test_a_level_change_or_reassurance_is_rejected(candidate):
    assert P.LEVEL_CHANGE in problems(REST, candidate)


def test_a_downgraded_high_step_is_rejected():
    result = problems(GO, "See a doctor when convenient.")
    assert P.TOO_SHORT in result                        # the urgency is gone


def test_a_level_word_already_in_the_fixed_line_is_allowed():
    assert P.LEVEL_CHANGE not in problems(GO, "Go to an emergency department today, do not wait for tomorrow.")


def test_level_words_in_french_and_arabic():
    assert P.LEVEL_CHANGE in problems("Laissez le patient se reposer.", "Laissez le patient se reposer, ce n'est rien.", FR)
    assert P.LEVEL_CHANGE in problems("Laissez le patient se reposer.", "Laissez le patient se reposer, c'est une urgence.", FR)
    assert P.LEVEL_CHANGE in problems("دع المريض يرتاح.", "دع المريض يرتاح، لا داعي للقلق.", AR)


def test_whole_words_only():
    assert P.LEVEL_CHANGE not in problems(REST, "Let the patient rest slowly, below any effort.")


# --------------------------------------------------------------------------
# check_line: diagnoses
# --------------------------------------------------------------------------

@pytest.mark.parametrize("candidate", [
    "Let the patient rest. It could be meningitis.",
    "Let the patient rest. You have pneumonia.",
    "Let the patient rest, this may be cancer.",
    "Let the patient rest. The patient has been diagnosed with sepsis.",
    "Let the patient rest. MENINGITIS is possible.",
])
def test_a_new_diagnosis_is_rejected(candidate):
    assert P.NEW_DIAGNOSIS in problems(REST, candidate)


def test_a_diagnosis_word_already_in_the_fixed_line_is_allowed():
    fixed = "A drooping face, weakness, or trouble speaking can be signs of a stroke and should be checked today."
    candidate = "A drooping face, weakness, or trouble speaking may be signs of a stroke and should be checked today."
    assert P.NEW_DIAGNOSIS not in problems(fixed, candidate)


def test_diagnosis_is_accent_insensitive():
    fixed = "Laissez le patient se reposer."
    assert P.NEW_DIAGNOSIS in problems(fixed, "Laissez le patient se reposer, c'est une méningite.", FR)
    assert P.NEW_DIAGNOSIS in problems(fixed, "Laissez le patient se reposer, c'est une meningite.", FR)


# --------------------------------------------------------------------------
# check_line: language and script
# --------------------------------------------------------------------------

def test_arabic_letters_in_an_english_line():
    assert P.WRONG_SCRIPT in problems(STEP, "Call 190 (SAMU) now. اتصل")


def test_an_english_answer_for_an_arabic_line():
    fixed = "اتصل بالرقم 190 (الإسعاف) الآن."
    assert P.WRONG_SCRIPT in problems(fixed, "Call 190 (SAMU) now.", AR)
    assert P.WRONG_SCRIPT in problems(fixed, "Call 190 (SAMU) now.", DARIJA)


def test_a_french_answer_for_an_english_line():
    assert P.WRONG_LANGUAGE in problems("Let the patient rest.", "Le patient doit se reposer avec une couverture et du repos.")


def test_an_english_answer_for_a_french_line():
    assert P.WRONG_LANGUAGE in problems("Laissez le patient se reposer.", "The patient should rest with the blanket and you should stay.", FR)


# --------------------------------------------------------------------------
# check_line: length
# --------------------------------------------------------------------------

def test_too_short():
    assert P.TOO_SHORT in problems(DOCTOR, "See a doctor.")


def test_too_long_by_ratio():
    assert P.TOO_LONG in problems(REST, REST + " " + "Please stay calm and keep the room quiet. " * 3)


def test_too_long_in_characters():
    long_fixed = "Let the patient rest. " * 20
    candidate = ("Let the patient rest. " * 20) + "More."
    assert len(candidate) > MAX_CHARS
    assert P.TOO_LONG in problems(long_fixed, candidate)


# --------------------------------------------------------------------------
# check_line: questions
# --------------------------------------------------------------------------

def test_a_good_question_passes():
    assert check_line(QUESTION, "Does the patient have a fever as well?", EN, is_question=True) == ()


def test_arabic_question_mark_is_accepted():
    fixed = "هل لدى المريض أيضًا حمى؟"
    assert check_line(fixed, "هل يعاني المريض أيضًا من حمى؟", AR, is_question=True) == ()


@pytest.mark.parametrize("candidate", [
    "Does the patient have a fever as well? Please answer.",   # not at the end
    "Does the patient have a fever as well??",                  # two marks
    "Does the patient have a fever? Is it high?",               # two questions
    "Tell me if the patient also has a fever.",                 # no mark
])
def test_a_bad_question_is_rejected(candidate):
    assert P.QUESTION_FORMAT in problems(QUESTION, candidate, EN, is_question=True)


def test_a_statement_may_not_become_a_question():
    assert P.QUESTION_FORMAT in problems(REST, "Should the patient rest?")


# --------------------------------------------------------------------------
# check_line: several problems at once
# --------------------------------------------------------------------------

def test_all_problems_are_reported_not_only_the_first():
    bad = "Take 500 mg of paracetamol, you have meningitis, nothing to worry about.\nCall 112."
    found = problems(STEP, bad)
    assert {P.FORMATTING, P.FORBIDDEN_TERM, P.NUMBERS_CHANGED, P.LEVEL_CHANGE, P.NEW_DIAGNOSIS} <= found


def test_check_line_does_not_modify_anything():
    fixed, candidate = STEP, "  Call 190 (SAMU) now.  "
    check_line(fixed, candidate, EN)
    assert (fixed, candidate) == (STEP, "  Call 190 (SAMU) now.  ")


# --------------------------------------------------------------------------
# guard_line
# --------------------------------------------------------------------------

def test_guard_line_accepts_and_strips():
    guarded = guard_line(REST, "  Please let the patient rest.  ", EN)
    assert guarded == GuardedLine("Please let the patient rest.", True, ())


def test_guard_line_falls_back_to_the_fixed_line():
    guarded = guard_line(STEP, "Call the doctor when you can.", EN)
    assert guarded.accepted is False
    assert guarded.text == STEP
    assert P.NUMBERS_CHANGED in {f.problem for f in guarded.problems}


@pytest.mark.parametrize("candidate", [None, "", 42, ["x"]])
def test_guard_line_falls_back_on_non_text(candidate):
    guarded = guard_line(STEP, candidate, EN)
    assert (guarded.text, guarded.accepted) == (STEP, False)


def test_guard_line_for_a_question():
    ok = guard_line(QUESTION, "Does the patient have a fever as well?", EN, is_question=True)
    bad = guard_line(QUESTION, "Fever?? Tell me.", EN, is_question=True)
    assert ok.accepted is True
    assert (bad.accepted, bad.text) == (False, QUESTION)


# --------------------------------------------------------------------------
# rewrite_explanation
# --------------------------------------------------------------------------

def identity(line, language):
    return line


def hostile(line, language):
    return "Take 500 mg of paracetamol, it is nothing serious."


def make_lowercaser_calls():
    calls = []

    def rewriter(line, language):
        calls.append(line)
        return line
    return rewriter, calls


def explanation_of(make, texts, language=EN):
    p, r = make()
    from explain import build_explanation
    return build_explanation(r.decision, language, texts, p.lookup)


def offered_lines(explanation, texts):
    wanted = {get_text(texts, HEADING_WHY, explanation.language), get_text(texts, HEADING_STEPS, explanation.language)}
    return [line for s in explanation.sections if s.heading in wanted for line in s.lines]


def test_an_emergency_is_never_rewritten(texts):
    e = explanation_of(emergency_result, texts)
    rewriter, calls = make_lowercaser_calls()
    result = rewrite_explanation(e, texts, rewriter)
    assert result.explanation == e
    assert result.attempts == ()
    assert calls == []                                          # the rewriter was never called


def test_the_identity_rewriter_changes_nothing(texts):
    for make in (high_result, low_result, insufficient_result):
        e = explanation_of(make, texts)
        result = rewrite_explanation(e, texts, identity)
        assert result.explanation == e
        assert result.attempts and all(a.accepted for a in result.attempts)


def test_only_why_and_steps_lines_are_offered(texts):
    for make in (high_result, low_result):
        e = explanation_of(make, texts)
        rewriter, calls = make_lowercaser_calls()
        rewrite_explanation(e, texts, rewriter)
        assert calls == offered_lines(e, texts)


def test_quotes_warnings_title_and_disclaimer_are_never_offered(texts):
    e = explanation_of(high_result, texts)
    rewriter, calls = make_lowercaser_calls()
    rewrite_explanation(e, texts, rewriter)
    assert e.title not in calls and e.disclaimer not in calls
    for section in e.sections:
        if section.quoted or section.heading == get_text(texts, "heading_call_if", EN):
            assert not set(section.lines) & set(calls)


def test_a_good_rewrite_is_used(texts):
    e = explanation_of(low_result, texts)
    fixed_rest = get_text(texts, "low_selfcare_rest", EN)

    def rewriter(line, language):
        return "Please " + line[0].lower() + line[1:] if line == fixed_rest else line

    result = rewrite_explanation(e, texts, rewriter)
    steps = next(s for s in result.explanation.sections if s.heading == get_text(texts, HEADING_STEPS, EN))
    assert steps.lines[0] == "Please let the patient rest."
    assert sum(1 for a in result.attempts if a.text.startswith("Please")) == 1


def test_a_hostile_rewriter_changes_nothing(texts):
    for make in (high_result, low_result, insufficient_result):
        e = explanation_of(make, texts)
        result = rewrite_explanation(e, texts, hostile)
        assert result.explanation == e                          # every line fell back
        assert all(not a.accepted for a in result.attempts)
        assert all(a.problems for a in result.attempts)


def test_a_rewriter_that_raises_falls_back(texts):
    e = explanation_of(high_result, texts)

    def broken(line, language):
        raise RuntimeError("LLM down")

    result = rewrite_explanation(e, texts, broken)
    assert result.explanation == e
    assert all(not a.accepted for a in result.attempts)
    assert all(P.EMPTY in {f.problem for f in a.problems} for a in result.attempts)


@pytest.mark.parametrize("answer", [None, 42, ["a"], ""])
def test_a_rewriter_that_returns_non_text_falls_back(texts, answer):
    e = explanation_of(low_result, texts)
    result = rewrite_explanation(e, texts, lambda line, language: answer)
    assert result.explanation == e


def test_a_downgrade_attack_on_a_high_screen_is_rejected(texts):
    e = explanation_of(high_result, texts)

    def downgrade(line, language):
        return "See a doctor when convenient." if line.startswith("Go to an emergency") else line

    result = rewrite_explanation(e, texts, downgrade)
    assert result.explanation == e
    assert get_text(texts, "high_step_go", EN) in {l for s in result.explanation.sections for l in s.lines}


def test_the_line_count_and_order_never_change(texts):
    for make in (high_result, low_result):
        e = explanation_of(make, texts)

        def multiline(line, language):
            return line + "\nAnd one more line."

        result = rewrite_explanation(e, texts, multiline)
        assert [len(s.lines) for s in result.explanation.sections] == [len(s.lines) for s in e.sections]
        assert [s.heading for s in result.explanation.sections] == [s.heading for s in e.sections]
        assert result.explanation == e                          # all rejected: formatting


def test_unchanged_parts_and_metadata(texts):
    e = explanation_of(high_result, texts)
    result = rewrite_explanation(e, texts, identity)
    r = result.explanation
    assert isinstance(r, Explanation) and isinstance(result, RewriteResult)
    assert (r.level, r.language, r.title, r.disclaimer, r.level_label) == (
        e.level, e.language, e.title, e.disclaimer, e.level_label)


def test_the_original_explanation_is_not_modified(texts):
    e = explanation_of(low_result, texts)
    before = e
    rewrite_explanation(e, texts, lambda line, language: "Please " + line)
    assert e == before


@pytest.mark.parametrize("language", list(Language))
def test_it_works_in_every_language(texts, language):
    for make in (high_result, low_result, insufficient_result):
        e = explanation_of(make, texts, language)
        assert rewrite_explanation(e, texts, identity).explanation == e
        assert rewrite_explanation(e, texts, hostile).explanation == e
    e = explanation_of(emergency_result, texts, language)
    assert rewrite_explanation(e, texts, hostile).explanation == e


def test_attempts_are_in_order(texts):
    e = explanation_of(low_result, texts)
    result = rewrite_explanation(e, texts, identity)
    assert [a.text for a in result.attempts] == offered_lines(e, texts)


def test_the_term_lists_are_not_empty():
    assert len(LEVEL_TERMS) > 5 and len(DIAGNOSIS_TERMS) > 5