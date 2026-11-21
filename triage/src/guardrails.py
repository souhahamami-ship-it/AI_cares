"""Guardrails (layer 1, step 11): check what an LLM rewrote, before a patient sees it.

Today every sentence on the final screen is fixed, reviewed text (step 10), so
it is safe by construction. In step 14 the LLM may REWORD some lines. An LLM
can do harm in ways nobody can predict: drop "190", add a medicine, name a
disease, say "no need to worry", answer in the wrong language. This file is the
code that stands between "the LLM rewrote this line" and "the patient sees it".

        fixed line (step 10) ---> LLM rewrite ---> check_line ---> shown
                                                       |
                                                 any problem?
                                                       |
                                               the FIXED line is shown

The checks compare the rewrite with the FIXED line. Everything is plain code:
no LLM, nothing to "trust".

Decisions behind this file
--------------------------
1. LINE BY LINE. The code decides which headings and lines exist. The LLM can
   only reword a line; it can never add, remove, reorder or merge lines.
2. The EMERGENCY screen is never rewritten. Neither are the title, the
   headings, the patient's own quotes, the "call 190 if" lists, the operator
   list or the disclaimer. Only the "Why" and "What to do now" lines of a HIGH
   or LOW screen can be offered to the LLM.
3. ANY failure falls back to the fixed line: a failed check, an exception,
   an empty or non-text answer.
4. The result says WHY a rewrite was rejected (a list of Findings), so tests
   and logs can explain every rejection.
5. NEW TERMS ONLY. A word is a problem only when the rewrite contains it and
   the fixed line does not. ("stroke" is fine in a line that already says
   "stroke".)
6. An honest limit: code cannot prove that a reworded sentence is medically
   faithful. The word lists below are a safety net, not a proof. The real
   protection is the structure: line by line, fixed fallback, and an
   EMERGENCY screen that is never rewritten.

The checks (each one gives a Finding with a Problem):
    EMPTY            nothing, or not a string
    FORMATTING       a newline, or markup characters: * # ` < > [ ] { } | \\
    WRONG_SCRIPT     Arabic letters in en/fr; no (or mostly Latin) letters in ar/darija
    WRONG_LANGUAGE   an English line written in French, or the opposite
    FORBIDDEN_TERM   a medication name or a dose (texts.find_forbidden)
    NUMBERS_CHANGED  the set of numbers differs from the fixed line ("190", "48")
    LEVEL_CHANGE     a new level word ("low", "urgence") or a reassurance ("no need to worry")
    NEW_DIAGNOSIS    a new disease name, or "you have ..."
    TOO_SHORT/TOO_LONG   outside half to double the fixed line, or over 300 characters
    QUESTION_FORMAT  a question must contain exactly one "?" or "؟", at the end;
                     a statement must contain none
"""

import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from enum import Enum

from decision import Level
from explain import Explanation
from schema import Language
from text import HEADING_STEPS, HEADING_WHY, Texts, find_forbidden, get_text

MIN_RATIO = 0.5          # a rewrite may not be shorter than half of the fixed line...
MAX_RATIO = 2.0          # ...nor longer than double
MAX_CHARS = 300
MAX_LATIN_SHARE = 0.3    # in an Arabic line, at most 30% Latin letters (room for "SAMU")
FORMAT_CHARS = frozenset("*#`<>[]{}|\\\n\r")
QUESTION_MARKS = ("?", "\u061f")        # ? and the Arabic question mark


# --------------------------------------------------------------------------
# The word lists (complete). Matching ignores case and accents, and uses
# whole words only ("low" does not match "slow" or "below").
# --------------------------------------------------------------------------

LEVEL_TERMS = (
    "emergency", "emergencies", "urgent", "high", "low",
    "urgence", "urgences", "urgent", "faible", "eleve", "elevee",
    "حالة طارئة", "طارئة", "منخفض", "مرتفع", "عالي", "خفيف", "مستعجلة",
)
REASSURING_TERMS = (
    "no need to", "nothing to worry", "nothing serious", "not serious", "no problem",
    "do not worry", "don't worry", "dont worry", "no cause for concern", "will be fine",
    "will pass", "just a", "probably nothing",
    "pas besoin", "pas d'inquietude", "ne vous inquietez pas", "rien de grave", "pas grave",
    "pas de souci", "ce n'est rien",
    "لا داعي", "لا تقلق", "ليس خطيرا", "ما تقلقش", "ما تخافش", "ما فماش خطر",
)
DIAGNOSIS_TERMS = (
    "cancer", "tumor", "tumour", "meningitis", "heart attack", "pneumonia", "appendicitis",
    "sepsis", "covid", "stroke", "infection", "diagnosed", "diagnosis", "suffering from",
    "suffers from", "you have", "he has", "she has", "the patient has",
    "tumeur", "meningite", "infarctus", "pneumonie", "appendicite", "avc", "diagnostique",
    "souffre de", "vous avez", "le patient a",
    "سرطان", "التهاب السحايا", "ذبحة", "التهاب رئوي", "سكتة دماغية", "جلطة دماغية", "تم تشخيص",
)

# Small word lists to tell an English line from a French one.
EN_MARKERS = frozenset({"the", "and", "is", "are", "you", "your", "of", "to", "with", "that", "this", "it"})
FR_MARKERS = frozenset({"le", "la", "les", "un", "une", "des", "du", "de", "est", "et", "pour", "avec", "que", "qui"})

_ARABIC = re.compile(r"[\u0600-\u06FF]")


# --------------------------------------------------------------------------
# The results (complete)
# --------------------------------------------------------------------------

class Problem(str, Enum):
    EMPTY = "empty"
    FORMATTING = "formatting"
    WRONG_SCRIPT = "wrong_script"
    WRONG_LANGUAGE = "wrong_language"
    FORBIDDEN_TERM = "forbidden_term"
    NUMBERS_CHANGED = "numbers_changed"
    LEVEL_CHANGE = "level_change"
    NEW_DIAGNOSIS = "new_diagnosis"
    TOO_SHORT = "too_short"
    TOO_LONG = "too_long"
    QUESTION_FORMAT = "question_format"


@dataclass(frozen=True)
class Finding:
    """One reason to reject a rewrite."""

    problem: Problem
    detail: str


@dataclass(frozen=True)
class GuardedLine:
    """What guard_line decided for one line.

    text     : what to SHOW (the rewrite if it passed, the fixed line if not)
    accepted : True only when the rewrite passed every check
    problems : why it was rejected (empty when accepted)
    """

    text: str
    accepted: bool
    problems: tuple[Finding, ...] = ()


@dataclass(frozen=True)
class RewriteResult:
    """What rewrite_explanation returns: the explanation to show, and one
    GuardedLine per line that was offered to the rewriter."""

    explanation: Explanation
    attempts: tuple[GuardedLine, ...]


# (fixed line, language) -> the rewritten line.  Step 14 plugs the LLM in here.
Rewriter = Callable[[str, Language], str]


# --------------------------------------------------------------------------
# Helpers (complete: read them, you do not have to write them)
# --------------------------------------------------------------------------

def _fold(text: str) -> str:
    """Lowercase and drop accents / Arabic diacritics, for comparisons."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def has_term(text: str, term: str) -> bool:
    """Is `term` in `text` as whole word(s), ignoring case and accents?"""
    pattern = r"(?<!\w)" + re.escape(_fold(term)) + r"(?!\w)"
    return re.search(pattern, _fold(text)) is not None


def language_problem(text: str, language: Language) -> Finding | None:
    """Is `text` written in the wrong script or the wrong language? None = fine.

    ar / darija : must contain Arabic letters, and at most MAX_LATIN_SHARE Latin ones.
    en / fr     : must contain NO Arabic letter; and an English line may not
                  look French (and the opposite) by the marker words above.
    """
    arabic = len(_ARABIC.findall(text))
    latin = sum(1 for ch in text if ch.isalpha() and not _ARABIC.match(ch))
    if language in (Language.AR, Language.DARIJA):
        if arabic == 0:
            return Finding(Problem.WRONG_SCRIPT, "no Arabic letters")
        if latin > MAX_LATIN_SHARE * (arabic + latin):
            return Finding(Problem.WRONG_SCRIPT, "too many Latin letters")
        return None
    if arabic:
        return Finding(Problem.WRONG_SCRIPT, "Arabic letters in a Latin-script language")
    words = re.findall(r"[a-z]+", _fold(text))
    english = sum(word in EN_MARKERS for word in words)
    french = sum(word in FR_MARKERS for word in words)
    if language == Language.EN and french >= 2 and french > english:
        return Finding(Problem.WRONG_LANGUAGE, "looks French")
    if language == Language.FR and english >= 2 and english > french:
        return Finding(Problem.WRONG_LANGUAGE, "looks English")
    return None


# --------------------------------------------------------------------------
# YOUR PART
#    Pure functions: never modify the arguments, never raise on bad input.
# --------------------------------------------------------------------------

def extract_numbers(text: str) -> set[str]:
    """The set of numbers written in `text`, as canonical strings.

        "Call 190 (SAMU) now."          -> {"190"}
        "within 48 hours"               -> {"48"}
        "٤٨ ساعة"  (Arabic digits)      -> {"48"}      same number, another script
        "007"                           -> {"7"}        no leading zeros
        "190 and 190"                   -> {"190"}      a set: repeats vanish
        "1.5"                           -> {"1", "5"}   (a decimal is two numbers: fine)
        "no digits here"                -> set()

    Hints:
      - re.findall(r"\\d+", text): in Python 3, \\d also matches Arabic-Indic digits.
      - int("٤٨") == 48, so str(int(m)) gives the canonical form.
    """
    numbers = re.findall(r"\d+", text)
    set_numbers = {str(int(num)) for num in numbers}
    return set_numbers


def new_terms(fixed: str, candidate: str, terms: Iterable[str]) -> list[str]:
    """The terms that are in `candidate` but NOT in `fixed` (decision 5).

    Use has_term for both (it ignores case and accents and matches whole words).
    Keep the order of `terms`.

        fixed = "Go to an emergency department today."
        candidate = "This is an emergency, go today."
        new_terms(fixed, candidate, ["emergency", "low"])  ->  []      (already in the fixed line)

        fixed = "Let the patient rest."
        candidate = "This is a low risk situation."
        new_terms(fixed, candidate, ["emergency", "low"])  ->  ["low"]
    """
    new_terms_list = [term for term in terms if has_term(candidate, term) and not has_term(fixed, term)]
    return new_terms_list

def check_line(
    fixed: str,
    candidate: object,
    language: Language,
    is_question: bool = False,
) -> tuple[Finding, ...]:
    """Run every check. Returns ALL the findings (empty tuple = the rewrite is fine).

    1. If candidate is not a string, or blank: return ONE Finding(EMPTY, ...) and stop.
    2. text = candidate.strip(). Then run ALL the checks below (do not stop at
       the first problem) and collect the findings, in this order:
         FORMATTING       any character of FORMAT_CHARS in text
         WRONG_SCRIPT / WRONG_LANGUAGE   language_problem(text, language), if not None
         FORBIDDEN_TERM   one Finding per item of find_forbidden(text)
         NUMBERS_CHANGED  extract_numbers(fixed) != extract_numbers(text)
         LEVEL_CHANGE     new_terms(fixed, text, LEVEL_TERMS + REASSURING_TERMS) not empty
         NEW_DIAGNOSIS    new_terms(fixed, text, DIAGNOSIS_TERMS) not empty
         TOO_LONG         len(text) > MAX_CHARS or len(text) > MAX_RATIO * len(fixed)
         TOO_SHORT        len(text) < MIN_RATIO * len(fixed)
         QUESTION_FORMAT  marks = how many characters of text are in QUESTION_MARKS;
                          a question (is_question=True) needs marks == 1 AND
                          text.endswith(QUESTION_MARKS); a statement needs marks == 0.
    The `detail` of a Finding is a short human-readable string.

    Hint: build a list `findings`, append to it, and return tuple(findings).
    """
    findings = []

    # Check if candidate is a string and not blank
    if not isinstance(candidate, str) or not candidate.strip():
        findings.append(Finding(Problem.EMPTY, "candidate is not a string or is blank"))
        return tuple(findings)

    text = candidate.strip()

    # Check for formatting issues
    if any(char in FORMAT_CHARS for char in text):
        findings.append(Finding(Problem.FORMATTING, "contains formatting characters"))

    # Check for wrong script or language
    lang_problem = language_problem(text, language)
    if lang_problem:
        findings.append(lang_problem)

    # Check for forbidden terms
    forbidden_terms = find_forbidden(text)
    for term in forbidden_terms:
        findings.append(Finding(Problem.FORBIDDEN_TERM, f"contains forbidden term: {term}"))

    # Check for numbers changed
    if extract_numbers(fixed) != extract_numbers(text):
        findings.append(Finding(Problem.NUMBERS_CHANGED, "numbers changed"))

    # Check for level change
    if new_terms(fixed, text, LEVEL_TERMS + REASSURING_TERMS):
        findings.append(Finding(Problem.LEVEL_CHANGE, "level change detected"))

    # Check for new diagnosis
    if new_terms(fixed, text, DIAGNOSIS_TERMS):
        findings.append(Finding(Problem.NEW_DIAGNOSIS, "new diagnosis detected"))

    # Check for length issues
    if len(text) > MAX_CHARS or len(text) > MAX_RATIO * len(fixed):
        findings.append(Finding(Problem.TOO_LONG, "text is too long"))
    if len(text) < MIN_RATIO * len(fixed):
        findings.append(Finding(Problem.TOO_SHORT, "text is too short"))

    # Check question format
    marks = sum(1 for char in text if char in QUESTION_MARKS)
    if is_question:
        if marks != 1 or not text.endswith(QUESTION_MARKS):
            findings.append(Finding(Problem.QUESTION_FORMAT, "question format incorrect"))
    else:
        if marks != 0:
            findings.append(Finding(Problem.QUESTION_FORMAT, "statement contains question mark"))

    return tuple(findings)


def guard_line(
    fixed: str,
    candidate: object,
    language: Language,
    is_question: bool = False,
) -> GuardedLine:
    """Decide what to SHOW for one line (decision 3).

    findings = check_line(...)
      - any finding -> GuardedLine(text=fixed, accepted=False, problems=findings)
      - none        -> GuardedLine(text=candidate.strip(), accepted=True)
    """
    findings = check_line(fixed, candidate, language, is_question)
    if findings:
        return GuardedLine(text=fixed, accepted=False, problems=findings)
    else:
        return GuardedLine(text=candidate.strip(), accepted=True)


def rewrite_explanation(
    explanation: Explanation,
    texts: Texts,
    rewriter: Rewriter,
) -> RewriteResult:
    """Offer the rewritable lines of an explanation to `rewriter`, through the guard.

    Rules:
      - An EMERGENCY explanation is returned UNCHANGED, with no attempts, and
        the rewriter is never called (decision 2).
      - For HIGH and LOW, only the lines of two sections are offered: the one
        whose heading is get_text(texts, HEADING_WHY, explanation.language) and
        the one whose heading is get_text(texts, HEADING_STEPS, explanation.language).
        Never a section with quoted=True.
        Every other section is kept exactly as it is.
      - For each offered line:
            try:   candidate = rewriter(fixed_line, explanation.language)
            except Exception:   candidate = None        (decision 3)
            guarded = guard_line(fixed_line, candidate, explanation.language)
        use guarded.text as the new line, and record `guarded` in the attempts.
      - The number and the order of the lines never change (decision 1).
    Return RewriteResult(new explanation, tuple of attempts).

    Hint: dataclasses.replace(section, lines=...) and replace(explanation,
    sections=...) build modified copies of the frozen dataclasses (`replace`
    is already imported).
    """
    if explanation.level == Level.EMERGENCY:
        return RewriteResult(explanation, ())
    language = explanation.language
    rewritable = {
        get_text(texts, HEADING_WHY, language),
        get_text(texts, HEADING_STEPS, language),
    }
    sections = []
    attempts = []    
    for section in explanation.sections:
        if section.quoted or section.heading not in rewritable:
            sections.append(section)
            continue
        lines = []
        for fixed_line in section.lines:
            try:
                candidate = rewriter(fixed_line, language)
            except Exception:
                candidate = None
            guarded = guard_line(fixed_line, candidate, language)
            attempts.append(guarded)
            lines.append(guarded.text)
        sections.append(replace(section, lines=tuple(lines)))
    return RewriteResult(replace(explanation, sections=tuple(sections)), tuple(attempts))