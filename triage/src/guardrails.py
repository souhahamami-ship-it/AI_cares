"""Deterministic output guardrails: validates LLM-rewritten patient guidance before display.

Flow:
    fixed line ---> LLM rewriter ---> check_line ---> approved rewrite
                                           |
                                     any finding?
                                           |
                                 fall back to fixed line

All validation checks are deterministic and compare candidate rewrites against the
pre-reviewed fixed template line.

Design decisions:
1. Line-by-line scope: structure, section order, and line count are fixed in code. The
   rewriter can only paraphrase individual lines; it cannot add, drop, merge, or reorder lines.
2. Strict surface boundaries: `EMERGENCY` screens are never rewritten. Titles, section
   headings, verbatim patient quotes, emergency escalation lists, and disclaimers are
   never rewritten. Only the "Why" and "What to do now" lines of `HIGH` or `LOW` screens
   may be passed to the rewriter.
3. Fail-safe fallback: any validation finding, exception, or empty/non-string output
   automatically reverts to the fixed template line.
4. Auditable rejections: `GuardedLine` records every `Finding` explaining why a rewrite
   was rejected.
5. Diff-based term checks: clinical/level terms are flagged only if newly introduced in
   the rewrite (terms already present in the fixed line remain permitted).

Validation checks (evaluated in order):
    EMPTY            Non-string or whitespace-only output
    FORMATTING       Newlines or markup characters: * # ` < > [ ] { } | \\
    WRONG_SCRIPT     Arabic characters in en/fr, or missing/excessive Latin characters in ar/darija
    WRONG_LANGUAGE   English text in a French screen, or vice versa
    FORBIDDEN_TERM   Medication names or dosages (`text.find_forbidden`)
    NUMBERS_CHANGED  Numeric token set differs from the fixed line (e.g., "190", "48")
    LEVEL_CHANGE     Newly introduced urgency level words or false reassurance phrases
    NEW_DIAGNOSIS    Newly introduced disease names or diagnostic phrasing ("you have ...")
    TOO_SHORT / TOO_LONG  Length outside `[MIN_RATIO, MAX_RATIO]` of fixed line or > `MAX_CHARS`
    QUESTION_FORMAT  Questions require a single trailing `?` or `؟`; statements require none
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

MIN_RATIO = 0.5          # Minimum allowed character length ratio relative to fixed line
MAX_RATIO = 2.0          # Maximum allowed character length ratio relative to fixed line
MAX_CHARS = 300
MAX_LATIN_SHARE = 0.3    # Maximum Latin character share in Arabic/Darija text (allows "SAMU", etc.)
FORMAT_CHARS = frozenset("*#`<>[]{}|\\\n\r")
QUESTION_MARKS = ("?", "\u061f")  # ASCII and Arabic question marks


# --------------------------------------------------------------------------
# Term lists and script markers (case- and accent-insensitive whole-word matching)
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

EN_MARKERS = frozenset({"the", "and", "is", "are", "you", "your", "of", "to", "with", "that", "this", "it"})
FR_MARKERS = frozenset({"le", "la", "les", "un", "une", "des", "du", "de", "est", "et", "pour", "avec", "que", "qui"})

_ARABIC = re.compile(r"[\u0600-\u06FF]")


# --------------------------------------------------------------------------
# Result types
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
    """A single validation failure explaining why a candidate rewrite was rejected."""

    problem: Problem
    detail: str


@dataclass(frozen=True)
class GuardedLine:
    """Outcome of validating a single rewritten line.

    Attributes:
        text: Approved rewrite if `accepted` is True, otherwise the original `fixed` line.
        accepted: Whether the candidate rewrite passed all validation checks.
        problems: Tuple of `Finding` records when rejected; empty when accepted.
    """

    text: str
    accepted: bool
    problems: tuple[Finding, ...] = ()


@dataclass(frozen=True)
class RewriteResult:
    """Outcome of running `rewrite_explanation`, containing the safe explanation and line attempts."""

    explanation: Explanation
    attempts: tuple[GuardedLine, ...]


# Callable signature for line rewriters: (fixed_line, language) -> candidate_rewrite
Rewriter = Callable[[str, Language], str]


# --------------------------------------------------------------------------
# Text normalization and script/language checks
# --------------------------------------------------------------------------

def _fold(text: str) -> str:
    """Lowercase text and strip Unicode accents and Arabic diacritics."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def has_term(text: str, term: str) -> bool:
    """Return True if `term` appears in `text` as a whole word/phrase, ignoring case and accents."""
    pattern = r"(?<!\w)" + re.escape(_fold(term)) + r"(?!\w)"
    return re.search(pattern, _fold(text)) is not None


def language_problem(text: str, language: Language) -> Finding | None:
    """Validate script and language alignment for `text`, returning a `Finding` if mismatched."""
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
# Line and explanation guards
# --------------------------------------------------------------------------

def extract_numbers(text: str) -> set[str]:
    """Extract all numeric tokens as canonical base-10 strings (handles Western and Arabic-Indic digits)."""
    return {str(int(num)) for num in re.findall(r"\d+", text)}


def new_terms(fixed: str, candidate: str, terms: Iterable[str]) -> list[str]:
    """Return terms from `terms` that appear in `candidate` but were not present in `fixed`."""
    return [term for term in terms if has_term(candidate, term) and not has_term(fixed, term)]


def check_line(
    fixed: str,
    candidate: object,
    language: Language,
    is_question: bool = False,
) -> tuple[Finding, ...]:
    """Validate `candidate` against `fixed` and return all detected `Finding` violations."""
    if not isinstance(candidate, str) or not candidate.strip():
        return (Finding(Problem.EMPTY, "candidate is not a string or is blank"),)

    findings: list[Finding] = []
    text = candidate.strip()

    if any(char in FORMAT_CHARS for char in text):
        findings.append(Finding(Problem.FORMATTING, "contains formatting characters"))

    lang_problem = language_problem(text, language)
    if lang_problem:
        findings.append(lang_problem)

    for term in find_forbidden(text):
        findings.append(Finding(Problem.FORBIDDEN_TERM, f"contains forbidden term: {term}"))

    if extract_numbers(fixed) != extract_numbers(text):
        findings.append(Finding(Problem.NUMBERS_CHANGED, "numbers changed"))

    if new_terms(fixed, text, LEVEL_TERMS + REASSURING_TERMS):
        findings.append(Finding(Problem.LEVEL_CHANGE, "level change detected"))

    if new_terms(fixed, text, DIAGNOSIS_TERMS):
        findings.append(Finding(Problem.NEW_DIAGNOSIS, "new diagnosis detected"))

    if len(text) > MAX_CHARS or len(text) > MAX_RATIO * len(fixed):
        findings.append(Finding(Problem.TOO_LONG, "text is too long"))
    if len(text) < MIN_RATIO * len(fixed):
        findings.append(Finding(Problem.TOO_SHORT, "text is too short"))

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
    """Validate `candidate` and return a `GuardedLine` falling back to `fixed` on any violation."""
    findings = check_line(fixed, candidate, language, is_question)
    if findings:
        return GuardedLine(text=fixed, accepted=False, problems=findings)
    return GuardedLine(text=candidate.strip(), accepted=True)


def rewrite_explanation(
    explanation: Explanation,
    texts: Texts,
    rewriter: Rewriter,
) -> RewriteResult:
    """Safely rewrite eligible sections of an `Explanation` through `guard_line`.

    `EMERGENCY` explanations are returned untouched without invoking `rewriter`.
    For `HIGH` and `LOW`, only non-quoted "Why" and "What to do now" lines are
    passed to `rewriter`; any error or validation failure falls back to the fixed line.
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