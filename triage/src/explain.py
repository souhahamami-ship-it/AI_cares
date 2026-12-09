"""Deterministic explanation builder: formats a final triage `Decision` into localized output.

Inputs:
    - A final `Decision` with an assigned `Level`
    - Target `Language` (defaults to `DEFAULT_LANGUAGE` when `None`)
    - Localized template dictionary (`Texts`)
    - Short-answer lookup table (`dict[str, Answer]`), used to filter bare "yes"/"no" quotes

Outputs:
    - `Explanation`: structured, translated output independent of UI styling
    - `render_text(explanation)`: plain-text formatter for CLI and testing

This module uses only pre-reviewed, deterministic templates—no LLM is involved—ensuring
patient-facing guidance remains safe, auditable, and non-diagnostic.

Screen layout by triage level:
    EMERGENCY  title_emergency
               Why                  Reasons from up to 2 matched critical rules
               What was reported    Verbatim patient quotes supporting matched rules
               What to do now       5 standard emergency steps + up to 2 rule-specific actions (numbered)
               Tell the operator    3 escalation prompts
    HIGH       title_high
               Why                  Reasons from up to 2 matched high rules, or insufficient-info notice
               What was reported    Verbatim patient quotes (rule-triggered HIGH only)
               What to do now       3 action steps (numbered)
               Call 190 now if      5 red-flag warning signs
    LOW        title_low
               Why                  2 baseline reassurance/caveat lines
               What to do now       4 self-care steps
               Call 190 now if      5 red-flag warning signs
    All screens conclude with the standard medical disclaimer.

Design decisions:
1. Requires a terminal `Decision` (`final=True` and `level is not None`).
2. Caps reasons at `MAX_REASONS` and rule-specific advice at `MAX_ADVICE` in rule order,
   deduplicating shared keys across rules.
3. Extracts up to `MAX_QUOTES` unique verbatim evidence strings from matched rules,
   filtering out bare short answers ("yes", "non", "la") that lack standalone context.
4. Uses neutral, third-person phrasing ("the patient") and never states a diagnosis.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from answers import Answer, classify
from decision import Decision, Level, Reason
from schema import Language
from text import (
    CALL_IF_KEYS,
    DEFAULT_LANGUAGE,
    DISCLAIMER_KEY,
    EMERGENCY_STEP_KEYS,
    HEADING_CALL_IF,
    HEADING_REPORTED,
    HEADING_STEPS,
    HEADING_TELL_OPERATOR,
    HEADING_WHY,
    HIGH_STEP_KEYS,
    INSUFFICIENT_KEY,
    LEVEL_KEYS,
    LOW_STEP_KEYS,
    LOW_WHY_KEYS,
    OPERATOR_IF_KEYS,
    TITLE_KEYS,
    Texts,
    get_text,
)

MAX_REASONS = 2
MAX_ADVICE = 2
MAX_QUOTES = 4


# --------------------------------------------------------------------------
# Data models and plain-text renderer
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Section:
    """A localized heading and its associated lines.

    Attributes:
        numbered: Format lines as `1. 2. 3.` instead of bullet points.
        quoted: Wrap each line in quotation marks (used for patient evidence).
    """

    heading: str
    lines: tuple[str, ...]
    numbered: bool = False
    quoted: bool = False


@dataclass(frozen=True)
class Explanation:
    level: Level
    language: Language
    level_label: str  # Localized level label (e.g., "EMERGENCY", "URGENCE VITALE")
    title: str
    sections: tuple[Section, ...]
    disclaimer: str


def render_text(explanation: Explanation) -> str:
    """Render an `Explanation` as plain text."""
    out = [explanation.title, ""]
    for section in explanation.sections:
        out.append(section.heading)
        for number, line in enumerate(section.lines, start=1):
            text = f"\u201c{line}\u201d" if section.quoted else line
            prefix = f"{number}. " if section.numbered else "- "
            out.append(prefix + text)
        out.append("")
    out.append(explanation.disclaimer)
    return "\n".join(out)


def _unique(items: Iterable[str]) -> list[str]:
    """Deduplicate items while preserving insertion order."""
    return list(dict.fromkeys(items))


# --------------------------------------------------------------------------
# Section builders
# --------------------------------------------------------------------------

def _reason_keys(decision: Decision) -> list[str]:
    """Return up to `MAX_REASONS` unique template keys explaining an EMERGENCY or HIGH decision."""
    if decision.reason == Reason.INSUFFICIENT_INFORMATION:
        return [INSUFFICIENT_KEY]
    keys = [match.rule.reason_key for match in decision.matches]
    return _unique(keys)[:MAX_REASONS]


def _advice_keys(decision: Decision) -> list[str]:
    """Return up to `MAX_ADVICE` unique rule-specific action keys (critical rules only)."""
    keys = [
        match.rule.advice_key
        for match in decision.matches
        if match.rule.advice_key is not None
    ]
    return _unique(keys)[:MAX_ADVICE]


def _quotes(decision: Decision, lookup: dict[str, Answer]) -> tuple[str, ...]:
    """Extract up to `MAX_QUOTES` unique verbatim evidence quotes, excluding bare short answers."""
    quotes: list[str] = []
    for match in decision.matches:
        for fact in match.evidence:
            text = fact.evidence.strip()
            if classify(text, lookup) is not None:
                continue
            if text not in quotes:
                quotes.append(text)
            if len(quotes) >= MAX_QUOTES:
                break
        if len(quotes) >= MAX_QUOTES:
            break
    return tuple(quotes)


def build_explanation(
    decision: Decision,
    language: Language | None,
    texts: Texts,
    lookup: dict[str, Answer],
) -> Explanation:
    """Construct a localized `Explanation` from a terminal `Decision`."""
    if decision.level is None or not decision.final:
        raise ValueError("Decision must be final and have a level.")

    lang = language or DEFAULT_LANGUAGE

    def translate(keys: Iterable[str]) -> tuple[str, ...]:
        return tuple(get_text(texts, key, lang) for key in keys)

    sections: list[Section] = []

    # 1. Rationale ("Why")
    why_keys = LOW_WHY_KEYS if decision.level == Level.LOW else _reason_keys(decision)
    sections.append(Section(heading=get_text(texts, HEADING_WHY, lang), lines=translate(why_keys)))

    # 2. Patient evidence ("What was reported")
    quotes = _quotes(decision, lookup)
    if quotes:
        sections.append(Section(heading=get_text(texts, HEADING_REPORTED, lang), lines=quotes, quoted=True))

    # 3. Recommended actions ("What to do now")
    if decision.level == Level.EMERGENCY:
        steps_keys = EMERGENCY_STEP_KEYS + tuple(_advice_keys(decision))
        numbered = True
    elif decision.level == Level.HIGH:
        steps_keys = HIGH_STEP_KEYS
        numbered = True
    else:
        steps_keys = LOW_STEP_KEYS
        numbered = False
    sections.append(
        Section(
            heading=get_text(texts, HEADING_STEPS, lang),
            lines=translate(steps_keys),
            numbered=numbered,
        )
    )

    # 4. Escalation warning signs
    if decision.level == Level.EMERGENCY:
        warnings_heading = get_text(texts, HEADING_TELL_OPERATOR, lang)
        warnings_keys = OPERATOR_IF_KEYS
    else:
        warnings_heading = get_text(texts, HEADING_CALL_IF, lang)
        warnings_keys = CALL_IF_KEYS
    sections.append(Section(heading=warnings_heading, lines=translate(warnings_keys)))

    return Explanation(
        level=decision.level,
        language=lang,
        level_label=get_text(texts, LEVEL_KEYS[decision.level], lang),
        title=get_text(texts, TITLE_KEYS[decision.level], lang),
        sections=tuple(sections),
        disclaimer=get_text(texts, DISCLAIMER_KEY, lang),
    )