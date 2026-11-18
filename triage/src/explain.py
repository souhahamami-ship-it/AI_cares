#build the explanation
"""Explanation builder (layer 1, step 10b): from a final decision to a screen.

What goes in:   a FINAL Decision (step 3)
                the language (CaseState.language, may be None)
                the Texts (texts.py)
                the short-answer lookup (step 6), to skip bare "yes" / "no"
What comes out: an Explanation: structured, already translated, no styling.
                render_text(explanation) prints it as plain text.

No LLM is involved: only fixed, reviewed text. Step 14 may rewrite the result
later, and step 11 will check that rewrite against THIS text, so this is also
the fallback that is always safe to show.

The screens (headings are translated; "->" shows where the text comes from):

  EMERGENCY  title_emergency
             Why             the reason of up to 2 critical rules
             What was reported   the patient's own words (quotes)
             What to do now  5 universal steps + up to 2 advice lines (numbered)
             Tell the operator at once if   3 lines
  HIGH       title_high
             Why             the reason of up to 2 high rules, OR the honest
                             "not enough information" sentence
             What was reported   quotes (rule-based HIGH only)
             What to do now  3 steps (numbered)
             Call 190 now if     5 lines
  LOW        title_low
             Why             2 fixed lines ("no warning signs", "not a proof")
             What to do now  4 self-care lines
             Call 190 now if     5 lines
  every screen ends with the disclaimer.

Decisions behind this file
--------------------------
1. A result is only built from a FINAL decision that has a level.
2. At most MAX_REASONS reasons and MAX_ADVICE advice lines, in rule-file
   order, without duplicates (two chest-pain rules share one advice key).
3. Quotes are the patient's own words, taken from the evidence of the rules
   that fired. Duplicates are removed, at most MAX_QUOTES are kept. A bare
   short answer ("yes", "non", "la") is NOT a useful quote, so it is skipped.
4. Texts are neutral ("the patient") and never diagnose.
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
# The result and the renderer (complete)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Section:
    """A heading and its lines, already translated.

    numbered : show "1. 2. 3." instead of bullets
    quoted   : the lines are the patient's own words (shown between quotes)
    """

    heading: str
    lines: tuple[str, ...]
    numbered: bool = False
    quoted: bool = False


@dataclass(frozen=True)
class Explanation:
    level: Level
    language: Language
    level_label: str       # the translated level name ("EMERGENCY", "URGENCE VITALE"...)
    title: str
    sections: tuple[Section, ...]
    disclaimer: str


def render_text(explanation: Explanation) -> str:
    """Plain text, for a first interface and for tests."""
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
    """Remove repeats, keep the first of each, keep the order (complete)."""
    return list(dict.fromkeys(items))


# --------------------------------------------------------------------------
# YOUR PART
#    Pure functions: never modify the arguments.
# --------------------------------------------------------------------------

def _reason_keys(decision: Decision) -> list[str]:
    """The text keys for the "Why" section of an EMERGENCY or HIGH result.

      - decision.reason is Reason.INSUFFICIENT_INFORMATION -> [INSUFFICIENT_KEY]
        (the honest sentence: it never invents a reason)
      - otherwise: the reason_key of each match in decision.matches, in order,
        without duplicates, at most MAX_REASONS.

    Each item of decision.matches is a RuleMatch: match.rule.reason_key.
    Hint: _unique(...) then a slice [:MAX_REASONS].
    """
    if decision.reason == Reason.INSUFFICIENT_INFORMATION:
        return [INSUFFICIENT_KEY]
    keys = [match.rule.reason_key for match in decision.matches]
    return _unique(keys)[:MAX_REASONS]


def _advice_keys(decision: Decision) -> list[str]:
    """The advice keys for the "What to do now" section of an EMERGENCY.

    The advice_key of each match (match.rule.advice_key), in order, skipping
    None, without duplicates, at most MAX_ADVICE.
    (Only critical rules have one. For any other level this returns [].)
    """
    keys = [
        match.rule.advice_key
        for match in decision.matches
        if match.rule.advice_key is not None
    ]
    return _unique(keys)[:MAX_ADVICE]


def _quotes(decision: Decision, lookup: dict[str, Answer]) -> tuple[str, ...]:
    """The patient's own words behind the decision.

    For each match in decision.matches, for each fact in match.evidence
    (a RuleMatch holds .evidence, a tuple of Facts), in order:
      - text = fact.evidence.strip()
      - skip it if classify(text, lookup) is not None (a bare yes / no / "I
        don't know" says nothing to the reader)
      - skip it if the same text was already kept
    Stop at MAX_QUOTES. Return a tuple.
    """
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
    """Build the screen for a final decision.

    Raise ValueError if decision.level is None or decision.final is False.

    Then:
      lang = language or DEFAULT_LANGUAGE
      t(key) = get_text(texts, key, lang)

    Sections, in this order (see the module docstring):
      1. WHY:   heading HEADING_WHY.
                LOW -> the lines are LOW_WHY_KEYS.
                otherwise -> the lines are _reason_keys(decision).
      2. REPORTED: only if _quotes(decision, lookup) is not empty:
                Section(t(HEADING_REPORTED), quotes, quoted=True).
                (A LOW decision has no matches, so it has none.)
      3. STEPS: heading HEADING_STEPS, numbered for EMERGENCY and HIGH
                (not for LOW):
                EMERGENCY -> EMERGENCY_STEP_KEYS + _advice_keys(decision)
                HIGH      -> HIGH_STEP_KEYS
                LOW       -> LOW_STEP_KEYS
      4. WARNINGS:
                EMERGENCY -> heading HEADING_TELL_OPERATOR, lines OPERATOR_IF_KEYS
                HIGH, LOW -> heading HEADING_CALL_IF, lines CALL_IF_KEYS
    Finally:
      Explanation(level=decision.level, language=lang,
                  level_label=t(LEVEL_KEYS[level]), title=t(TITLE_KEYS[level]),
                  sections=tuple(sections), disclaimer=t(DISCLAIMER_KEY))

    Hint: write a tiny helper inside the function that turns a list of keys
    into a tuple of translated lines:  lines = lambda keys: tuple(t(k) for k in keys)
    """
    if decision.level is None or not decision.final:
        raise ValueError("Decision must be final and have a level.")
    lang = language or DEFAULT_LANGUAGE
    t = lambda key: get_text(texts, key, lang)

    sections: list[Section] = []

    # 1. WHY section
    if decision.level == Level.LOW:
        why_lines = tuple(t(k) for k in LOW_WHY_KEYS)
    else:
        why_lines = tuple(t(k) for k in _reason_keys(decision))
    sections.append(Section(heading=t(HEADING_WHY), lines=why_lines))

    # 2. REPORTED section (only if there are quotes)
    quotes = _quotes(decision, lookup)
    if quotes:
        sections.append(Section(heading=t(HEADING_REPORTED), lines=quotes, quoted=True))

    # 3. STEPS section
    if decision.level == Level.EMERGENCY:
        steps_keys = EMERGENCY_STEP_KEYS + tuple(_advice_keys(decision))
        numbered = True
    elif decision.level == Level.HIGH:
        steps_keys = HIGH_STEP_KEYS
        numbered = True
    else:  # Level.LOW
        steps_keys = LOW_STEP_KEYS
        numbered = False
    steps_lines = tuple(t(k) for k in steps_keys)
    sections.append(Section(heading=t(HEADING_STEPS), lines=steps_lines, numbered=numbered))

    # 4. WARNINGS section
    if decision.level == Level.EMERGENCY:
        warnings_heading = t(HEADING_TELL_OPERATOR)
        warnings_lines = tuple(t(k) for k in OPERATOR_IF_KEYS)
    else:  # HIGH or LOW
        warnings_heading = t(HEADING_CALL_IF)
        warnings_lines = tuple(t(k) for k in CALL_IF_KEYS)
    sections.append(Section(heading=warnings_heading, lines=warnings_lines))

    return Explanation(
        level=decision.level,
        language=lang,
        level_label=t(LEVEL_KEYS[decision.level]),
        title=t(TITLE_KEYS[decision.level]),
        sections=tuple(sections),
        disclaimer=t(DISCLAIMER_KEY),
    )