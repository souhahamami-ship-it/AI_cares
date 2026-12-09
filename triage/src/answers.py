"""Deterministic parser for bare short answers ("yes", "no", "I don't know").

Inputs:
    - The patient's raw message
    - The active pending question (`CaseState.pending_question`)
    - The normalized short-answer lookup dictionary (`data/short_answers.json`)

Output:
    - A new `CaseState` with extracted `Fact` records appended and `pending_question`
      cleared, or `None` if the message is not an unambiguous short answer (deferring
      complex or qualified replies to the LLM extractor).

Design decisions:
1. Externalized vocabulary: short-answer tokens live in `short_answers.json` so native
   speakers can add or correct spellings across languages without modifying Python code.
2. Whole-message matching only: "yes" resolves deterministically, whereas "yes but only
   at night" returns `None` for LLM extraction so qualifiers are never lost.
3. Uncertainty preservation: replies like "maybe" or "I don't know" map explicitly to
   `Status.UNCERTAIN`.
4. Verbatim evidence: `evidence` is set to `message.strip()`, guaranteeing downstream
   substring verification checks pass by construction.
5. Attribute asymmetry: a "no" to severity or duration yields no fact (`None`) rather than
   inventing a milder bucket, while still clearing the pending question. `asked_questions`
   is managed upstream by the question builder and is never mutated here.
"""

import json
import re
import unicodedata
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from schema import (
    Attribute,
    CaseState,
    Duration,
    Fact,
    Onset,
    PendingQuestion,
    Severity,
    Source,
    Status,
)

DEFAULT_SHORT_ANSWERS_PATH = Path(__file__).resolve().parent.parent / "data" / "short_answers.json"


class Answer(str, Enum):
    YES = "yes"
    NO = "no"
    UNSURE = "unsure"


# Maps an attribute question to (value_if_yes, value_if_no).
# `None` indicates no value should be inferred from a negative answer.
ATTRIBUTE_VALUES: dict[Attribute, tuple] = {
    Attribute.ONSET: (Onset.SUDDEN, Onset.GRADUAL),
    Attribute.SEVERITY: (Severity.SEVERE, None),
    Attribute.DURATION: (Duration.D1_TO_7D, None),
}


# --------------------------------------------------------------------------
# 1. Normalization and dictionary loading
# --------------------------------------------------------------------------

def normalize(text: str) -> str:
    """Normalize casing, accents, punctuation, repeated letters, and whitespace.

    Examples:
        "  Yes!! " -> "yes"      "YESSSS" -> "yes"      "نعم؟" -> "نعم"
        "لَا" -> "لا"             "إيه" -> "ايه"          "peut-être" -> "peut etre"
        "don't" -> "dont"
    """
    # NFKD decomposes accented/diacritic characters so combining marks can be stripped.
    text = unicodedata.normalize("NFKD", text.casefold())
    kept = []
    for ch in text:
        category = unicodedata.category(ch)
        if unicodedata.combining(ch) or ch == "\u0640":  # Diacritics, accents, and tatweel
            continue
        if category == "Pd":  # Convert dashes into word separators
            kept.append(" ")
        elif category[0] in "PS":  # Strip punctuation and symbols
            continue
        else:
            kept.append(ch)

    # Collapse elongated characters ("yessss" -> "yes") identically for input and dictionary.
    text = re.sub(r"(.)\1+", r"\1", "".join(kept))
    return " ".join(text.split())


class ShortAnswerMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    status: str


class ShortAnswerFile(BaseModel):
    """Schema for `data/short_answers.json`."""
    model_config = ConfigDict(extra="forbid")

    meta: ShortAnswerMeta
    yes: list[str] = Field(min_length=1)
    no: list[str] = Field(min_length=1)
    unsure: list[str] = Field(min_length=1)


def build_lookup(content: ShortAnswerFile) -> dict[str, Answer]:
    """Build a normalized token -> Answer map, raising ValueError on empty or conflicting entries."""
    lookup: dict[str, Answer] = {}
    for answer, words in (
        (Answer.YES, content.yes),
        (Answer.NO, content.no),
        (Answer.UNSURE, content.unsure),
    ):
        for word in words:
            key = normalize(word)
            if not key:
                raise ValueError(f"'{word}' is empty after normalization")
            if lookup.get(key, answer) != answer:
                raise ValueError(
                    f"'{word}' is listed as both {lookup[key].value} and {answer.value}"
                )
            lookup[key] = answer
    return lookup


def load_short_answers(path: Path | str = DEFAULT_SHORT_ANSWERS_PATH) -> dict[str, Answer]:
    """Load and validate `short_answers.json` into a normalized lookup dictionary."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return build_lookup(ShortAnswerFile.model_validate(raw))


# --------------------------------------------------------------------------
# 2. Classification
# --------------------------------------------------------------------------

def classify(text: str, lookup: dict[str, Answer]) -> Answer | None:
    """Return YES, NO, or UNSURE if the entire message matches a known short answer, else None."""
    return lookup.get(normalize(text))


# --------------------------------------------------------------------------
# 3. Fact construction and state transition
# --------------------------------------------------------------------------

def facts_from_answer(
    pending: PendingQuestion,
    answer: Answer,
    message: str,
    turn: int,
) -> list[Fact]:
    """Convert a classified short answer to a pending question into zero or one Fact records."""
    evidence = message.strip()
    if pending.attribute is None:
        status = {
            Answer.YES: pending.yes_status,
            Answer.NO: pending.no_status,
            Answer.UNSURE: Status.UNCERTAIN,
        }[answer]
        return [
            Fact(
                name=pending.target,
                status=status,
                evidence=evidence,
                source=Source.CHAT,
                turn=turn,
            )
        ]

    if answer == Answer.UNSURE:
        return []

    value = ATTRIBUTE_VALUES[pending.attribute][0 if answer == Answer.YES else 1]
    if value is None:
        return []

    return [
        Fact(
            name=pending.target,
            status=Status.PRESENT,
            evidence=evidence,
            source=Source.CHAT,
            turn=turn,
            **{pending.attribute.value: value},
        )
    ]


def apply_short_answer(
    state: CaseState,
    message: str,
    turn: int,
    lookup: dict[str, Answer],
) -> CaseState | None:
    """Apply a short answer to `state` if a question is pending and `message` is unambiguous.

    Returns a deep copy of `state` with new facts appended and `pending_question` cleared,
    or `None` when the message should fall through to full extraction.
    """
    if state.pending_question is None:
        return None
    answer = classify(message, lookup)
    if answer is None:
        return None

    new_facts = facts_from_answer(state.pending_question, answer, message, turn)
    return state.model_copy(
        deep=True,
        update={
            "facts": [*state.facts, *new_facts],
            "pending_question": None,
        },
    )