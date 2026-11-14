#answer
"""Short answers (layer 1, step 6): reading a bare "yes" / "no" / "I don't know".

What goes in:   the patient's message
                the pending question (CaseState.pending_question)
                the dictionary (data/short_answers.json)
What comes out: a NEW CaseState with the answer turned into fact(s) and the
                pending question cleared, or None when the message is not a
                clear short answer (then it is the LLM extractor's job, later).

This file does three things, in this order (same pattern as before):
  1. NORMALIZE text and LOAD the dictionary           (complete)
  2. CLASSIFY a message: YES / NO / UNSURE / None     <-- YOUR PART
  3. BUILD the facts and APPLY them to the state      <-- YOUR PART

Decisions behind this file
--------------------------
1. The dictionary is DATA (short_answers.json), like the rules: a native
   speaker can fix a spelling without reading Python.
2. WHOLE-MESSAGE match only. "yes" is a short answer. "yes but only at night"
   is NOT: it goes to the LLM. A dictionary that searched for words inside
   sentences would misread "no, I mean yes".
3. "I don't know" / "maybe" give status UNCERTAIN, deterministically.
4. The evidence is the patient's own message (stripped), so the "evidence must
   be a real substring of the message" check of step 8 passes by construction.
5. A presence question ("Do you have trouble breathing?") uses the pending
   question's yes_status / no_status. An attribute question ("Did it start
   suddenly?") uses ATTRIBUTE_VALUES below.
6. A "no" to a severity or duration question does NOT invent a value ("not
   severe" does not say whether it is mild or moderate): no new fact, the
   attribute stays unknown. The question still counts as asked, because the
   question builder (step 7) put its id in asked_questions when it asked it.
   So THIS file never touches asked_questions.
7. New facts get the `turn` that the caller passes in.

Schema changes this file needs (see the instructions):
  - schema.Attribute        (moved from checklists.py)
  - PendingQuestion.attribute: Attribute | None = None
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

# data/ sits next to src/:   triage/src/answers.py -> triage/data/short_answers.json
DEFAULT_SHORT_ANSWERS_PATH = Path(__file__).resolve().parent.parent / "data" / "short_answers.json"


class Answer(str, Enum):
    YES = "yes"
    NO = "no"
    UNSURE = "unsure"


# What a clear YES / NO means for an ATTRIBUTE question.
# (value if the patient says yes, value if the patient says no); None = "no value".
#   onset:    "Did it start suddenly?"      yes -> sudden,  no -> gradual
#   severity: "Is it severe?"               yes -> severe,  no -> nothing
#   duration: "A day or more?"              yes -> 1d_to_7d (the lowest bucket
#                                                that answer implies), no -> nothing
ATTRIBUTE_VALUES: dict[Attribute, tuple] = {
    Attribute.ONSET: (Onset.SUDDEN, Onset.GRADUAL),
    Attribute.SEVERITY: (Severity.SEVERE, None),
    Attribute.DURATION: (Duration.D1_TO_7D, None),
}


# --------------------------------------------------------------------------
# 1. Normalizing and loading (complete: read it, you do not have to write it)
# --------------------------------------------------------------------------

def normalize(text: str) -> str:
    """Make different spellings of the same short answer identical.

    "  Yes!! " -> "yes"      "YESSSS" -> "yes"      "نعم؟" -> "نعم"
    "لَا" -> "لا"             "إيه" -> "ايه"          "peut-être" -> "peut etre"
    "don't" -> "dont"
    """
    # casefold: lowercase that also works for other alphabets.
    # NFKD: splits a letter from its accent ("é" -> "e" + a combining accent,
    # "إ" -> "ا" + a combining hamza), so the accent can be dropped next.
    text = unicodedata.normalize("NFKD", text.casefold())
    kept = []
    for ch in text:
        category = unicodedata.category(ch)
        if unicodedata.combining(ch) or ch == "\u0640":   # accents, diacritics, tatweel
            continue
        if category == "Pd":                              # a dash: "peut-etre" -> two words
            kept.append(" ")
        elif category[0] in "PS":                         # ! ? . , ' ؟ ، emoji ...
            continue
        else:
            kept.append(ch)
    # "yessss" -> "yes", "laaaa" -> "la". Applied to the dictionary too, so both
    # sides always agree.
    text = re.sub(r"(.)\1+", r"\1", "".join(kept))
    return " ".join(text.split())                         # trim and collapse spaces


class ShortAnswerMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    status: str


class ShortAnswerFile(BaseModel):
    """The shape of short_answers.json."""
    model_config = ConfigDict(extra="forbid")

    meta: ShortAnswerMeta
    yes: list[str] = Field(min_length=1)
    no: list[str] = Field(min_length=1)
    unsure: list[str] = Field(min_length=1)


def build_lookup(content: ShortAnswerFile) -> dict[str, Answer]:
    """normalized word -> Answer. Raises ValueError on a mistake in the data:
    a word that normalizes to nothing, or one listed under two different answers."""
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
    """Read and validate the dictionary file, return the lookup table.

    - missing file          -> FileNotFoundError
    - broken JSON           -> json.JSONDecodeError
    - wrong content         -> pydantic.ValidationError
    - empty / conflicting word -> ValueError
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return build_lookup(ShortAnswerFile.model_validate(raw))


# --------------------------------------------------------------------------
# 2. Classifying   <-- YOUR PART
# --------------------------------------------------------------------------

def classify(text: str, lookup: dict[str, Answer]) -> Answer | None:
    """Is the WHOLE message a clear YES, NO or UNSURE? Otherwise None.

    "Yes!" -> YES     "laaa" -> NO     "I don't know" -> UNSURE
    "yes but only at night" -> None    "" -> None    "!!!" -> None

    Hint: one line. normalize() the text and look it up. dict.get() returns
    None for a missing key, which is exactly what we want.
    """
    return lookup.get(normalize(text))


# --------------------------------------------------------------------------
# 3. Building facts and applying them   <-- YOUR PART
#    Pure functions: never modify the arguments.
# --------------------------------------------------------------------------

def facts_from_answer(
    pending: PendingQuestion,
    answer: Answer,
    message: str,
    turn: int,
) -> list[Fact]:
    """The fact(s) that a clear short answer produces (a list, possibly empty).

    PRESENCE question (pending.attribute is None): always exactly one fact.
        name     = pending.target
        status   = pending.yes_status if YES, pending.no_status if NO,
                   Status.UNCERTAIN if UNSURE
    ATTRIBUTE question (pending.attribute is set):
        UNSURE                         -> []  (nothing learned)
        otherwise look up the pair in ATTRIBUTE_VALUES[pending.attribute]:
        the first value for YES, the second for NO.
        value is None                  -> []  (do not invent a value)
        else one fact: name = pending.target, status = PRESENT, and the
        attribute set to the value (onset=..., severity=... or duration=...).
    Every fact:
        evidence = message.strip()    source = Source.CHAT    turn = turn
        (experiencer keeps its default: the pending question is about the patient)

    Hints:
      - Fact(name=..., status=..., evidence=..., source=..., turn=..., onset=Onset.SUDDEN)
      - To pass an attribute whose NAME is in a variable, use ** unpacking:
            Fact(..., **{pending.attribute.value: value})
        because pending.attribute.value is "onset", "severity" or "duration".
    """
    evidence = message.strip()
    if pending.attribute is None:
        status = {
            Answer.YES: pending.yes_status,
            Answer.NO: pending.no_status,
            Answer.UNSURE: Status.UNCERTAIN,
        }[answer]
        return [Fact(name=pending.target, status=status, evidence=evidence,
                     source=Source.CHAT, turn=turn)]
    if answer == Answer.UNSURE:
        return []
    value = ATTRIBUTE_VALUES[pending.attribute][0 if answer == Answer.YES else 1]
    if value is None:
        return []
    return [Fact(name=pending.target, status=Status.PRESENT, evidence=evidence,
                 source=Source.CHAT, turn=turn, **{pending.attribute.value: value})]  


def apply_short_answer(
    state: CaseState,
    message: str,
    turn: int,
    lookup: dict[str, Answer],
) -> CaseState | None:
    """Read `message` as the answer to the pending question.

    Return None (nothing to do here) when:
      - there is no pending question, or
      - the message is not a clear short answer.
    Otherwise return a NEW state where:
      - the new fact(s) are APPENDED after the existing ones (never replace);
      - pending_question is None again;
      - everything else is unchanged (asked_questions too, see decision 6).
    The `state` argument is left untouched.

    Hints:
      - classify(...) first, then facts_from_answer(...).
      - state.model_copy(deep=True, update={...}) like in apply_intake.
      - [*state.facts, *new_facts] builds the new list without editing the old one.
    """
    if state.pending_question is None:
        return None
    answer = classify(message, lookup)
    if answer is None:
        return None
    new_facts = facts_from_answer(state.pending_question, answer, message, turn)
    return state.model_copy(deep=True, update={
        "facts": [*state.facts, *new_facts],
        "pending_question": None,
    })