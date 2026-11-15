"""Verification (layer 1, step 8): the checkpoint for everything the LLM says.

What goes in:   `raw`     what the LLM extractor returned, ALREADY PARSED
                          (turning its text into Python objects is step 13)
                `message` the patient's message, exactly as typed
                `turn`    the turn number of that message
What comes out: a Verified: clean Facts, a list of Issues, and whether the
                output was usable at all.

        patient message -> [LLM extractor, step 13] -> raw (UNTRUSTED)
                                      |
                              verify_extraction        <-- this file
                                      |
                       clean Facts + a report of what was dropped or repaired

The expected shape of `raw`  (any extra key anywhere is IGNORED, never read):
    {
      "language": "fr",                 # optional: en / fr / ar / darija
      "reporter": "other",              # optional: self / other
      "facts": [
        {
          "name": "fever",                          # a FactName
          "status": "present",                      # present / absent / uncertain
          "evidence": "de la fièvre",               # a quote from the message
          "onset": "sudden",                        # optional
          "severity": "severe",                     # optional
          "duration": {"amount": 1, "unit": "day"}, # optional, NEVER a bucket
          "experiencer": "patient"                  # optional (default patient)
        }
      ]
    }

One honest limit: verification proves that the QUOTE exists. It cannot prove
that the STATUS is right ("no chest pain" read as chest_pain present, with a
real quote, passes). That is why the most critical answers go through the
dictionary of step 6, and why the test plan has negation cases.

Decisions behind this file
--------------------------
1. The LLM output is untrusted DATA. The code sets source=CHAT and the turn
   itself. A "level" key (or any other key) can carry nothing: it is never read.
2. Two kinds of failure. A whole output that is not an object, or has no list
   of facts, is NOT USABLE. Otherwise facts are checked ONE BY ONE: a bad fact
   never poisons the good ones.
3. Evidence: first an exact substring of the message. If that fails, a
   tolerant search (case, accents, punctuation, spacing) that returns the REAL
   span of the message, so the stored evidence is always the patient's own
   words. Still not found: the fact is DROPPED (invented).
4. Guiding principle: degrade toward "unknown", never hide a real symptom.
      evidence not found                    -> fact dropped
      bad status                            -> fact dropped (a guess could hide a symptom)
      unknown name, status present/uncertain-> repaired to other_complaint
      unknown name, status absent           -> dropped (denying something unknown is harmless)
      bad onset / severity / duration       -> fact kept, that detail = unknown
      bad experiencer                       -> patient
5. Durations are converted HERE, in code, from {"amount", "unit"}. The LLM
   never chooses a bucket. A bucket given directly is not accepted.
6. retry_recommended: the output was unusable, or a fact was dropped as
   wrong. The pipeline retries once, then keeps what survived. Repairs and
   harmless drops do not trigger a retry.
"""

import math
import unicodedata
from dataclasses import dataclass
from enum import Enum

from schema import (
    Duration,
    Experiencer,
    Fact,
    FactName,
    Language,
    Onset,
    Reporter,
    Severity,
    Source,
    Status,
)

MAX_FACTS = 30          # more than the whole vocabulary: the rest is ignored

# unit -> minutes. (The extractor prompt of step 13 asks for English units.)
UNIT_MINUTES = {
    "minute": 1, "minutes": 1, "min": 1, "mins": 1,
    "hour": 60, "hours": 60, "hr": 60, "hrs": 60,
    "day": 24 * 60, "days": 24 * 60,
    "week": 7 * 24 * 60, "weeks": 7 * 24 * 60,
    "month": 30 * 24 * 60, "months": 30 * 24 * 60,      # a month is 30 days
    "year": 365 * 24 * 60, "years": 365 * 24 * 60,      # a year is 365 days
}


# --------------------------------------------------------------------------
# The result (complete)
# --------------------------------------------------------------------------

class IssueKind(str, Enum):
    # the whole output is unusable
    NOT_AN_OBJECT = "not_an_object"
    NO_FACTS_LIST = "no_facts_list"
    # a fact was dropped because it was wrong (-> retry recommended)
    FACT_NOT_AN_OBJECT = "fact_not_an_object"
    BAD_NAME = "bad_name"
    BAD_STATUS = "bad_status"
    EVIDENCE_NOT_FOUND = "evidence_not_found"
    TOO_MANY_FACTS = "too_many_facts"
    # a fact was dropped, harmlessly (no retry)
    UNKNOWN_NAME_IGNORED = "unknown_name_ignored"
    # a fact was kept but repaired (no retry)
    UNKNOWN_NAME_REPAIRED = "unknown_name_repaired"
    DETAIL_RESET = "detail_reset"
    BAD_LANGUAGE = "bad_language"
    BAD_REPORTER = "bad_reporter"


# issues that mean "something the LLM said was wrong and is gone"
RETRY_KINDS = frozenset({
    IssueKind.NOT_AN_OBJECT,
    IssueKind.NO_FACTS_LIST,
    IssueKind.FACT_NOT_AN_OBJECT,
    IssueKind.BAD_NAME,
    IssueKind.BAD_STATUS,
    IssueKind.EVIDENCE_NOT_FOUND,
    IssueKind.TOO_MANY_FACTS,
})


@dataclass(frozen=True)
class Issue:
    """One thing that was dropped or repaired, and why.

    index  : position of the fact in raw["facts"], or None for a whole-output issue
    detail : a short human-readable explanation (for logs and tests)
    """

    index: int | None
    kind: IssueKind
    detail: str


@dataclass(frozen=True)
class Verified:
    """What verify_extraction returns."""

    facts: tuple[Fact, ...]
    issues: tuple[Issue, ...]
    usable: bool
    language: Language | None
    reporter: Reporter | None

    @property
    def retry_recommended(self) -> bool:
        return (not self.usable) or any(i.kind in RETRY_KINDS for i in self.issues)


# --------------------------------------------------------------------------
# Helpers (complete: read them, you do not have to write them)
# --------------------------------------------------------------------------

def _parse_enum(value, enum_cls):
    """"Present " -> Status.PRESENT. Returns None for anything that is not a
    string naming a member (None, a number, a typo...)."""
    if not isinstance(value, str):
        return None
    try:
        return enum_cls(value.strip().lower())
    except ValueError:
        return None


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Normalize `text` for a tolerant comparison AND remember where each
    normalized character came from.

    Returns (normalized, origin) where origin[i] is the index, in the ORIGINAL
    text, of normalized[i]. That lets us cut the REAL words out of the message
    after finding a match in the normalized version.

    Normalizing means: lowercase, drop accents and Arabic diacritics, drop
    punctuation and symbols, turn any run of spaces or dashes into one space.
        "Il a de la FIÈVRE!"  ->  "il a de la fievre"
        "can't"               ->  "cant"
    """
    chars: list[str] = []
    origin: list[int] = []
    for i, ch in enumerate(text):
        for piece in unicodedata.normalize("NFKD", ch.casefold()):
            category = unicodedata.category(piece)
            if unicodedata.combining(piece) or piece == "\u0640":   # accents, tatweel
                continue
            if piece.isspace() or category == "Pd":                 # spaces and dashes
                if chars and chars[-1] != " ":
                    chars.append(" ")
                    origin.append(i)
            elif category[0] in "PS":                               # ! ? . , ' emoji ...
                continue
            else:
                chars.append(piece)
                origin.append(i)
    if chars and chars[-1] == " ":
        chars.pop()
        origin.pop()
    return "".join(chars), origin


# --------------------------------------------------------------------------
# YOUR PART
#    Pure functions: never modify the arguments, never raise on bad LLM data.
# --------------------------------------------------------------------------

def duration_bucket(amount: object, unit: object) -> Duration:
    """Convert {"amount": 30, "unit": "minute"} into a Duration bucket.

        under 60 minutes                         -> UNDER_1H
        60 minutes up to (not including) 24 h    -> H1_TO_24H
        24 h up to and INCLUDING 7 days          -> D1_TO_7D
        more than 7 days                         -> OVER_7D

    Returns Duration.UNKNOWN (and NEVER raises) when:
      - amount is not a real number: None, "3" (a string), True/False (a bool
        is an int in Python: reject it on purpose), NaN, infinity;
      - amount is zero or negative;
      - unit is not a string, or not a key of UNIT_MINUTES (compare after
        .strip().lower(), so " Days " works).

    Examples:  (30, "minute") -> UNDER_1H      (60, "minutes") -> H1_TO_24H
               (24, "hours") -> D1_TO_7D       (7, "days") -> D1_TO_7D
               (8, "days") -> OVER_7D          (0.5, "hour") -> UNDER_1H

    Hints:
      - isinstance(amount, bool) must be checked BEFORE isinstance(amount, (int, float)).
      - math.isfinite() rejects NaN and infinity.
      - minutes = amount * UNIT_MINUTES[unit]; then compare with 60, 24 * 60, 7 * 24 * 60.
    """
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        return Duration.UNKNOWN
    if not math.isfinite(amount) or amount <= 0:
        return Duration.UNKNOWN
    if not isinstance(unit, str):
        return Duration.UNKNOWN
    factor = UNIT_MINUTES.get(unit.strip().lower())
    if factor is None:
        return Duration.UNKNOWN

    minutes = amount * factor
    if minutes < 60:
        return Duration.UNDER_1H
    if minutes < 24 * 60:
        return Duration.H1_TO_24H
    if minutes <= 7 * 24 * 60:
        return Duration.D1_TO_7D
    return Duration.OVER_7D
def find_evidence(evidence: object, message: str) -> str | None:
    """Return the REAL words of `message` that the quote refers to, or None.

    Rules, in this order:
      1. evidence must be a string; strip it. Empty -> None.
      2. It must contain at least one letter or digit (str.isalnum() on a
         character). A quote like "." or "!!!" is not evidence -> None.
      3. If the stripped quote is an exact substring of the message, return it.
      4. Otherwise search in the normalized versions:
             norm_message, origin = _normalize_with_map(message)
             norm_quote, _        = _normalize_with_map(quote)
         If norm_quote is empty, or not found in norm_message -> None.
         If found at position `start`, the real words are the part of `message`
         from origin[start] to origin[start + len(norm_quote) - 1] INCLUDED.
         Return message[first:last + 1].
    The result is therefore ALWAYS a substring of the message.

    Examples (message = "Il a de la fièvre!"):
        "de la fièvre"   -> "de la fièvre"    (exact)
        "DE LA FIEVRE"   -> "de la fièvre"    (tolerant: the real words come back)
        "il a mal"       -> None              (invented)
        "!!!"            -> None
    """
    if not isinstance(evidence, str):
        return None
    else:
        stripped_evidence = evidence.strip()
        if not stripped_evidence:
            return None
        if not any(c.isalnum() for c in stripped_evidence):
            return None
        if stripped_evidence in message:
            return stripped_evidence
        norm_message, origin = _normalize_with_map(message)
        norm_quote, _ = _normalize_with_map(stripped_evidence)
        if not norm_quote:
            return None
        start = norm_message.find(norm_quote)
        if start == -1:
            return None
        first = origin[start]
        last = origin[start + len(norm_quote) - 1]
        return message[first:last + 1]    

   


def _verify_fact(
    index: int,
    raw: object,
    message: str,
    turn: int,
) -> tuple[Fact | None, list[Issue]]:
    """Check ONE raw fact. Returns (the Fact or None if dropped, the issues).

    Check in this order, and STOP at the first drop:
      1. raw is not a dict                   -> drop, FACT_NOT_AN_OBJECT
      2. status = _parse_enum(raw.get("status"), Status)
         None                                -> drop, BAD_STATUS
      3. quote = find_evidence(raw.get("evidence"), message)
         None                                -> drop, EVIDENCE_NOT_FOUND
      4. name: raw.get("name") must be a non-blank string, else drop, BAD_NAME.
         name = _parse_enum(raw_name, FactName)
         if None (not in the vocabulary):
             status is ABSENT  -> drop, UNKNOWN_NAME_IGNORED
             otherwise         -> name = FactName.OTHER_COMPLAINT, keep the fact,
                                  add an UNKNOWN_NAME_REPAIRED issue
      5. details. For onset (Onset) and severity (Severity):
             key missing or None   -> UNKNOWN, no issue
             valid member          -> use it
             anything else         -> UNKNOWN + a DETAIL_RESET issue
         For duration:
             key missing or None   -> Duration.UNKNOWN, no issue
             a dict                -> duration_bucket(value.get("amount"), value.get("unit"))
             anything else (a string, a bucket name, a number) -> UNKNOWN
             if the key was present and the result is UNKNOWN -> DETAIL_RESET issue
      6. experiencer: missing / None -> PATIENT; a valid member -> use it;
         anything else -> PATIENT + a DETAIL_RESET issue.
      7. Build the Fact:
             Fact(name=..., status=..., onset=..., severity=..., duration=...,
                  experiencer=..., evidence=quote, source=Source.CHAT, turn=turn)
         Never read source, turn or any other key from `raw`.

    Every Issue gets this `index`.
    """
    issues: list[Issue] = []
    if not isinstance(raw, dict):
        return None, [Issue(index, IssueKind.FACT_NOT_AN_OBJECT, f"not an object: {raw!r}")]

    status = _parse_enum(raw.get("status"), Status)
    if status is None:
        return None, [Issue(index, IssueKind.BAD_STATUS, f"bad status: {raw.get('status')!r}")]

    quote = find_evidence(raw.get("evidence"), message)
    if quote is None:
        return None, [Issue(index, IssueKind.EVIDENCE_NOT_FOUND,
                            f"evidence not found: {raw.get('evidence')!r}")]

    raw_name = raw.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None, [Issue(index, IssueKind.BAD_NAME, f"bad name: {raw_name!r}")]
    name = _parse_enum(raw_name, FactName)
    if name is None:
        if status == Status.ABSENT:
            return None, [Issue(index, IssueKind.UNKNOWN_NAME_IGNORED, f"unknown name: {raw_name!r}")]
        name = FactName.OTHER_COMPLAINT
        issues.append(Issue(index, IssueKind.UNKNOWN_NAME_REPAIRED, f"unknown name: {raw_name!r}"))

    details = {}
    for key, enum_cls in (("onset", Onset), ("severity", Severity)):
        value = raw.get(key)
        parsed = _parse_enum(value, enum_cls)
        if parsed is None:
            if value is not None:
                issues.append(Issue(index, IssueKind.DETAIL_RESET, f"bad {key}: {value!r}"))
            parsed = enum_cls.UNKNOWN
        details[key] = parsed

    value = raw.get("duration")
    duration = Duration.UNKNOWN
    if isinstance(value, dict):
        duration = duration_bucket(value.get("amount"), value.get("unit"))
    if value is not None and duration == Duration.UNKNOWN:
        issues.append(Issue(index, IssueKind.DETAIL_RESET, f"bad duration: {value!r}"))
    details["duration"] = duration

    value = raw.get("experiencer")
    experiencer = _parse_enum(value, Experiencer)
    if experiencer is None:
        if value is not None:
            issues.append(Issue(index, IssueKind.DETAIL_RESET, f"bad experiencer: {value!r}"))
        experiencer = Experiencer.PATIENT

    fact = Fact(name=name, status=status, experiencer=experiencer, evidence=quote,
                source=Source.CHAT, turn=turn, **details)
    return fact, issues





def verify_extraction(raw: object, message: str, turn: int) -> Verified:
    """Check a whole extractor output. Never raises.

      - raw is not a dict           -> unusable: no facts, one NOT_AN_OBJECT issue
      - raw["facts"] is not a list  -> unusable: no facts, one NO_FACTS_LIST issue
      - an EMPTY list is fine: usable, no facts, no issues (a vague message
        really can give no facts)
      - more than MAX_FACTS facts   -> only the first MAX_FACTS are checked,
        plus one TOO_MANY_FACTS issue (index None)
      - each fact goes through _verify_fact; keep the facts that survive, in
        order, and collect all issues
      - language: _parse_enum(raw.get("language"), Language). Missing/None ->
        None, no issue. Present but invalid -> None + a BAD_LANGUAGE issue.
      - reporter: same with Reporter and BAD_REPORTER.
      - usable=True once raw["facts"] is a list.
    Facts and issues go into tuples.
    """
    if not isinstance(raw, dict):
        return Verified((), (Issue(None, IssueKind.NOT_AN_OBJECT, f"not an object: {raw!r}"),),
                        False, None, None)
    raw_facts = raw.get("facts")
    if not isinstance(raw_facts, list):
        return Verified((), (Issue(None, IssueKind.NO_FACTS_LIST, "no list of facts"),),
                        False, None, None)

    facts: list[Fact] = []
    issues: list[Issue] = []
    if len(raw_facts) > MAX_FACTS:
        issues.append(Issue(None, IssueKind.TOO_MANY_FACTS,
                            f"{len(raw_facts)} facts, only {MAX_FACTS} checked"))
    for index, raw_fact in enumerate(raw_facts[:MAX_FACTS]):
        fact, fact_issues = _verify_fact(index, raw_fact, message, turn)
        if fact is not None:
            facts.append(fact)
        issues.extend(fact_issues)

    language = _parse_enum(raw.get("language"), Language)
    if language is None and raw.get("language") is not None:
        issues.append(Issue(None, IssueKind.BAD_LANGUAGE, f"bad language: {raw.get('language')!r}"))
    reporter = _parse_enum(raw.get("reporter"), Reporter)
    if reporter is None and raw.get("reporter") is not None:
        issues.append(Issue(None, IssueKind.BAD_REPORTER, f"bad reporter: {raw.get('reporter')!r}"))

    return Verified(tuple(facts), tuple(issues), True, language, reporter)

    