"""Extraction verification layer: validates, grounds, and normalizes untrusted LLM output.

Flow:
    patient message -> LLM extractor -> raw dict (untrusted)
                                           |
                                   verify_extraction
                                           |
                      Verified(facts, issues, usable, language, reporter)

Expected input shape (extra keys are ignored):
    {
      "language": "fr",                 # optional: en / fr / ar / darija
      "reporter": "other",              # optional: self / other
      "facts": [
        {
          "name": "fever",                          # FactName member
          "status": "present",                      # present / absent / uncertain
          "evidence": "de la fièvre",               # verbatim quote from message
          "onset": "sudden",                        # optional
          "severity": "severe",                     # optional
          "duration": {"amount": 1, "unit": "day"}, # optional structured quantity
          "experiencer": "patient"                  # optional (defaults to patient)
        }
      ]
    }

Scope boundary:
    Verification enforces structural validity, closed vocabularies, and verbatim quote
    grounding against the user's message. Semantic negation polarity ("no chest pain"
    misclassified as present with a valid quote) cannot be caught by string matching alone
    and is mitigated via deterministic short-answer parsing and negation test suites.

Design decisions:
1. Zero trust in model metadata: `source` (`Source.CHAT`) and `turn` are stamped by code;
   any model-emitted triage level or extra fields are ignored.
2. Fault isolation: non-dict payloads or missing `facts` lists fail as `usable=False`;
   otherwise facts are validated independently so one malformed item never drops valid ones.
3. Verbatim evidence grounding: requires an exact substring match first, falling back to
   accent-, case-, punctuation-, and whitespace-insensitive alignment mapped back to the
   exact character span in `message`. Unmatched quotes are dropped as hallucinations.
4. Fail-safe degradation toward `unknown`:
     - Missing/unmatched evidence            -> drop fact
     - Invalid status                        -> drop fact (never guess polarity)
     - Unknown symptom name (present/uncertain) -> repair to `FactName.OTHER_COMPLAINT`
     - Unknown symptom name (absent)         -> drop harmlessly
     - Invalid onset / severity / duration   -> keep fact, reset attribute to `unknown`
     - Invalid experiencer                   -> keep fact, default to `Experiencer.PATIENT`
5. Deterministic duration bucketing: raw `{"amount", "unit"}` quantities are converted
   to `Duration` buckets in code; direct bucket strings from the LLM are rejected.
6. Targeted retry signal: `retry_recommended` is True only when the payload is unusable
   or a fact was dropped due to an extraction error (harmless repairs do not trigger retries).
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

MAX_FACTS = 30  # Upper bound on extracted facts per turn; excess items are ignored

# Conversion factors from normalized unit strings to minutes
UNIT_MINUTES = {
    "minute": 1, "minutes": 1, "min": 1, "mins": 1,
    "hour": 60, "hours": 60, "hr": 60, "hrs": 60,
    "day": 24 * 60, "days": 24 * 60,
    "week": 7 * 24 * 60, "weeks": 7 * 24 * 60,
    "month": 30 * 24 * 60, "months": 30 * 24 * 60,
    "year": 365 * 24 * 60, "years": 365 * 24 * 60,
}


# --------------------------------------------------------------------------
# Verification result and issue types
# --------------------------------------------------------------------------

class IssueKind(str, Enum):
    # Payload-level failures (unusable)
    NOT_AN_OBJECT = "not_an_object"
    NO_FACTS_LIST = "no_facts_list"
    # Fact-level drops due to extraction errors (triggers retry recommendation)
    FACT_NOT_AN_OBJECT = "fact_not_an_object"
    BAD_NAME = "bad_name"
    BAD_STATUS = "bad_status"
    EVIDENCE_NOT_FOUND = "evidence_not_found"
    TOO_MANY_FACTS = "too_many_facts"
    # Harmless drops (no retry)
    UNKNOWN_NAME_IGNORED = "unknown_name_ignored"
    # In-place repairs (no retry)
    UNKNOWN_NAME_REPAIRED = "unknown_name_repaired"
    DETAIL_RESET = "detail_reset"
    BAD_LANGUAGE = "bad_language"
    BAD_REPORTER = "bad_reporter"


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
    """Audit record describing a dropped or repaired item during verification.

    Attributes:
        index: Zero-based position in `raw["facts"]`, or `None` for payload-level issues.
        kind: Categorized verification issue code.
        detail: Human-readable explanation for logging and diagnostics.
    """

    index: int | None
    kind: IssueKind
    detail: str


@dataclass(frozen=True)
class Verified:
    """Sanitized output produced by `verify_extraction`."""

    facts: tuple[Fact, ...]
    issues: tuple[Issue, ...]
    usable: bool
    language: Language | None
    reporter: Reporter | None

    @property
    def retry_recommended(self) -> bool:
        """True if the payload was unusable or a fact had to be dropped due to an error."""
        return (not self.usable) or any(i.kind in RETRY_KINDS for i in self.issues)


# --------------------------------------------------------------------------
# Normalization and enum helpers
# --------------------------------------------------------------------------

def _parse_enum(value, enum_cls):
    """Parse a case- and whitespace-insensitive string into `enum_cls`, or return `None`."""
    if not isinstance(value, str):
        return None
    try:
        return enum_cls(value.strip().lower())
    except ValueError:
        return None


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Normalize `text` and return `(normalized_str, origin_indices)`.

    `origin_indices[i]` maps each character in `normalized_str` back to its index in
    the original `text`, enabling tolerant matching to extract exact verbatim spans.
    """
    chars: list[str] = []
    origin: list[int] = []
    for i, ch in enumerate(text):
        for piece in unicodedata.normalize("NFKD", ch.casefold()):
            category = unicodedata.category(piece)
            if unicodedata.combining(piece) or piece == "\u0640":  # Combining marks and Arabic tatweel
                continue
            if piece.isspace() or category == "Pd":                # Collapse whitespace and dashes
                if chars and chars[-1] != " ":
                    chars.append(" ")
                    origin.append(i)
            elif category[0] in "PS":                              # Strip punctuation and symbols
                continue
            else:
                chars.append(piece)
                origin.append(i)
    if chars and chars[-1] == " ":
        chars.pop()
        origin.pop()
    return "".join(chars), origin


# --------------------------------------------------------------------------
# Core verification functions
# --------------------------------------------------------------------------

def duration_bucket(amount: object, unit: object) -> Duration:
    """Convert a structured `(amount, unit)` pair into a `Duration` bucket, or `Duration.UNKNOWN`."""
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
    """Locate `evidence` within `message` and return the exact verbatim substring, or `None`.

    Checks exact substring match first, then falls back to normalized alignment mapped
    back to the original message span. Rejects non-strings and punctuation-only quotes.
    """
    if not isinstance(evidence, str):
        return None
    stripped_evidence = evidence.strip()
    if not stripped_evidence or not any(c.isalnum() for c in stripped_evidence):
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
    """Validate and normalize a single raw fact dictionary, returning `(Fact | None, issues)`."""
    issues: list[Issue] = []
    if not isinstance(raw, dict):
        return None, [Issue(index, IssueKind.FACT_NOT_AN_OBJECT, f"not an object: {raw!r}")]

    status = _parse_enum(raw.get("status"), Status)
    if status is None:
        return None, [Issue(index, IssueKind.BAD_STATUS, f"bad status: {raw.get('status')!r}")]

    quote = find_evidence(raw.get("evidence"), message)
    if quote is None:
        return None, [
            Issue(index, IssueKind.EVIDENCE_NOT_FOUND, f"evidence not found: {raw.get('evidence')!r}")
        ]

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

    fact = Fact(
        name=name,
        status=status,
        experiencer=experiencer,
        evidence=quote,
        source=Source.CHAT,
        turn=turn,
        **details,
    )
    return fact, issues


def verify_extraction(raw: object, message: str, turn: int) -> Verified:
    """Validate and sanitize a complete raw extraction payload into a `Verified` result."""
    if not isinstance(raw, dict):
        return Verified(
            (),
            (Issue(None, IssueKind.NOT_AN_OBJECT, f"not an object: {raw!r}"),),
            False,
            None,
            None,
        )
    raw_facts = raw.get("facts")
    if not isinstance(raw_facts, list):
        return Verified(
            (),
            (Issue(None, IssueKind.NO_FACTS_LIST, "no list of facts"),),
            False,
            None,
            None,
        )

    facts: list[Fact] = []
    issues: list[Issue] = []
    if len(raw_facts) > MAX_FACTS:
        issues.append(
            Issue(None, IssueKind.TOO_MANY_FACTS, f"{len(raw_facts)} facts, only {MAX_FACTS} checked")
        )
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