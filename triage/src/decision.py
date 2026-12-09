"""Triage decision policy: maps matched rules and checklist completion to a triage level.

Inputs:
    - Matched clinical rules (`Sequence[RuleMatch]`) from the rule matcher
    - Whether mandatory red-flag checklists are complete (`checklist_done`)
    - Number of follow-up questions asked so far and the maximum question limit

Output:
    - A `Decision` containing the triage `Level` (or `None` if undetermined), whether
      the decision is `final` (stop asking) or provisional (continue asking), the
      triggering `Reason`, and the supporting `RuleMatch` subset.

This module is decoupled from raw facts, patient demographics, localization, and LLM
extraction—it evaluates only the severity (`critical` or `high`) of matched rules.

Decision Matrix (evaluated top-to-bottom; first matching row applies):

  fired rules        | checklist done | limit reached | level      | final | reason
  -------------------+----------------+---------------+------------+-------+--------------------------
  any critical       | any            | any           | EMERGENCY  | yes   | CRITICAL_RULE
  high (no critical) | yes            | any           | HIGH       | yes   | HIGH_RULE
  high (no critical) | no             | yes           | HIGH       | yes   | HIGH_RULE
  high (no critical) | no             | no            | HIGH       | NO    | HIGH_RULE (provisional)
  nothing            | yes            | any           | LOW        | yes   | NOTHING_FIRED
  nothing            | no             | yes           | HIGH       | yes   | INSUFFICIENT_INFORMATION
  nothing            | no             | no            | None       | NO    | NEED_MORE_INFORMATION

Safety invariants:
- Provisional HIGH: a `HIGH` result remains non-final until red-flag checklists complete
  or the question limit is reached, because unanswered red-flag questions could still
  escalate the case to `EMERGENCY`.
- Safe fallback: zero matched rules only produces `LOW` once red-flag checklists are
  complete; hitting the question limit without completing checklists defaults to `HIGH`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from matcher import RuleMatch
from rules import RuleSeverity

DEFAULT_MAX_QUESTIONS = 6


class Level(str, Enum):
    EMERGENCY = "EMERGENCY"
    HIGH = "HIGH"
    LOW = "LOW"


class Reason(str, Enum):
    CRITICAL_RULE = "critical_rule"
    HIGH_RULE = "high_rule"
    NOTHING_FIRED = "nothing_fired"
    INSUFFICIENT_INFORMATION = "insufficient_information"  # Cautious fallback at question limit
    NEED_MORE_INFORMATION = "need_more_information"        # Insufficient evidence to assign a level


@dataclass(frozen=True)
class Decision:
    """Outcome of evaluating the triage decision policy.

    Attributes:
        level: Assigned triage level (`EMERGENCY`, `HIGH`, `LOW`), or `None` if pending.
        final: `True` when questioning should terminate; `False` when more questions are needed.
        reason: Policy rule that produced this decision.
        matches: Subset of rule matches supporting the assigned level (`critical` matches for
            `EMERGENCY`, `high` matches for `HIGH`, empty otherwise).
    """

    level: Level | None
    final: bool
    reason: Reason
    matches: tuple[RuleMatch, ...]


def decide(
    matches: Sequence[RuleMatch],
    *,
    checklist_done: bool,
    questions_asked: int,
    max_questions: int = DEFAULT_MAX_QUESTIONS,
) -> Decision:
    """Evaluate the decision matrix against matched rules and questioning state."""
    if questions_asked < 0:
        raise ValueError(f"questions_asked must not be negative: {questions_asked}")
    if max_questions < 1:
        raise ValueError(f"max_questions must be at least 1: {max_questions}")

    critical_matches = tuple(m for m in matches if m.rule.severity == RuleSeverity.CRITICAL)
    high_matches = tuple(m for m in matches if m.rule.severity == RuleSeverity.HIGH)
    limit_reached = questions_asked >= max_questions

    if critical_matches:
        return Decision(Level.EMERGENCY, True, Reason.CRITICAL_RULE, critical_matches)

    if high_matches:
        # Remains provisional until mandatory red-flag questions finish or the limit is reached.
        final = checklist_done or limit_reached
        return Decision(Level.HIGH, final, Reason.HIGH_RULE, high_matches)

    if checklist_done:
        return Decision(Level.LOW, True, Reason.NOTHING_FIRED, ())
    if limit_reached:
        return Decision(Level.HIGH, True, Reason.INSUFFICIENT_INFORMATION, ())
    return Decision(None, False, Reason.NEED_MORE_INFORMATION, ())