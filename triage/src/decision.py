"""Decision policy (layer 1, step 3): from the rules that fired to a level.

What goes in:   the RuleMatch list from the matcher
                whether the red-flag checklists are finished  (from step 4)
                how many questions were asked, and the limit
What comes out: a Decision: a level (or None = no level yet), whether it is
                FINAL (stop asking) or provisional (keep asking), why, and
                which rule matches support it.

This file knows nothing about facts, patients, language or the LLM. It only
reads the SEVERITY of the rules that fired. (A rule's severity is its vote:
"critical" or "high". The level is the final answer: EMERGENCY, HIGH or LOW.)

The policy, as a table (read it top to bottom, the first row that fits wins):

  fired rules        | checklist done | limit reached | level      | final | reason
  -------------------+----------------+---------------+------------+-------+--------------------------
  any critical       | any            | any           | EMERGENCY  | yes   | CRITICAL_RULE
  high (no critical) | yes            | any           | HIGH       | yes   | HIGH_RULE
  high (no critical) | no             | yes           | HIGH       | yes   | HIGH_RULE
  high (no critical) | no             | no            | HIGH       | NO    | HIGH_RULE   (provisional)
  nothing            | yes            | any           | LOW        | yes   | NOTHING_FIRED
  nothing            | no             | yes           | HIGH       | yes   | INSUFFICIENT_INFORMATION
  nothing            | no             | no            | None       | NO    | NEED_MORE_INFORMATION

Why a high result can be "not final": a critical rule might still fire once the
red-flag questions are answered, so we keep asking until the checklist is done
or the question limit is reached.

Why "nothing fired" never means LOW on its own: no rule firing does not prove
the patient is safe. LOW needs the checklists to be finished. Otherwise the
cautious default at the limit is HIGH.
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
    INSUFFICIENT_INFORMATION = "insufficient_information"   # the cautious default
    NEED_MORE_INFORMATION = "need_more_information"         # no level yet


@dataclass(frozen=True)
class Decision:
    """The result of the policy.

    level   : EMERGENCY, HIGH, LOW, or None when there is no level yet.
    final   : True = stop asking questions. False = keep asking.
    reason  : which row of the table applied.
    matches : the rule matches that SUPPORT this level (the critical ones for
              EMERGENCY, the high ones for HIGH, empty otherwise). The
              explanation builder will quote their evidence.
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
    """Apply the policy table and return a Decision. Never modifies `matches`."""
    # Step 1: validate
    if questions_asked < 0:
        raise ValueError(f"questions_asked must not be negative: {questions_asked}")
    if max_questions < 1:
        raise ValueError(f"max_questions must be at least 1: {max_questions}")

    # Step 2: split the matches by the severity of their rule (order is kept)
    critical_matches = tuple(m for m in matches if m.rule.severity == RuleSeverity.CRITICAL)
    high_matches = tuple(m for m in matches if m.rule.severity == RuleSeverity.HIGH)

    # Step 3: have we run out of questions?
    limit_reached = questions_asked >= max_questions

    # Step 4: walk down the table; the first row that fits returns
    if critical_matches:
        return Decision(Level.EMERGENCY, True, Reason.CRITICAL_RULE, critical_matches)

    if high_matches:
        # Provisional until the red-flag questions are done or the limit is hit.
        final = checklist_done or limit_reached
        return Decision(Level.HIGH, final, Reason.HIGH_RULE, high_matches)

    # Nothing fired.
    if checklist_done:
        return Decision(Level.LOW, True, Reason.NOTHING_FIRED, ())
    if limit_reached:
        return Decision(Level.HIGH, True, Reason.INSUFFICIENT_INFORMATION, ())
    return Decision(None, False, Reason.NEED_MORE_INFORMATION, ())