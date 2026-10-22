"""Matcher (layer 1, step 2c): which rules fire for this patient, and why.

What goes in:   a RuleSet (from rules.py)
                the effective facts (from effective_facts.py): one Fact per name
                the PatientInfo (from schema.py)
What comes out: one RuleMatch per rule that fired, each with the facts that made
                it true (the evidence the explanation will quote later).

The matcher does NOT choose the level. It only reports which rules fired.
Matching is STRICT: a limit only matches a KNOWN value, and an unknown age or
unknown chronic conditions never match a patient limit.

The central idea
----------------
Every condition node is evaluated by one function that answers two questions at
once:
    - did this node match?
    - if so, which facts made it match?
It returns None for "no match", or a list of facts for "match" (the list may be
EMPTY: a patient condition can match with no fact behind it).

    None   means  NO MATCH
    []     means  MATCH, but no fact to quote
These are different! Never test the result with `if not result:`, because an
empty list is falsy. Test `result is None`.
"""

from dataclasses import dataclass

from rules import (
    AllCondition,
    AnyCondition,
    Condition,
    FactCondition,
    PatientCondition,
    Rule,
    RuleSet,
)
from schema import Fact, FactName, PatientInfo


@dataclass(frozen=True)
class RuleMatch:
    """One rule that fired, with the facts that made it fire."""

    rule: Rule
    evidence: tuple[Fact, ...]  # the facts that made it fire, in first-seen order


def match_rules(
    ruleset: RuleSet,
    facts: dict[FactName, Fact],
    patient: PatientInfo,
) -> list[RuleMatch]:
    """Return a RuleMatch for every rule that fires, in the order of the file.

    - For each rule, evaluate its `when` condition.
    - Rules that do not match are left out.
    - The evidence of a match has no duplicates (the same fact can satisfy
      several leaves of one rule, but is listed once, in first-seen order).
    - Never modify the arguments.
    """
    return [
        RuleMatch(rule, tuple(_dedupe(evidence)))
        for rule in ruleset.rules
        if (evidence := _evaluate(rule.when, facts, patient)) is not None
    ]


def _evaluate(
    node: Condition,
    facts: dict[FactName, Fact],
    patient: PatientInfo,
) -> list[Fact] | None:
    """Evaluate any condition node. None = no match, a list = match + evidence.

    Look at the type of the node (isinstance) and hand it to the matching
    function below. Raise TypeError for a node type you do not know.
    """
    if isinstance(node, FactCondition):
        return _match_fact(node, facts)
    if isinstance(node, PatientCondition):
        return _match_patient(node, patient)
    if isinstance(node, AllCondition):
        return _match_all(node, facts, patient)
    if isinstance(node, AnyCondition):
        return _match_any(node, facts, patient)
    raise TypeError(f"unknown condition node: {node!r}")


def _match_fact(node: FactCondition, facts: dict[FactName, Fact]) -> list[Fact] | None:
    """A fact leaf.

    No match if: the patient has no fact with this name, or its status is not
    the status the rule requires, or one of the given limits (onset, severity,
    duration) does not contain the fact's value.
    On a match the evidence is that one fact: [fact].

    Strict matching falls out naturally: a limit like ["sudden"] simply does
    not contain "unknown".
    """
    if (fact := facts.get(node.fact)) is None:
        return None
    if fact.status != node.status:
        return None
    if node.onset is not None and fact.onset not in node.onset:
        return None
    if node.severity is not None and fact.severity not in node.severity:
        return None
    if node.duration is not None and fact.duration not in node.duration:
        return None
    return [fact]


def _match_patient(node: PatientCondition, patient: PatientInfo) -> list[Fact] | None:
    """A patient leaf. Every limit that is set must hold.

    - age_min and age_max are inclusive.
    - If any age limit is set and the age is unknown (None), no match.
    - sex must be equal. (An unknown sex never equals female or male.)
    - chronic_condition must be IN the patient's list. If the list is None
      (not asked yet) or the condition is not in it, no match.
    On a match return [] (a match with nothing to quote), not None.
    """
    limits = node.patient   # the limits live one level down: node.patient.age_min
    if limits.age_min is not None:
        if patient.age is None or patient.age < limits.age_min:
            return None
    if limits.age_max is not None:
        if patient.age is None or patient.age > limits.age_max:
            return None
    if limits.sex is not None and patient.sex != limits.sex:
        return None
    if limits.chronic_condition is not None:
        if patient.chronic_conditions is None or limits.chronic_condition not in patient.chronic_conditions:
            return None
    return []


def _match_all(node: AllCondition, facts: dict[FactName, Fact], patient: PatientInfo) -> list[Fact] | None:
    """Every child must match. Evidence = the children's evidence, in order.

    Remember: the node's children are in `node.all_`.
    """
    evidence: list[Fact] = []
    for child in node.all_:
        if (child_evidence := _evaluate(child, facts, patient)) is None:
            return None
        evidence.extend(child_evidence)
    return evidence


def _match_any(node: AnyCondition, facts: dict[FactName, Fact], patient: PatientInfo) -> list[Fact] | None:
    """At least one child must match.

    Evidence = the evidence of EVERY child that matched (not only the first),
    and nothing from the children that did not match.

    Remember: the node's children are in `node.any_`.
    """
    evidence: list[Fact] = []
    matched = False
    for child in node.any_:
        if (child_evidence := _evaluate(child, facts, patient)) is not None:
            matched = True
            evidence.extend(child_evidence)
    return evidence if matched else None


def _dedupe(facts: list[Fact]) -> list[Fact]:
    """Remove repeated facts, keeping the first occurrence of each, in order."""
    seen = set()
    unique_facts = []
    for fact in facts:
        if fact.name not in seen:
            seen.add(fact.name)
            unique_facts.append(fact)
    return unique_facts