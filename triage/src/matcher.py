"""Rule matcher: evaluates clinical rules against resolved patient facts and demographics.

Inputs:
    - `RuleSet` loaded from `data/rules.json`
    - Resolved patient facts (`dict[FactName, Fact]` from `effective_facts.py`)
    - Patient demographics and history (`PatientInfo`)

Output:
    - A list of `RuleMatch` objects in rule-file order, each pairing a matched `Rule`
      with the deduplicated tuple of `Fact` records that satisfied it.

This module reports which rules fire without assigning a triage level. Matching is strict:
constraints only match known values, so unknown ages, sexes, or chronic conditions never
satisfy a patient demographic threshold.

Evaluation convention:
    Every condition evaluator returns `list[Fact] | None`:
    - `None` -> condition did not match
    - `[]`   -> condition matched without fact-level evidence (e.g., `PatientCondition`)
    - `[...]` -> condition matched with supporting `Fact` evidence
    Callers must explicitly test `result is None` rather than truthiness.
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
    """A matched clinical rule paired with the unique facts that satisfied its conditions."""

    rule: Rule
    evidence: tuple[Fact, ...]


def match_rules(
    ruleset: RuleSet,
    facts: dict[FactName, Fact],
    patient: PatientInfo,
) -> list[RuleMatch]:
    """Evaluate all rules in `ruleset` and return a `RuleMatch` for each rule that fires."""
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
    """Recursively evaluate a condition AST node, returning supporting facts or `None`."""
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
    """Match a symptom/sign leaf constraint against resolved patient facts."""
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
    """Match demographic and chronic-condition constraints (inclusive age bounds; unknown never matches)."""
    limits = node.patient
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


def _match_all(
    node: AllCondition,
    facts: dict[FactName, Fact],
    patient: PatientInfo,
) -> list[Fact] | None:
    """Evaluate a logical AND node; returns combined child evidence if all children match."""
    evidence: list[Fact] = []
    for child in node.all_:
        if (child_evidence := _evaluate(child, facts, patient)) is None:
            return None
        evidence.extend(child_evidence)
    return evidence


def _match_any(
    node: AnyCondition,
    facts: dict[FactName, Fact],
    patient: PatientInfo,
) -> list[Fact] | None:
    """Evaluate a logical OR node; returns combined evidence from all matching children."""
    evidence: list[Fact] = []
    matched = False
    for child in node.any_:
        if (child_evidence := _evaluate(child, facts, patient)) is not None:
            matched = True
            evidence.extend(child_evidence)
    return evidence if matched else None


def _dedupe(facts: list[Fact]) -> list[Fact]:
    """Deduplicate facts by `FactName`, preserving first-seen order."""
    seen = set()
    unique_facts = []
    for fact in facts:
        if fact.name not in seen:
            seen.add(fact.name)
            unique_facts.append(fact)
    return unique_facts