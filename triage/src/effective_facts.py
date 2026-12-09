"""Fact resolution: collapses append-only conversation history into current patient state.

`CaseState` retains every extracted `Fact` chronologically. This module reduces that
history into a single resolved `Fact` per `FactName` for downstream rule evaluation.

Resolution rules:
1. Patient scope: only facts where `experiencer == Experiencer.PATIENT` are included.
2. Chronological ordering: facts are grouped by name and sorted by `turn` (preserving
   insertion order on ties).
3. Sticky presence: if any fact for a name has `Status.PRESENT`, the resolved status is
   `PRESENT` (a later denial never clears an already-reported symptom). Otherwise, the
   most recent status (`ABSENT` or `UNCERTAIN`) wins.
4. Attribute merging: across facts sharing the winning status, the most recent known
   value (not `"unknown"`) for `onset`, `severity`, and `duration` wins.
5. Absence vs. unknown: facts with no records are omitted from the output dictionary.

All functions in this module are pure and do not mutate `state`.
"""

from schema import (
    CaseState,
    Duration,
    Experiencer,
    Fact,
    FactName,
    Onset,
    Severity,
    Status,
)

_ATTRIBUTES = {
    "onset": Onset.UNKNOWN,
    "severity": Severity.UNKNOWN,
    "duration": Duration.UNKNOWN,
}


def effective_facts(state: CaseState) -> dict[FactName, Fact]:
    """Return one resolved `Fact` per `FactName` reported about the patient."""
    about_patient = [f for f in state.facts if f.experiencer == Experiencer.PATIENT]

    # Python's sort is stable, preserving list order when turns are equal.
    chronological = sorted(about_patient, key=lambda f: f.turn)

    groups: dict[FactName, list[Fact]] = {}
    for fact in chronological:
        groups.setdefault(fact.name, []).append(fact)

    return {name: _resolve(group) for name, group in groups.items()}


def _resolve(group: list[Fact]) -> Fact:
    """Collapse a chronological list of facts for a single `FactName` into one `Fact`."""
    winning = _winning_status(group)
    contributing = [f for f in group if f.status == winning]

    # Retain the earliest contributing fact as base to preserve the patient's original
    # verbatim evidence, while advancing `turn` and attributes to the latest values.
    base = contributing[0]
    return base.model_copy(
        update={
            "status": winning,
            "turn": contributing[-1].turn,
            **_merged_attributes(contributing),
        }
    )


def _winning_status(group: list[Fact]) -> Status:
    """Determine the resolved status for a chronologically ordered fact group."""
    if any(f.status == Status.PRESENT for f in group):
        return Status.PRESENT
    return group[-1].status


def _merged_attributes(facts: list[Fact]) -> dict:
    """Merge `onset`, `severity`, and `duration`, taking the latest known value for each."""
    merged = {}
    for attribute, unknown in _ATTRIBUTES.items():
        merged[attribute] = unknown
        for fact in reversed(facts):
            value = getattr(fact, attribute)
            if value != unknown:
                merged[attribute] = value
                break
    return merged