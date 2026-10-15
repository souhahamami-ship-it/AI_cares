"""Effective facts: one clean fact per name, resolved from the full history.

The CaseState keeps every fact ever extracted (append-only). The rule matcher
should not have to untangle that, so this module collapses the history into
what we currently believe about the patient.

Resolution rules (README section 5.6):
  1. Only facts about the patient count (experiencer == patient).
  2. Facts are grouped by name and ordered by turn (list order breaks ties).
  3. If ANY fact for a name is PRESENT, the result is PRESENT. A later
     "absent" never clears a symptom (cautious: rules can only raise).
     Otherwise the latest fact wins, so an explicit ABSENT beats an earlier
     UNCERTAIN, and a later UNCERTAIN replaces an earlier ABSENT.
  4. onset / severity / duration are merged across the facts that share the
     winning status: the latest value that is not "unknown" wins. This is how
     the answer to "did it start suddenly?" completes an earlier fact.
  5. A name with no facts is NOT in the result. Missing is not negative.

The function is pure: it never modifies the state it receives.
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

# attribute name -> the member that means "not known"
_ATTRIBUTES = {
    "onset": Onset.UNKNOWN,
    "severity": Severity.UNKNOWN,
    "duration": Duration.UNKNOWN,
}


def effective_facts(state: CaseState) -> dict[FactName, Fact]:
    """Return one resolved Fact per name the patient has reported."""
    # Rule 1: facts about someone else (a father, a child) are not the patient's.
    about_patient = [f for f in state.facts if f.experiencer == Experiencer.PATIENT]

    # Rule 2: chronological order. sorted() is stable, so two facts with the
    # same turn keep their order in the list.
    chronological = sorted(about_patient, key=lambda f: f.turn)

    groups: dict[FactName, list[Fact]] = {}
    for fact in chronological:
        groups.setdefault(fact.name, []).append(fact)

    return {name: _resolve(group) for name, group in groups.items()}


def _resolve(group: list[Fact]) -> Fact:
    """Collapse the chronological facts of ONE name into a single fact."""
    winning = _winning_status(group)
    contributing = [f for f in group if f.status == winning]

    # Base = the earliest contributing fact: it usually holds the patient's own
    # description ("ma najamch netnaffes"), while later facts are often short
    # answers ("yes"). The turn is the latest contributing turn.
    base = contributing[0]
    return base.model_copy(
        update={
            "status": winning,
            "turn": contributing[-1].turn,
            **_merged_attributes(contributing),
        }
    )


def _winning_status(group: list[Fact]) -> Status:
    # Rule 3: present beats everything, whatever the order.
    if any(f.status == Status.PRESENT for f in group):
        return Status.PRESENT
    # Otherwise the latest statement wins (group is already chronological).
    return group[-1].status


def _merged_attributes(facts: list[Fact]) -> dict:
    """Rule 4: for each attribute, the latest known value among these facts."""
    merged = {}
    for attribute, unknown in _ATTRIBUTES.items():
        merged[attribute] = unknown
        for fact in reversed(facts):
            value = getattr(fact, attribute)
            if value != unknown:
                merged[attribute] = value
                break
    return merged
