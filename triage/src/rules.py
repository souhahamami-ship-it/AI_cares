"""Rule models and loader (layer 1, step 2b).

This file does three things, in this order:
  1. DESCRIBE the shape of a rule (Pydantic models)
  2. VALIDATE it (a typo or a missing field fails at startup, not mid-conversation)
  3. LOAD data/rules.json into those models (load_rules)

It does NOT decide whether a rule fires for a patient. That is the matcher.

A condition (the "when" of a rule) is one of four node types, told apart by
their keys:
    {"fact": "headache", "onset": ["sudden"]}      -> FactCondition
    {"patient": {"age_min": 65}}                    -> PatientCondition
    {"all": [ ...conditions... ]}                   -> AllCondition
    {"any": [ ...conditions... ]}                   -> AnyCondition
"all" and "any" contain conditions, so a condition can contain conditions.
"""

import json
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from schema import ChronicCondition, Duration, FactName, Onset, Severity, Sex, Status

# data/ sits next to src/:   triage/src/rules.py  ->  triage/data/rules.json
DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "data" / "rules.json"


# --------------------------------------------------------------------------
# A rule's severity is its VOTE, not the final level.
# (schema.Severity is how bad a SYMPTOM is; this is how urgent a RULE's verdict
# is. Different ideas, so different enums. The final level EMERGENCY / HIGH /
# LOW is produced later by the decision policy.)
# --------------------------------------------------------------------------

class RuleSeverity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"


# --------------------------------------------------------------------------
# Condition nodes
# --------------------------------------------------------------------------

class FactCondition(BaseModel):
    """True when the patient's effective fact has this status and these details.

    Strict matching: a limit only matches a KNOWN value that is in the list.
    """
    model_config = ConfigDict(extra="forbid")

    fact: FactName
    status: Status = Status.PRESENT
    onset: list[Onset] | None = None
    severity: list[Severity] | None = None
    duration: list[Duration] | None = None

    @field_validator("onset", "severity", "duration")
    @classmethod
    def _limit_lists_not_empty(cls, value):
        # An empty list would mean "matches nothing", which is always a mistake.
        if value is not None and len(value) == 0:
            raise ValueError("a limit list cannot be empty; omit the key instead")
        return value


class PatientLimits(BaseModel):
    """The inner part of {"patient": {...}}. Every limit present must hold."""
    model_config = ConfigDict(extra="forbid")

    age_min: int | None = Field(default=None, ge=0, le=120)   # inclusive
    age_max: int | None = Field(default=None, ge=0, le=120)   # inclusive
    sex: Sex | None = None
    chronic_condition: ChronicCondition | None = None

    @model_validator(mode="after")
    def _at_least_one_limit_and_sane_ages(self):
        if (
            self.age_min is None
            and self.age_max is None
            and self.sex is None
            and self.chronic_condition is None
        ):
            raise ValueError("a patient condition must set at least one limit")
        if (
            self.age_min is not None
            and self.age_max is not None
            and self.age_min > self.age_max
        ):
            raise ValueError("age_min cannot be greater than age_max")
        return self


class PatientCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient: PatientLimits


# "all" and "any" are Python built-ins, so the fields get other names and an
# alias keeps the JSON key unchanged. The type "Condition" is written as a
# string because it is defined just below (a self-reference).

class AllCondition(BaseModel):
    """True when EVERY child condition is true."""
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    all_: list["Condition"] = Field(alias="all", min_length=1)


class AnyCondition(BaseModel):
    """True when AT LEAST ONE child condition is true."""
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    any_: list["Condition"] = Field(alias="any", min_length=1)


Condition = FactCondition | PatientCondition | AllCondition | AnyCondition

# Now that "Condition" exists, finish building the two self-referencing models.
AllCondition.model_rebuild()
AnyCondition.model_rebuild()


# --------------------------------------------------------------------------
# Rule and rule set
# --------------------------------------------------------------------------

class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    severity: RuleSeverity
    description: str = Field(min_length=1)
    when: Condition
    reason_key: str = Field(min_length=1)
    advice_key: str | None = None

    @model_validator(mode="after")
    def _advice_only_for_critical(self):
        if self.severity == RuleSeverity.CRITICAL and not self.advice_key:
            raise ValueError(f"critical rule '{self.id}' needs an advice_key")
        if self.severity == RuleSeverity.HIGH and self.advice_key is not None:
            raise ValueError(f"high rule '{self.id}' must not have an advice_key")
        return self


class RuleSetMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    status: str


class RuleSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meta: RuleSetMeta
    rules: list[Rule] = Field(min_length=1)

    @model_validator(mode="after")
    def _ids_are_unique(self):
        seen = set()
        for rule in self.rules:
            if rule.id in seen:
                raise ValueError(f"duplicate rule id: '{rule.id}'")
            seen.add(rule.id)
        return self


# --------------------------------------------------------------------------
# Loader
# --------------------------------------------------------------------------

def load_rules(path: Path | str = DEFAULT_RULES_PATH) -> RuleSet:
    """Read a rules file and validate it. Raises on any problem.

    - missing file          -> FileNotFoundError
    - broken JSON syntax    -> json.JSONDecodeError
    - wrong content (typo, missing advice_key, ...) -> pydantic.ValidationError
    """
    # utf-8 explicitly: the Windows default encoding is not utf-8.
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return RuleSet.model_validate(raw)