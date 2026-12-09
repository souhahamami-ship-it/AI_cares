"""Clinical rule schema, startup validation, and JSON loader.

This module defines the Pydantic models representing `data/rules.json`, enforces structural
and clinical invariants at load time, and exposes `load_rules()`. Rule evaluation against
patient facts is handled separately by `matcher.py`.

Condition AST node types (discriminated by key):
    {"fact": "headache", "onset": ["sudden"]}  -> FactCondition
    {"patient": {"age_min": 65}}                -> PatientCondition
    {"all": [ ...conditions... ]}               -> AllCondition (logical AND)
    {"any": [ ...conditions... ]}               -> AnyCondition (logical OR)
"""

import json
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from schema import ChronicCondition, Duration, FactName, Onset, Severity, Sex, Status

DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "data" / "rules.json"


# --------------------------------------------------------------------------
# Rule severity (distinct from symptom severity in schema.py)
# --------------------------------------------------------------------------

class RuleSeverity(str, Enum):
    """Urgency vote emitted when a rule fires (mapped to a final Level by decision.py)."""

    CRITICAL = "critical"
    HIGH = "high"


# --------------------------------------------------------------------------
# Condition AST nodes
# --------------------------------------------------------------------------

class FactCondition(BaseModel):
    """Leaf condition matching a resolved patient fact's status and optional attributes."""

    model_config = ConfigDict(extra="forbid")

    fact: FactName
    status: Status = Status.PRESENT
    onset: list[Onset] | None = None
    severity: list[Severity] | None = None
    duration: list[Duration] | None = None

    @field_validator("onset", "severity", "duration")
    @classmethod
    def _limit_lists_not_empty(cls, value):
        if value is not None and len(value) == 0:
            raise ValueError("a limit list cannot be empty; omit the key instead")
        return value


class PatientLimits(BaseModel):
    """Demographic and chronic-condition constraints inside a `PatientCondition`."""

    model_config = ConfigDict(extra="forbid")

    age_min: int | None = Field(default=None, ge=0, le=120)
    age_max: int | None = Field(default=None, ge=0, le=120)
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


class AllCondition(BaseModel):
    """Composite condition satisfied when every child condition matches."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    all_: list["Condition"] = Field(alias="all", min_length=1)


class AnyCondition(BaseModel):
    """Composite condition satisfied when at least one child condition matches."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    any_: list["Condition"] = Field(alias="any", min_length=1)


Condition = FactCondition | PatientCondition | AllCondition | AnyCondition

AllCondition.model_rebuild()
AnyCondition.model_rebuild()


# --------------------------------------------------------------------------
# Rule and rule set models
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
    """Load and validate a clinical rules JSON file."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return RuleSet.model_validate(raw)