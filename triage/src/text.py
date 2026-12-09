"""Localized template registry and content validation for patient-facing text.

Inputs:
    - `data/text.json`: key -> `{language_code: sentence}` mapping
    - Validated `RuleSet` and `ChecklistSet` for completeness verification

Outputs:
    - `get_text(texts, key, language)`: resolves a localized sentence (defaulting to `DEFAULT_LANGUAGE`)
    - `missing_keys(texts, ruleset, checklists)`: identifies any referenced template keys lacking translations

Separating copy from Python logic allows clinicians and native speakers to review and refine
phrasing across languages independently, while automated tests enforce 100% key coverage at build time.

Key sources:
    - `rules.json`      `reason_key` (all rules) and `advice_key` (critical rules)
    - `checklists.json` `question_<id>` for all checklist items, plus `question_open` / `question_open_again`
    - `FIXED_KEYS`      Titles, section headings, standard action steps, escalation warnings, and disclaimer

Design decisions:
1. Full multilingual coverage: every key must define non-empty text across all supported
   languages (`en`, `fr`, `ar`, `darija`), validated at load time.
2. Safe language fallback: when conversation language is `None`, falls back to `DEFAULT_LANGUAGE`.
3. Neutral, non-diagnostic phrasing: templates refer to "the patient" and avoid diagnoses,
   medication names, or dosages (enforced via `find_forbidden`, also reused by `guardrails.py`).
4. Affirmative question alignment: every checklist question is phrased so "yes" indicates
   symptom presence.
"""

import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, model_validator

from checklists import ChecklistSet
from decision import Level
from questions import all_question_keys
from rules import RuleSet
from schema import Language

DEFAULT_TEXTS_PATH = Path(__file__).resolve().parent.parent / "data" / "text.json"

DEFAULT_LANGUAGE = Language.FR


# --------------------------------------------------------------------------
# Fixed template keys
# --------------------------------------------------------------------------

LEVEL_KEYS = {
    Level.EMERGENCY: "level_emergency",
    Level.HIGH: "level_high",
    Level.LOW: "level_low",
}
TITLE_KEYS = {
    Level.EMERGENCY: "title_emergency",
    Level.HIGH: "title_high",
    Level.LOW: "title_low",
}
HEADING_WHY = "heading_why"
HEADING_REPORTED = "heading_reported"
HEADING_STEPS = "heading_steps"
HEADING_CALL_IF = "heading_call_if"
HEADING_TELL_OPERATOR = "heading_tell_operator"

EMERGENCY_STEP_KEYS = (
    "emergency_step_call",
    "emergency_step_stay",
    "emergency_step_nothing",
    "emergency_step_address",
    "emergency_step_medicine",
)
OPERATOR_IF_KEYS = ("operator_if_1", "operator_if_2", "operator_if_3")
HIGH_STEP_KEYS = ("high_step_go", "high_step_company", "high_step_bring")
CALL_IF_KEYS = ("call_if_1", "call_if_2", "call_if_3", "call_if_4", "call_if_5")
LOW_WHY_KEYS = ("low_intro", "low_not_proof")
LOW_STEP_KEYS = ("low_selfcare_rest", "low_selfcare_fluids", "low_see_doctor", "low_unvalidated")
INSUFFICIENT_KEY = "reason_insufficient_information"
DISCLAIMER_KEY = "disclaimer"

FIXED_KEYS = frozenset(
    {
        *LEVEL_KEYS.values(),
        *TITLE_KEYS.values(),
        HEADING_WHY,
        HEADING_REPORTED,
        HEADING_STEPS,
        HEADING_CALL_IF,
        HEADING_TELL_OPERATOR,
        *EMERGENCY_STEP_KEYS,
        *OPERATOR_IF_KEYS,
        *HIGH_STEP_KEYS,
        *CALL_IF_KEYS,
        *LOW_WHY_KEYS,
        *LOW_STEP_KEYS,
        INSUFFICIENT_KEY,
        DISCLAIMER_KEY,
    }
)


# --------------------------------------------------------------------------
# Schema and loader
# --------------------------------------------------------------------------

class TextsMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    status: str


class Texts(BaseModel):
    """Schema for `data/text.json`: maps `key -> {language_code: sentence}`."""

    model_config = ConfigDict(extra="forbid")

    meta: TextsMeta
    texts: dict[str, dict[str, str]]

    @model_validator(mode="after")
    def _every_key_has_every_language(self):
        expected = {language.value for language in Language}
        for key, by_language in self.texts.items():
            if set(by_language) != expected:
                raise ValueError(f"'{key}': languages must be exactly {sorted(expected)}")
            for language, text in by_language.items():
                if not text.strip():
                    raise ValueError(f"'{key}' ({language}): the text is empty")
        return self


def load_texts(path: Path | str = DEFAULT_TEXTS_PATH) -> Texts:
    """Load and validate the localized template registry JSON file."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return Texts.model_validate(raw)


# --------------------------------------------------------------------------
# Forbidden medication and dosage screening
# --------------------------------------------------------------------------

FORBIDDEN_TERMS = (
    "paracetamol", "paracétamol", "acetaminophen",
    "ibuprofen", "ibuprofène",
    "aspirin", "aspirine",
    "antibiotic", "antibiotique",
    "adrenaline", "adrénaline", "epinephrine",
    "باراسيتامول", "ايبوبروفين", "إيبوبروفين", "اسبرين", "أسبرين", "مضاد حيوي",
)
_DOSE = re.compile(r"\d+\s?(mg|ml|g|mcg|µg)\b", re.IGNORECASE)


def find_forbidden(text: str) -> list[str]:
    """Return any medication names or dosage expressions found in `text` (empty list if clean)."""
    lowered = text.lower()
    found = [term for term in FORBIDDEN_TERMS if term in lowered]
    found.extend(match.group(0) for match in _DOSE.finditer(text))
    return found


# --------------------------------------------------------------------------
# Key resolution and completeness checks
# --------------------------------------------------------------------------

def required_keys(ruleset: RuleSet, checklists: ChecklistSet) -> set[str]:
    """Return the complete set of template keys required by fixed screens, rules, and checklists."""
    keys = set(FIXED_KEYS)
    for rule in ruleset.rules:
        keys.add(rule.reason_key)
        if rule.advice_key is not None:
            keys.add(rule.advice_key)
    keys.update(all_question_keys(checklists))
    return keys


def missing_keys(texts: Texts, ruleset: RuleSet, checklists: ChecklistSet) -> list[str]:
    """Return a sorted list of required template keys missing from `texts`."""
    return sorted(required_keys(ruleset, checklists) - set(texts.texts))


def get_text(texts: Texts, key: str, language: Language | None) -> str:
    """Return the localized sentence for `key` in `language` (or `DEFAULT_LANGUAGE` if `None`)."""
    if language is None:
        language = DEFAULT_LANGUAGE
    return texts.texts[key][language.value]