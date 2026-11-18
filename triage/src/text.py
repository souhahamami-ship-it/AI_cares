"""Texts (layer 1, step 10a): every sentence a patient can see, as DATA.

What goes in:   data/texts.json  (one entry per key, one text per language)
What comes out: get_text(texts, key, language) -> the sentence
                missing_keys(...)              -> every key the system needs
                                                  that has no text yet

Why the texts are data (like the rules):
  - clinicians and native speakers can review and fix them without reading Python;
  - a test can PROVE that nothing is missing: adding a rule without a reason
    text, or a checklist item without a question text, fails a test instead of
    crashing in front of a patient.

Where the keys come from:
  - rules.json       reason_key (every rule) and advice_key (critical rules)
  - checklists       question_<id> for every item, plus question_open and
                     question_open_again   (all_question_keys, step 7)
  - this file        the FIXED keys below: titles, headings, the universal
                     emergency steps, the HIGH and LOW templates, the disclaimer

Decisions behind this file
--------------------------
1. All four languages from the start (en, fr, ar, darija). Arabic and Darija
   are DRAFTS that need native review; the file's meta says so.
2. When the language is unknown, DEFAULT_LANGUAGE is used.
3. Neutral wording: "the patient" (for someone typing about themselves and for
   someone typing about another person).
4. No diagnoses, no medication names or doses in any text (see
   find_forbidden, which step 11 will reuse to check LLM rewrites).
5. Every question is worded so that "yes" means the symptom is there.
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

# data/ sits next to src/:   triage/src/texts.py -> triage/data/text.json
DEFAULT_TEXTS_PATH = Path(__file__).resolve().parent.parent / "data" / "text.json"

DEFAULT_LANGUAGE = Language.FR      # used when the conversation language is unknown


# --------------------------------------------------------------------------
# The FIXED keys (complete). The explanation builder (step 10b) uses them.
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
    {*LEVEL_KEYS.values(), *TITLE_KEYS.values(),
     HEADING_WHY, HEADING_REPORTED, HEADING_STEPS, HEADING_CALL_IF, HEADING_TELL_OPERATOR,
     *EMERGENCY_STEP_KEYS, *OPERATOR_IF_KEYS, *HIGH_STEP_KEYS, *CALL_IF_KEYS,
     *LOW_WHY_KEYS, *LOW_STEP_KEYS, INSUFFICIENT_KEY, DISCLAIMER_KEY}
)


# --------------------------------------------------------------------------
# The file (complete)
# --------------------------------------------------------------------------

class TextsMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    status: str


class Texts(BaseModel):
    """The shape of texts.json:  texts[key][language code] = sentence."""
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
    """Read and validate the texts file. Raises on any problem.

    - missing file          -> FileNotFoundError
    - broken JSON           -> json.JSONDecodeError
    - a language missing, or an empty text -> pydantic.ValidationError
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return Texts.model_validate(raw)


# --------------------------------------------------------------------------
# Forbidden content (complete). Step 11 reuses this to check LLM rewrites.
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
    """The medication names and doses found in `text` (empty list = clean)."""
    lowered = text.lower()
    found = [term for term in FORBIDDEN_TERMS if term in lowered]
    found.extend(match.group(0) for match in _DOSE.finditer(text))
    return found


# --------------------------------------------------------------------------
# YOUR PART
#    Pure functions: never modify the arguments.
# --------------------------------------------------------------------------

def required_keys(ruleset: RuleSet, checklists: ChecklistSet) -> set[str]:
    """Every key the system can ever ask for.

    Start from FIXED_KEYS, then add:
      - for each rule: its reason_key, and its advice_key if it has one
        (only critical rules do; it is None for the others);
      - all_question_keys(checklists).

    Hint: a set removes duplicates for free (two rules share advice_chest_pain).
    """
    s = set(FIXED_KEYS)
    for rule in ruleset.rules:
        s.add(rule.reason_key)
        if rule.advice_key is not None:
            s.add(rule.advice_key)
    s.update(all_question_keys(checklists))
    return s

def missing_keys(texts: Texts, ruleset: RuleSet, checklists: ChecklistSet) -> list[str]:
    """The required keys that have no entry in the texts file, SORTED.

    An empty list means the texts are complete. (A test will require it.)

    Hint: set difference, then sorted().
    """
    required = required_keys(ruleset, checklists)
    present = set(texts.texts)
    missing = required - present
    return sorted(missing)

def get_text(texts: Texts, key: str, language: Language | None) -> str:
    """The sentence for `key` in `language`.

      - language None -> DEFAULT_LANGUAGE
      - an unknown key raises KeyError. Do NOT hide it with a default text:
        a wrong key is a bug that must show.
    Because load_texts guarantees every key has every language, there is no
    other fallback to write.

    Hint: texts.texts[key][language.value]
    """
    if language is None:
        language = DEFAULT_LANGUAGE
    return texts.texts[key][language.value]