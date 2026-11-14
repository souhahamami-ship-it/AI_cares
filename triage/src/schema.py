"""Data schema for layer 1 of the triage assistant.

Three layers (see README section 5):
  1. PatientInfo   - who the patient is (mostly from the intake buttons)
  2. Fact          - one thing the patient reported or denied
  3. CaseState     - everything the pipeline needs between two turns

Requires Python 3.10+ and Pydantic v2:  pip install "pydantic>=2"

Design rule behind most choices here: MISSING IS NOT NEGATIVE.
  - age is None            -> unknown
  - chronic_conditions is None -> unknown, [] -> the patient said "none"
"""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


# --------------------------------------------------------------------------
# 1. Closed sets. Anything outside these values is rejected by Pydantic.
#    (str, Enum) means a member compares equal to its string value and
#    serializes to plain JSON, so rules in JSON can refer to them by name.
# --------------------------------------------------------------------------

class Status(str, Enum):
    PRESENT = "present"
    ABSENT = "absent"        # explicit "no". Never use it for "not asked".
    UNCERTAIN = "uncertain"


class Onset(str, Enum):
    SUDDEN = "sudden"
    GRADUAL = "gradual"
    UNKNOWN = "unknown"


class Severity(str, Enum):
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    UNKNOWN = "unknown"


class Duration(str, Enum):
    """Buckets, so rules stay simple. The boundaries are enforced by CODE
    (a function that converts "30 minutes" or "3 days" to a bucket), never
    left to the LLM's judgement."""
    UNDER_1H = "under_1h"
    H1_TO_24H = "1h_to_24h"
    D1_TO_7D = "1d_to_7d"
    OVER_7D = "over_7d"
    UNKNOWN = "unknown"
class Attribute(str, Enum):
    ONSET = "onset"
    SEVERITY = "severity"
    DURATION = "duration"

class Experiencer(str, Enum):
    PATIENT = "patient"
    OTHER = "other"          # "my father has diabetes" must not become the patient's fact


class Source(str, Enum):
    CHAT = "chat"
    INTAKE = "intake"
    # IMAGE = "image"        # layer 4: photos will add facts with this source


class Sex(str, Enum):
    FEMALE = "female"
    MALE = "male"
    UNKNOWN = "unknown"      # also used for "prefer not to say"


class Reporter(str, Enum):
    SELF = "self"            # the patient is typing
    OTHER = "other"          # someone else is typing for the patient


class Language(str, Enum):
    EN = "en"
    FR = "fr"
    AR = "ar"                # Modern Standard Arabic
    DARIJA = "darija"        # Arabic letters or Arabizi


class ChronicCondition(str, Enum):
    DIABETES = "diabetes"
    HIGH_BLOOD_PRESSURE = "high_blood_pressure"
    HEART_DISEASE = "heart_disease"
    LUNG_DISEASE = "lung_disease"
    KIDNEY_DISEASE = "kidney_disease"
    BLOOD_THINNERS = "blood_thinners"


# --------------------------------------------------------------------------
# 2. Vocabulary: every name a Fact may have. Two tiers.
#    Every name must be used by at least one rule or checklist; if one is
#    not, remove it.
# --------------------------------------------------------------------------

class FactName(str, Enum):
    # Tier 1: main complaints
    CHEST_PAIN = "chest_pain"
    BREATHING_DIFFICULTY = "breathing_difficulty"
    LOSS_OF_CONSCIOUSNESS = "loss_of_consciousness"
    HEAVY_BLEEDING = "heavy_bleeding"
    SEIZURE = "seizure"
    SEVERE_ALLERGIC_REACTION = "severe_allergic_reaction"
    MAJOR_TRAUMA = "major_trauma"
    FEVER = "fever"
    ABDOMINAL_PAIN = "abdominal_pain"
    HEADACHE = "headache"
    VOMITING_OR_DIARRHEA = "vomiting_or_diarrhea"
    MINOR_INJURY_OR_BURN = "minor_injury_or_burn"
    COUGH_OR_COLD = "cough_or_cold"
    OTHER_COMPLAINT = "other_complaint"   # anything the vocabulary cannot express

    # Tier 2: supporting signs (they answer red-flag questions)
    # Stroke is expressed through the first three, not as its own complaint.
    FACE_DROOPING = "face_drooping"
    LIMB_WEAKNESS = "limb_weakness"
    SPEECH_DIFFICULTY = "speech_difficulty"
    CONFUSION = "confusion"
    NECK_STIFFNESS = "neck_stiffness"
    VISION_CHANGE = "vision_change"
    BLUISH_LIPS = "bluish_lips"
    COLD_SWEAT = "cold_sweat"
    PAIN_SPREADING_ARM_JAW = "pain_spreading_arm_jaw"
    SWELLING_FACE_THROAT = "swelling_face_throat"
    BLOOD_IN_VOMIT_OR_STOOL = "blood_in_vomit_or_stool"
    DEHYDRATION_SIGNS = "dehydration_signs"
    HEAD_INJURY = "head_injury"           # needed by the blood-thinner rule


MAIN_COMPLAINTS = frozenset({
    FactName.CHEST_PAIN, FactName.BREATHING_DIFFICULTY,
    FactName.LOSS_OF_CONSCIOUSNESS, FactName.HEAVY_BLEEDING, FactName.SEIZURE,
    FactName.SEVERE_ALLERGIC_REACTION, FactName.MAJOR_TRAUMA, FactName.FEVER,
    FactName.ABDOMINAL_PAIN, FactName.HEADACHE, FactName.VOMITING_OR_DIARRHEA,
    FactName.MINOR_INJURY_OR_BURN, FactName.COUGH_OR_COLD,
    FactName.OTHER_COMPLAINT,
})

SUPPORTING_SIGNS = frozenset(set(FactName) - MAIN_COMPLAINTS)


# --------------------------------------------------------------------------
# 3. Models
# --------------------------------------------------------------------------

class Fact(BaseModel):
    """One thing the patient reported, or denied.

    Frozen: a fact is a record of what was said, so it is never edited.
    A later statement becomes a NEW fact with a higher `turn`.
    extra="forbid": unknown fields in the LLM's output are errors, not noise.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: FactName
    status: Status
    onset: Onset = Onset.UNKNOWN
    severity: Severity = Severity.UNKNOWN
    duration: Duration = Duration.UNKNOWN
    experiencer: Experiencer = Experiencer.PATIENT
    evidence: str = Field(min_length=1)   # exact quote; checked against the message elsewhere
    source: Source
    turn: int = Field(ge=0)               # turn number, for provenance and overrides


class PatientInfo(BaseModel):
    """Who the patient is. Filled mostly by the intake buttons."""
    model_config = ConfigDict(extra="forbid")

    age: int | None = Field(default=None, ge=0, le=120)       # None = unknown
    sex: Sex = Sex.UNKNOWN
    # None = unknown / not asked yet, [] = the patient said "none"
    chronic_conditions: list[ChronicCondition] | None = None
    other_conditions_text: str | None = None                  # the "other" button, free text
    reporter: Reporter = Reporter.SELF


class PendingQuestion(BaseModel):
    """The question waiting for an answer, so a bare "yes" or "no" keeps its meaning.

    yes_status / no_status exist because the meaning of "yes" depends on how
    the question is phrased: "Can you breathe normally?" -> yes means ABSENT.
    """
    model_config = ConfigDict(extra="forbid")

    question_id: str
    target: FactName
    yes_status: Status = Status.PRESENT
    no_status: Status = Status.ABSENT
    asked_at_turn: int = Field(ge=0)
    attribute: Attribute | None = None 

class CaseState(BaseModel):
    """Everything the pipeline needs between two turns.

    The pipeline is stateless: state in, NEW state out. Work on a copy
    (state.model_copy(deep=True)) rather than editing the input.
    """
    model_config = ConfigDict(extra="forbid")

    patient: PatientInfo = Field(default_factory=PatientInfo)
    facts: list[Fact] = Field(default_factory=list)
    turn_count: int = Field(default=0, ge=0)
    pending_question: PendingQuestion | None = None
    asked_questions: list[str] = Field(default_factory=list)   # question ids
    language: Language | None = None
    intake_done: bool = False

    @property
    def questions_asked(self) -> int:
        """Derived from the list, so the two can never disagree."""
        return len(self.asked_questions)