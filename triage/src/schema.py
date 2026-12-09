"""Core domain schema and Pydantic data models for the triage engine.

Primary models:
1. `PatientInfo`     - Patient demographics and chronic condition history
2. `Fact`            - Immutable clinical observation extracted from user input
3. `PendingQuestion` - Context for an active follow-up prompt awaiting a reply
4. `CaseState`       - Complete, immutable-by-convention session state across turns

Design invariant: unknown values are explicitly distinguished from negative assertions
(e.g., `age=None` or `chronic_conditions=None` means unknown; `chronic_conditions=[]`
means explicit "none").
"""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


# --------------------------------------------------------------------------
# 1. Domain enumerations
# --------------------------------------------------------------------------

class Status(str, Enum):
    PRESENT = "present"
    ABSENT = "absent"        # Explicit denial; never used for unasked facts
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
    """Normalized duration buckets mapped deterministically from extracted time expressions."""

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
    OTHER = "other"  # Third-party symptoms (e.g., family history) excluded from patient rules


class Source(str, Enum):
    CHAT = "chat"
    INTAKE = "intake"


class Sex(str, Enum):
    FEMALE = "female"
    MALE = "male"
    UNKNOWN = "unknown"  # Includes "prefer not to say"


class Reporter(str, Enum):
    SELF = "self"    # Patient reporting directly
    OTHER = "other"  # Caregiver or family member reporting on behalf of the patient


class Language(str, Enum):
    EN = "en"
    FR = "fr"
    AR = "ar"          # Modern Standard Arabic
    DARIJA = "darija"  # Tunisian Arabic (Arabic script or Arabizi)


class ChronicCondition(str, Enum):
    DIABETES = "diabetes"
    HIGH_BLOOD_PRESSURE = "high_blood_pressure"
    HEART_DISEASE = "heart_disease"
    LUNG_DISEASE = "lung_disease"
    KIDNEY_DISEASE = "kidney_disease"
    BLOOD_THINNERS = "blood_thinners"


# --------------------------------------------------------------------------
# 2. Clinical symptom vocabulary (two tiers)
# --------------------------------------------------------------------------

class FactName(str, Enum):
    # Tier 1: Primary presenting complaints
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
    OTHER_COMPLAINT = "other_complaint"  # Catch-all for unmapped complaints

    # Tier 2: Supporting signs and red-flag indicators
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
    HEAD_INJURY = "head_injury"


MAIN_COMPLAINTS = frozenset({
    FactName.CHEST_PAIN,
    FactName.BREATHING_DIFFICULTY,
    FactName.LOSS_OF_CONSCIOUSNESS,
    FactName.HEAVY_BLEEDING,
    FactName.SEIZURE,
    FactName.SEVERE_ALLERGIC_REACTION,
    FactName.MAJOR_TRAUMA,
    FactName.FEVER,
    FactName.ABDOMINAL_PAIN,
    FactName.HEADACHE,
    FactName.VOMITING_OR_DIARRHEA,
    FactName.MINOR_INJURY_OR_BURN,
    FactName.COUGH_OR_COLD,
    FactName.OTHER_COMPLAINT,
})

SUPPORTING_SIGNS = frozenset(set(FactName) - MAIN_COMPLAINTS)


# --------------------------------------------------------------------------
# 3. State and fact models
# --------------------------------------------------------------------------

class Fact(BaseModel):
    """Immutable clinical observation recorded at a specific conversation turn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: FactName
    status: Status
    onset: Onset = Onset.UNKNOWN
    severity: Severity = Severity.UNKNOWN
    duration: Duration = Duration.UNKNOWN
    experiencer: Experiencer = Experiencer.PATIENT
    evidence: str = Field(min_length=1)  # Verbatim substring from user utterance
    source: Source
    turn: int = Field(ge=0)


class PatientInfo(BaseModel):
    """Patient demographic and chronic-condition profile."""

    model_config = ConfigDict(extra="forbid")

    age: int | None = Field(default=None, ge=0, le=120)
    sex: Sex = Sex.UNKNOWN
    chronic_conditions: list[ChronicCondition] | None = None
    other_conditions_text: str | None = None
    reporter: Reporter = Reporter.SELF


class PendingQuestion(BaseModel):
    """Active follow-up prompt context used to interpret bare yes/no replies."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    target: FactName
    yes_status: Status = Status.PRESENT
    no_status: Status = Status.ABSENT
    asked_at_turn: int = Field(ge=0)
    attribute: Attribute | None = None


class CaseState(BaseModel):
    """Complete session state passed between stateless pipeline transitions."""

    model_config = ConfigDict(extra="forbid")

    patient: PatientInfo = Field(default_factory=PatientInfo)
    facts: list[Fact] = Field(default_factory=list)
    turn_count: int = Field(default=0, ge=0)
    pending_question: PendingQuestion | None = None
    asked_questions: list[str] = Field(default_factory=list)
    language: Language | None = None
    intake_done: bool = False

    @property
    def questions_asked(self) -> int:
        """Total number of follow-up questions asked in this session."""
        return len(self.asked_questions)