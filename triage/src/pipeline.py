"""Stateless triage orchestrator: coordinates extraction, verification, rules, and next actions.

Inputs:
    - `Pipeline`: immutable configuration bundle (ruleset, checklists, short-answer lookup,
      extractor callable, and question limit)
    - Current `CaseState`
    - Patient free-text message (`handle_message`) or structured intake (`handle_intake`)

Output:
    - `TurnResult`: updated `CaseState`, evaluated `Decision`, next UI `Action`, optional
      `NextQuestion`, and any verification `Issue` records from the turn.

Message lifecycle (`handle_message`):
    1. Increment `turn_count`.
    2. If a question is pending, attempt deterministic short-answer parsing (`apply_short_answer`).
       If matched, skip LLM extraction and proceed to step 4.
    3. Otherwise (for non-blank messages), run `extractor(message, state)` followed by
       `verify_extraction` (retrying once if recommended), append surviving facts, update
       language/reporter metadata, and clear `pending_question`.
    4. Resolve `effective_facts`, evaluate `match_rules` and `checklist_done`, and call `decide`.
    5. Determine next UI action:
         - Final `EMERGENCY` -> `SHOW_RESULT` (intake skipped)
         - Intake needed     -> `ASK_INTAKE`
         - Final decision    -> `SHOW_RESULT`
         - Otherwise         -> `ask_next` -> `ASK_QUESTION`

Design decisions:
1. Dependency-injected extractor: accepts any `(message, state) -> raw` callable so tests
   run deterministically without network calls. `pending_question` remains visible in `state`
   during extraction so contextual replies ("only when I walk") can be resolved, then clears.
2. Deterministic-first short answers: unambiguous replies ("yes", "no", "I don't know") bypass
   the LLM completely.
3. Emergency intake bypass: only an immediate final `EMERGENCY` skips demographic/history intake,
   because non-emergency rules depend on age and chronic conditions.
4. Fail-safe extraction: extractor exceptions or invalid payloads yield zero new facts rather
   than crashing; at the question limit, incomplete cases safely default to `HIGH`.
5. Single verification retry: retries at most once when `retry_recommended` is set, adopting
   the retry only if `usable` is True.
6. Blank message handling: whitespace-only turns consume a turn without calling the LLM,
   ensuring vague/unresponsive sessions terminate safely at `max_questions`.
7. Pure state transitions: inputs are never mutated in place; `turn_count` advances only on
   `handle_message` (not `handle_intake`).
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from answers import Answer, apply_short_answer, load_short_answers
from checklists import ChecklistSet, checklist_done, load_checklists
from decision import DEFAULT_MAX_QUESTIONS, Decision, Level, decide
from effective_facts import effective_facts
from intake import IntakeAnswers, apply_intake, intake_needed
from matcher import match_rules
from questions import NextQuestion, ask_next
from rules import RuleSet, load_rules
from schema import CaseState
from verify import Issue, Verified, verify_extraction

# Callable signature for free-text fact extractors: (message, state) -> unverified raw output
Extractor = Callable[[str, CaseState], object]


class Action(str, Enum):
    ASK_INTAKE = "ask_intake"      # Prompt for age, sex, and chronic conditions
    ASK_QUESTION = "ask_question"  # Prompt with `result.question`
    SHOW_RESULT = "show_result"    # Terminate conversation and display final decision


@dataclass(frozen=True)
class Pipeline:
    """Immutable configuration and dependencies required to run triage turns."""

    ruleset: RuleSet
    checklists: ChecklistSet
    lookup: dict[str, Answer]
    extractor: Extractor
    max_questions: int = DEFAULT_MAX_QUESTIONS


@dataclass(frozen=True)
class TurnResult:
    """Output of a single pipeline transition.

    Attributes:
        state: Updated `CaseState` after applying the turn or intake.
        decision: Current `Decision` (triage level, finality, reason, and supporting matches).
        action: Next step required from the interface (`ASK_INTAKE`, `ASK_QUESTION`, `SHOW_RESULT`).
        question: Follow-up `NextQuestion` when `action == Action.ASK_QUESTION`, else `None`.
        issues: Verification issues recorded during extraction on this turn.
    """

    state: CaseState
    decision: Decision
    action: Action
    question: NextQuestion | None = None
    issues: tuple[Issue, ...] = ()


def load_pipeline(extractor: Extractor, max_questions: int = DEFAULT_MAX_QUESTIONS) -> Pipeline:
    """Load rules, checklists, and short-answer dictionaries into a configured `Pipeline`."""
    return Pipeline(
        ruleset=load_rules(),
        checklists=load_checklists(),
        lookup=load_short_answers(),
        extractor=extractor,
        max_questions=max_questions,
    )


def _apply_verified(state: CaseState, verified: Verified) -> CaseState:
    """Append verified facts and update language/reporter metadata without mutating `state`."""
    new = state.model_copy(
        deep=True,
        update={
            "facts": [*state.facts, *verified.facts],
            "language": verified.language if verified.language is not None else state.language,
        },
    )
    if verified.reporter is not None:
        new = new.model_copy(
            update={"patient": new.patient.model_copy(update={"reporter": verified.reporter})}
        )
    return new


# --------------------------------------------------------------------------
# Pipeline evaluation and turn transitions
# --------------------------------------------------------------------------

def _evaluate(pipeline: Pipeline, state: CaseState) -> Decision:
    """Resolve effective facts, match clinical rules, check checklists, and compute `Decision`."""
    facts = effective_facts(state)
    matches = match_rules(pipeline.ruleset, facts, state.patient)
    done = checklist_done(pipeline.checklists, facts, state.asked_questions)
    return decide(
        matches,
        checklist_done=done,
        questions_asked=state.questions_asked,
        max_questions=pipeline.max_questions,
    )


def _extract(pipeline: Pipeline, state: CaseState, message: str, turn: int) -> Verified:
    """Invoke the extractor, verify its output, and retry once if verification recommends it."""
    def attempt() -> Verified:
        try:
            raw = pipeline.extractor(message, state)
        except Exception:
            raw = None
        return verify_extraction(raw, message, turn)

    first = attempt()
    if not first.retry_recommended:
        return first
    second = attempt()
    return second if second.usable else first


def _finish(
    pipeline: Pipeline,
    state: CaseState,
    decision: Decision,
    turn: int,
    issues: tuple[Issue, ...],
) -> TurnResult:
    """Select the next interface `Action` (and follow-up question if needed) from `decision`."""
    question: NextQuestion | None = None
    emergency = decision.level == Level.EMERGENCY and decision.final
    if intake_needed(state, emergency):
        action = Action.ASK_INTAKE
    elif decision.final:
        action = Action.SHOW_RESULT
    else:
        state, question = ask_next(state, pipeline.checklists, turn)
        action = Action.ASK_QUESTION
    return TurnResult(state=state, decision=decision, action=action, question=question, issues=issues)


def handle_message(pipeline: Pipeline, state: CaseState, message: str) -> TurnResult:
    """Process one patient message turn and return the resulting `TurnResult`."""
    turn = state.turn_count + 1
    state = state.model_copy(update={"turn_count": turn})
    issues: tuple[Issue, ...] = ()

    answered = (
        apply_short_answer(state, message, turn, pipeline.lookup)
        if state.pending_question is not None
        else None
    )

    if answered is not None:
        state = answered
    else:
        if message.strip():
            verified = _extract(pipeline, state, message, turn)
            state = _apply_verified(state, verified)
            issues = tuple(verified.issues)
        if state.pending_question is not None:
            state = state.model_copy(update={"pending_question": None})

    decision = _evaluate(pipeline, state)
    return _finish(pipeline, state, decision, turn, issues)


def handle_intake(pipeline: Pipeline, state: CaseState, answers: IntakeAnswers) -> TurnResult:
    """Apply completed intake answers and advance the conversation without incrementing `turn_count`."""
    state = apply_intake(state, answers)
    decision = _evaluate(pipeline, state)
    return _finish(pipeline, state, decision, state.turn_count, ())