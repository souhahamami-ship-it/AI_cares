"""Pipeline (layer 1, step 9): the conductor. One call per patient action.

What goes in:   a Pipeline (the rules, checklists, dictionary, extractor, limit)
                the CaseState before this action
                the patient's message (handle_message) or the intake answers
                (handle_intake)
What comes out: a TurnResult: the NEW state, the Decision, and an ACTION that
                tells the interface what to show next.

It is still STATELESS (state in, new state out) and it has NO LLM inside: the
extractor is a parameter. In tests it is a scripted fake, so every
conversation is reproducible. Step 13 plugs the real LLM in without changing
this file.

The flow for a message:

    1. turn_count + 1
    2. Is there a pending question?
         yes -> apply_short_answer (step 6, no LLM)
                a clear short answer  -> go to 4
                anything else         -> go to 3
    3. extractor(message, state) -> verify_extraction (step 8)
         retry ONCE if verification recommends it
         append the surviving facts; update language and reporter
         the pending question is dropped afterwards
    4. effective_facts -> match_rules -> checklist_done -> decide
    5. choose the action:
         final EMERGENCY         -> SHOW_RESULT     (intake is skipped)
         intake still needed     -> ASK_INTAKE
         decision is final       -> SHOW_RESULT
         otherwise               -> ask_next (step 7) -> ASK_QUESTION

handle_intake does apply_intake, then steps 4 and 5. It is not a turn.

Decisions behind this file
--------------------------
1. The extractor is a parameter: a function (message, state) -> raw output.
   It gets the STATE so a real LLM can see the pending question and read
   "only when I walk" as an answer to it. So the pending question is dropped
   AFTER the extraction, not before.
2. Short answers come first and are deterministic: the LLM is only called when
   the message is not a clear short answer to the pending question.
3. Only EMERGENCY skips intake. Every other result waits for the intake,
   because it depends on age and conditions (a fever is HIGH at 70, not at 30).
4. A failing extractor fails safe: an exception counts as an unusable output
   (verify_extraction(None, ...)). After the one retry the turn simply has no
   new facts, and the conversation goes on with questions. At worst it ends in
   HIGH after the limit. It never crashes and never gives LOW.
5. Retry once, only when verification recommends it. If the retry is usable
   it REPLACES the first result; otherwise the first result is kept.
6. Free text abandons the pending question. Its id is already in
   asked_questions, so it still counts and is never asked twice.
7. A blank message is a turn that makes no LLM call and adds no facts. That
   is what makes README test 8 (a vague patient) end in HIGH.
8. The pipeline produces NO text. Step 10 builds the explanation.
9. Nothing is modified in place. turn_count grows only in handle_message.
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

# (message, state) -> the raw output of the LLM, still UNTRUSTED
Extractor = Callable[[str, CaseState], object]


class Action(str, Enum):
    ASK_INTAKE = "ask_intake"          # show the age / sex / chronic diseases buttons
    ASK_QUESTION = "ask_question"      # show result.question
    SHOW_RESULT = "show_result"        # the conversation is over: show the decision


@dataclass(frozen=True)
class Pipeline:
    """Everything the pipeline needs, bundled once."""

    ruleset: RuleSet
    checklists: ChecklistSet
    lookup: dict[str, Answer]
    extractor: Extractor
    max_questions: int = DEFAULT_MAX_QUESTIONS


@dataclass(frozen=True)
class TurnResult:
    """What one call returns.

    state    : the NEW state
    decision : the Decision (level or None, final or not, reason, supporting rules)
    action   : what the interface does next
    question : the NextQuestion when action is ASK_QUESTION, else None
    issues   : what verification dropped or repaired this turn (for logs)
    """

    state: CaseState
    decision: Decision
    action: Action
    question: NextQuestion | None = None
    issues: tuple[Issue, ...] = ()


def load_pipeline(extractor: Extractor, max_questions: int = DEFAULT_MAX_QUESTIONS) -> Pipeline:
    """Load rules.json, checklists.json and short_answers.json (complete)."""
    return Pipeline(
        ruleset=load_rules(),
        checklists=load_checklists(),
        lookup=load_short_answers(),
        extractor=extractor,
        max_questions=max_questions,
    )


def _apply_verified(state: CaseState, verified: Verified) -> CaseState:
    """Add the verified facts to the state (complete).

    The latest valid language and reporter win. Never edits `state`.
    """
    new = state.model_copy(deep=True, update={
        "facts": [*state.facts, *verified.facts],
        "language": verified.language if verified.language is not None else state.language,
    })
    if verified.reporter is not None:
        new = new.model_copy(update={"patient": new.patient.model_copy(update={"reporter": verified.reporter})})
    return new


# --------------------------------------------------------------------------
# YOUR PART
#    Pure functions: never modify the arguments.
# --------------------------------------------------------------------------

def _evaluate(pipeline: Pipeline, state: CaseState) -> Decision:
    """The whole brain in four lines: facts -> rules -> checklist -> decision.

        facts   = effective_facts(state)
        matches = match_rules(pipeline.ruleset, facts, state.patient)
        done    = checklist_done(pipeline.checklists, facts, state.asked_questions)
        return decide(matches, checklist_done=done,
                      questions_asked=state.questions_asked,
                      max_questions=pipeline.max_questions)
    """
    facts = effective_facts(state)
    matches = match_rules(pipeline.ruleset, facts, state.patient)
    done = checklist_done(pipeline.checklists, facts, state.asked_questions)
    return decide(matches, checklist_done=done,
                  questions_asked=state.questions_asked,
                  max_questions=pipeline.max_questions)


def _extract(pipeline: Pipeline, state: CaseState, message: str, turn: int) -> Verified:
    """Call the extractor, verify its output, retry ONCE if recommended.

    One attempt:
        - call pipeline.extractor(message, state);
        - if it raises ANY Exception, the raw output is None (decision 4);
        - return verify_extraction(raw, message, turn).
    Then:
        first = attempt
        if not first.retry_recommended          -> return first
        second = attempt (a fresh call)
        return second if second.usable else first
    The extractor is called at most twice per message.

    Hint: define a small inner function `attempt()` so you write the
    try / except only once.
    """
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
    """Choose the action (step 5 of the flow) and build the TurnResult.

        emergency = decision.level == Level.EMERGENCY and decision.final
        if intake_needed(state, emergency):   -> ASK_INTAKE   (state unchanged)
        if decision.final:                    -> SHOW_RESULT  (state unchanged)
        otherwise:  state, question = ask_next(state, pipeline.checklists, turn)
                                              -> ASK_QUESTION, with that question

    ASK_INTAKE and SHOW_RESULT have question=None.
    Always return the `decision` and the `issues` you were given.
    """
    action: Action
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
    """The patient typed something. Follow the flow in the module docstring.

    In detail:
        turn  = state.turn_count + 1
        state = a copy with turn_count = turn
        issues = ()
        if there is a pending question:
            answered = apply_short_answer(state, message, turn, pipeline.lookup)
        if a short answer was applied:  state = answered
        else:
            if message.strip():                         # a blank message makes no LLM call
                verified = _extract(pipeline, state, message, turn)
                state = _apply_verified(state, verified)
                issues = verified.issues
            state = a copy with pending_question = None   # decision 6
        decision = _evaluate(pipeline, state)
        return _finish(pipeline, state, decision, turn, issues)

    Note: _extract gets the state WHILE the pending question is still set
    (decision 1). Clear it only afterwards.
    """
    turn = state.turn_count + 1
    state = state.model_copy(update={"turn_count": turn})
    if state.pending_question is not None:
        answered = apply_short_answer(state, message, turn, pipeline.lookup)
        if answered is not None:
            state = answered
            issues: tuple[Issue, ...] = ()
        else:
            if message.strip():
                verified = _extract(pipeline, state, message, turn)
                state = _apply_verified(state, verified)
                issues = tuple(verified.issues)
            else:
                issues = ()
            state = state.model_copy(update={"pending_question": None})
    else:
        if message.strip():
            verified = _extract(pipeline, state, message, turn)
            state = _apply_verified(state, verified)
            issues = tuple(verified.issues)
        else:
            issues = ()
    decision = _evaluate(pipeline, state)
    return _finish(pipeline, state, decision, turn, issues)

def handle_intake(pipeline: Pipeline, state: CaseState, answers: IntakeAnswers) -> TurnResult:
    """The patient tapped the intake buttons. Not a turn: turn_count stays.

        state    = apply_intake(state, answers)
        decision = _evaluate(pipeline, state)
        return _finish(pipeline, state, decision, state.turn_count, ())
    """
    turn = state.turn_count
    state = apply_intake(state, answers)
    decision = _evaluate(pipeline, state)
    return _finish(pipeline, state, decision, turn, ())