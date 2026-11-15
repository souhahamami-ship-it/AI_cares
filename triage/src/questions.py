#pick the next question
"""Question builder (layer 1, step 7): choose the next question and REMEMBER it.

What goes in:   the CaseState (facts, asked_questions, ...)
                the ChecklistSet (step 4)
                the turn number of the question
What comes out: a NEW CaseState, and a NextQuestion (which template to show)

Where it sits in the loop:
    decide() says "keep asking"
        -> ask_next()              <-- this file: picks a question, takes notes
        -> (the patient answers)
        -> apply_short_answer()    step 6: reads the answer using those notes

The two notes ask_next writes:
    state.pending_question  so a bare "yes" keeps its meaning (step 6 reads it)
    state.asked_questions   so a question is never repeated, and so it counts
                            toward the question limit of decide()

This file decides WHAT to ask. The WORDING comes later: fixed templates
(step 10) and the LLM (step 14). It only returns a template key.

Decisions behind this file
--------------------------
1. One entry point, ask_next. It calls effective_facts and next_item itself.
2. It ALWAYS returns a question, never None. When the checklists have nothing
   left to ask (a vague message, or other_complaint), it asks the OPEN question.
3. The open question is not a yes/no question ("Can you tell me more?"), so it
   sets NO pending question. The next message goes to the LLM extractor.
4. The open question still counts toward the limit: its id (open.1, open.2,
   ...) goes into asked_questions. That is what makes a patient who keeps
   giving vague answers end in HIGH after the limit (README test 8).
5. The open question has two wordings: question_open the first time,
   question_open_again afterwards (a repeated identical question feels broken).
6. Every checklist question is phrased so that "yes" means the symptom is
   there, so pending.yes_status / no_status keep their defaults. (A rule for
   the templates of step 10.)
7. ask_next does NOT check the question limit. decide() does that, and the
   pipeline only calls ask_next when the decision is not final.
8. ask_next does NOT change turn_count (the pipeline does) and does NOT touch
   the facts.
"""

from dataclasses import dataclass
from collections.abc import Sequence

from checklists import ChecklistSet, next_item
from effective_facts import effective_facts
from schema import CaseState, PendingQuestion

OPEN_QUESTION_KEY = "question_open"
OPEN_AGAIN_KEY = "question_open_again"
OPEN_ID_PREFIX = "open."          # open.1, open.2, ...


@dataclass(frozen=True)
class NextQuestion:
    """What the caller needs to show the question.

    key     : template key, e.g. "question_headache_onset" or "question_open".
              Step 10 maps each key to a reviewed sentence per language.
    pending : the pending question that was stored in the state, or None for
              the open question.
    """

    key: str
    pending: PendingQuestion | None


def all_question_keys(checklists: ChecklistSet) -> set[str]:
    """Every template key that can ever be asked (complete: used by step 10).

    Step 10 will test that each of these has a reviewed text in every language.
    """
    keys = {OPEN_QUESTION_KEY, OPEN_AGAIN_KEY}
    for checklist in checklists.checklists:
        for item in checklist.items:
            keys.add(item.question_key)
    return keys


# --------------------------------------------------------------------------
# YOUR PART
#    Pure functions: never modify the arguments.
# --------------------------------------------------------------------------

def _count_open_questions(asked_questions: Sequence[str]) -> int:
    """How many open questions were already asked?

    Count the ids that start with OPEN_ID_PREFIX.
        []                              -> 0
        ["fever", "open.1", "open.2"]   -> 2

    Hint: str.startswith(). A generator expression with sum() does it in one line.
    """
    return sum(1 for q in asked_questions if q.startswith(OPEN_ID_PREFIX))


def ask_next(
    state: CaseState,
    checklists: ChecklistSet,
    turn: int,
) -> tuple[CaseState, NextQuestion]:
    """Pick the next question and record it. Returns (new state, NextQuestion).
    1. Find the best unanswered checklist item:
           facts = effective_facts(state)
           item  = next_item(checklists, facts, state.asked_questions)
    2. If there IS an item (a checklist question):
         - build a PendingQuestion:
               question_id   = item.question_id
               target        = item.fact
               attribute     = item.attribute
               asked_at_turn = turn
           (yes_status / no_status keep their defaults)
         - new state: pending_question = that PendingQuestion, and
           item.question_id appended to asked_questions;
         - NextQuestion(key=item.question_key, pending=that PendingQuestion).

    3. If there is NO item (nothing left to ask):
         - n = number of open questions asked so far (_count_open_questions);
         - new id = OPEN_ID_PREFIX + str(n + 1)         ("open.1", "open.2", ...)
         - key    = OPEN_QUESTION_KEY if n == 0 else OPEN_AGAIN_KEY
         - new state: pending_question = None (this clears any stale one),
           the new id appended to asked_questions;
         - NextQuestion(key=key, pending=None).

    Always: the `state` argument is left untouched, and nothing else in the new
    state changes (facts, patient, turn_count, language, intake_done).

    Hints:
      - state.model_copy(deep=True, update={...}) like in apply_short_answer.
      - [*state.asked_questions, new_id] builds the new list without editing the old one.
      - Build the PendingQuestion once and use the SAME object in the state and
        in the NextQuestion.
    """
    nextquestion = next_item(checklists, effective_facts(state), state.asked_questions)
    if nextquestion is not None:
        pending_question = PendingQuestion(
            question_id=nextquestion.question_id,
            target=nextquestion.fact,
            attribute=nextquestion.attribute,
            asked_at_turn=turn,
        )
        new_state = state.model_copy(deep=True, update={
            "pending_question": pending_question,
            "asked_questions": [*state.asked_questions, nextquestion.question_id],
        })
        return new_state, NextQuestion(key=nextquestion.question_key, pending=pending_question)
    n = _count_open_questions(state.asked_questions)
    new_id = OPEN_ID_PREFIX + str(n + 1)
    key = OPEN_QUESTION_KEY if n == 0 else OPEN_AGAIN_KEY
    new_state = state.model_copy(deep=True, update={
        "pending_question": None,
        "asked_questions": [*state.asked_questions, new_id],
    })
    return new_state, NextQuestion(key=key, pending=None)