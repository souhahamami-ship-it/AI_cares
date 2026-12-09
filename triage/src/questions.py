"""Question selection: chooses the next follow-up question and records it in state.

Inputs:
    - Current `CaseState` (facts, `asked_questions`, etc.)
    - Validated `ChecklistSet`
    - Current conversation `turn` number

Outputs:
    - A new `CaseState` with `pending_question` and `asked_questions` updated
    - A `NextQuestion` containing the localized template key and optional `PendingQuestion`

Loop integration:
    `decide()` signals non-final -> `ask_next()` selects a question and updates state
    -> patient replies -> `apply_short_answer()` or LLM extraction resolves the reply

This module selects *which* question to ask and emits a template key; localized phrasing
is handled downstream by `text.py` and `explain.py`.

Design decisions:
1. Always returns a question: when active checklists have no remaining items (e.g., vague
   utterances or `other_complaint`), falls back to an open-ended clarification prompt.
2. Open-ended prompts clear `pending_question`: because an open question ("Can you tell me
   more?") is not a yes/no prompt, `pending_question` is set to `None` so the reply routes
   directly to full extraction.
3. Question-limit accounting: open questions still append sequential IDs (`open.1`, `open.2`, ...)
   to `asked_questions` so unresponsive or vague sessions terminate safely at `max_questions`.
4. Varied open-question phrasing: uses `OPEN_QUESTION_KEY` on the first open prompt and
   `OPEN_AGAIN_KEY` on subsequent prompts to avoid verbatim repetition.
5. Affirmative alignment: all checklist templates are phrased so "yes" indicates presence,
   allowing `PendingQuestion` to retain its default `yes_status` / `no_status`.
6. Pure state transition: never mutates `state`, `facts`, or `turn_count`.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from checklists import ChecklistSet, next_item
from effective_facts import effective_facts
from schema import CaseState, PendingQuestion

OPEN_QUESTION_KEY = "question_open"
OPEN_AGAIN_KEY = "question_open_again"
OPEN_ID_PREFIX = "open."  # Sequential IDs: open.1, open.2, ...


@dataclass(frozen=True)
class NextQuestion:
    """Selected follow-up question metadata.

    Attributes:
        key: Template lookup key (e.g., `"question_headache_onset"` or `"question_open"`).
        pending: Associated `PendingQuestion` stored in `CaseState`, or `None` for open prompts.
    """

    key: str
    pending: PendingQuestion | None


def all_question_keys(checklists: ChecklistSet) -> set[str]:
    """Return every question template key referenced by `checklists` plus open-question keys."""
    keys = {OPEN_QUESTION_KEY, OPEN_AGAIN_KEY}
    for checklist in checklists.checklists:
        for item in checklist.items:
            keys.add(item.question_key)
    return keys


# --------------------------------------------------------------------------
# Question selection
# --------------------------------------------------------------------------

def _count_open_questions(asked_questions: Sequence[str]) -> int:
    """Count how many open-ended questions (`open.*`) have already been asked."""
    return sum(1 for q in asked_questions if q.startswith(OPEN_ID_PREFIX))


def ask_next(
    state: CaseState,
    checklists: ChecklistSet,
    turn: int,
) -> tuple[CaseState, NextQuestion]:
    """Select the next question to ask and return `(updated_state, NextQuestion)`.

    If an unresolved checklist item exists, sets `pending_question` and appends its
    `question_id` to `asked_questions`. Otherwise, falls back to an open-ended question
    (`open.1`, `open.2`, ...) with `pending_question=None`.
    """
    item = next_item(checklists, effective_facts(state), state.asked_questions)
    if item is not None:
        pending_question = PendingQuestion(
            question_id=item.question_id,
            target=item.fact,
            attribute=item.attribute,
            asked_at_turn=turn,
        )
        new_state = state.model_copy(
            deep=True,
            update={
                "pending_question": pending_question,
                "asked_questions": [*state.asked_questions, item.question_id],
            },
        )
        return new_state, NextQuestion(key=item.question_key, pending=pending_question)

    open_count = _count_open_questions(state.asked_questions)
    new_id = f"{OPEN_ID_PREFIX}{open_count + 1}"
    key = OPEN_QUESTION_KEY if open_count == 0 else OPEN_AGAIN_KEY
    new_state = state.model_copy(
        deep=True,
        update={
            "pending_question": None,
            "asked_questions": [*state.asked_questions, new_id],
        },
    )
    return new_state, NextQuestion(key=key, pending=None)