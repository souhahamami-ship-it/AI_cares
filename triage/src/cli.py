"""Command-line chat (layer 1, step 15): run the whole system by typing.

    python cli.py                  a normal conversation
    python cli.py --debug          also print what every step decided
    python cli.py --lang darija    force the language of the final screen
                                   (en, fr, ar, darija)
    python cli.py --llm groq       read the free text with Groq instead of the
                                   keyword stand-in (needs GROQ_API_KEY and
                                   `pip install groq`); --model and --mode
                                   (strict, best_effort, json_object) tune it

What it does: it is the INTERFACE. It holds no medical logic.
    - asks "what is happening?", then calls handle_message / handle_intake
      (step 9) and looks at result.action:
          ASK_INTAKE    -> the age / sex / conditions questions, as numbers
          ASK_QUESTION  -> shows the question text (step 10), reads the answer
          SHOW_RESULT   -> builds and prints the final screen (step 10)
    - free text is read by demo_extractor (keywords, NOT an AI) by default, or by
      the Groq extractor of step 13 with --llm groq.

The intake prompts exist in English and French only for now (the interface
strings are kept out of texts.json on purpose). The questions and the final
screen exist in all four languages.

Everything that talks to the keyboard and the screen goes through two small
functions (`ask` and `say`), so tests can play a whole conversation.
"""

import argparse
import re
import sys
from collections.abc import Callable, Sequence


from effective_facts import effective_facts
from explain import build_explanation, render_text
from intake import IntakeAnswers, parse_age
from llm_extractor import DEFAULT_MODEL, MODES, make_groq_client, make_groq_extractor
from pipeline import Action, Pipeline, TurnResult, handle_intake, handle_message, load_pipeline
from schema import CaseState, ChronicCondition, Language, Sex
from text import Texts, get_text, load_texts

from dotenv import load_dotenv
from pathlib import Path
# Get the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load the .env file
load_dotenv(BASE_DIR / ".env")

Ask = Callable[[str], str]
Say = Callable[[str], None]

MAX_STEPS = 60          # a safety net: a conversation can never loop forever

CONDITION_ORDER = (
    ChronicCondition.DIABETES,
    ChronicCondition.HIGH_BLOOD_PRESSURE,
    ChronicCondition.HEART_DISEASE,
    ChronicCondition.LUNG_DISEASE,
    ChronicCondition.KIDNEY_DISEASE,
    ChronicCondition.BLOOD_THINNERS,
)
NONE_NUMBER, OTHER_NUMBER, UNKNOWN_NUMBER = 7, 8, 9

BANNER = (
    "TRIAGE ASSISTANT (prototype, not a diagnosis). In a real emergency call 190.\n"
    "ASSISTANT DE TRIAGE (prototype, pas un diagnostic). En cas d'urgence vitale appelez le 190."
)

UI = {
    "en": {
        "first": "Describe what is happening / Décrivez ce qui se passe:\n> ",
        "intake_intro": "A few quick questions about the PATIENT (press Enter if you do not know):",
        "age": "Age in years: ",
        "sex": "Sex:  1) female   2) male   3) prefer not to say / I don't know\n> ",
        "conditions": (
            "Chronic conditions (type the numbers, separated by commas):\n"
            "  1) diabetes   2) high blood pressure   3) heart disease\n"
            "  4) asthma or lung disease   5) kidney disease   6) blood thinners\n"
            "  7) none   8) other   9) I don't know\n> "
        ),
        "other": "Which other condition? ",
        "invalid": "Sorry, I did not understand. Please try again.",
        "hint": "(yes / no / I don't know, or describe in your own words)",
        "bye": "Goodbye.",
    },
    "fr": {
        "first": "Describe what is happening / Décrivez ce qui se passe :\n> ",
        "intake_intro": "Quelques questions rapides sur le PATIENT (Entrée si vous ne savez pas) :",
        "age": "Âge en années : ",
        "sex": "Sexe :  1) femme   2) homme   3) je préfère ne pas dire / je ne sais pas\n> ",
        "conditions": (
            "Maladies chroniques (tapez les numéros, séparés par des virgules) :\n"
            "  1) diabète   2) hypertension   3) maladie du cœur\n"
            "  4) asthme ou maladie des poumons   5) maladie des reins   6) anticoagulants\n"
            "  7) aucune   8) autre   9) je ne sais pas\n> "
        ),
        "other": "Quelle autre maladie ? ",
        "invalid": "Désolé, je n'ai pas compris. Réessayez.",
        "hint": "(oui / non / je ne sais pas, ou décrivez avec vos mots)",
        "bye": "Au revoir.",
    },
}


def ui_for(language: Language | None) -> dict[str, str]:
    """English interface strings for English, French for everything else
    (French is also the default language of the texts)."""
    return UI["en"] if language == Language.EN else UI["fr"]


# --------------------------------------------------------------------------
# Intake, as numbered choices
# --------------------------------------------------------------------------

def parse_sex(raw: str) -> Sex | None:
    """'1' female, '2' male, '3' or blank unknown; anything else None (invalid)."""
    return {"1": Sex.FEMALE, "2": Sex.MALE, "3": Sex.UNKNOWN, "": Sex.UNKNOWN}.get(raw.strip())


def parse_conditions(raw: str) -> tuple[list[ChronicCondition] | None, bool] | None:
    """Read the numbers typed for the chronic conditions.

    Returns (conditions, wants_other_text), or None when the input is invalid.
      blank, or only 9      -> (None, False)   "I don't know"
      only 7                -> ([], False)     "none"
      1..6 and/or 8         -> (the chosen ones, True if 8 was chosen)
    A 7 or 9 typed together with real choices is ignored.
    """
    tokens = [t for t in re.split(r"[,\s;]+", raw.strip()) if t]
    if not tokens:
        return None, False
    if any(not t.isdecimal() or not 1 <= int(t) <= UNKNOWN_NUMBER for t in tokens):
        return None
    numbers = {int(t) for t in tokens}
    chosen = [CONDITION_ORDER[n - 1] for n in sorted(numbers) if n <= len(CONDITION_ORDER)]
    wants_other = OTHER_NUMBER in numbers
    if chosen or wants_other:
        return chosen, wants_other
    if NONE_NUMBER in numbers:
        return [], False
    return None, False


def run_intake(ask: Ask, say: Say, ui: dict[str, str]) -> IntakeAnswers:
    """Ask age, sex and chronic conditions. "I don't know" is never an error."""
    say(ui["intake_intro"])

    while True:                                           # age
        raw = ask(ui["age"])
        if not raw.strip():
            age = None
            break
        age = parse_age(raw)
        if age is not None:
            break
        say(ui["invalid"])

    while True:                                           # sex
        sex = parse_sex(ask(ui["sex"]))
        if sex is not None:
            break
        say(ui["invalid"])

    while True:                                           # chronic conditions
        parsed = parse_conditions(ask(ui["conditions"]))
        if parsed is not None:
            conditions, wants_other = parsed
            break
        say(ui["invalid"])

    other_text = ask(ui["other"]) if wants_other else None
    return IntakeAnswers(age=age, sex=sex, chronic_conditions=conditions,
                         other_conditions_text=other_text)


# --------------------------------------------------------------------------
# The debug view: what every step decided
# --------------------------------------------------------------------------

def format_debug(result: TurnResult) -> str:
    """A few lines that show the system thinking (for --debug and for learning)."""
    d = result.decision
    level = d.level.value if d.level else "no level yet"
    facts = []
    for name, fact in effective_facts(result.state).items():
        details = [v.value for v in (fact.onset, fact.severity, fact.duration) if v.value != "unknown"]
        facts.append(f"{name.value}={fact.status.value}" + (f"({','.join(details)})" if details else ""))
    rules = sorted(m.rule.id for m in d.matches)
    pending = result.state.pending_question.question_id if result.state.pending_question else None
    lines = [
        f"[debug] action={result.action.value} | decision={level}, final={d.final}, reason={d.reason.value}",
        f"[debug] rules behind the decision: {rules or '-'}",
        f"[debug] facts: {', '.join(facts) or '-'}",
        f"[debug] asked={result.state.asked_questions} | pending={pending} | turn={result.state.turn_count}",
    ]
    if result.issues:
        lines.append("[debug] verification: " + "; ".join(f"{i.kind.value} ({i.detail})" for i in result.issues))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# The chat
# --------------------------------------------------------------------------

def run_chat(
    pipeline: Pipeline,
    texts: Texts,
    ask: Ask,
    say: Say,
    force_language: Language | None = None,
    debug: bool = False,
) -> TurnResult:
    """Play one whole conversation. Returns the last TurnResult (a SHOW_RESULT)."""
    say(BANNER)
    result = handle_message(pipeline, CaseState(), ask(ui_for(force_language)["first"]))

    for _ in range(MAX_STEPS):
        if debug:
            say(format_debug(result))
        language = force_language or result.state.language
        ui = ui_for(language)

        if result.action == Action.ASK_INTAKE:
            answers = run_intake(ask, say, ui)
            result = handle_intake(pipeline, result.state, answers)

        elif result.action == Action.ASK_QUESTION:
            say(get_text(texts, result.question.key, language))
            reply = ask(ui["hint"] + "\n> ")
            result = handle_message(pipeline, result.state, reply)

        else:                                               # Action.SHOW_RESULT
            explanation = build_explanation(result.decision, language, texts, pipeline.lookup)
            say("")
            say(render_text(explanation))
            return result

    raise RuntimeError("the conversation did not end: this should never happen")


def build_extractor(name: str, model: str = DEFAULT_MODEL, mode: str = "strict", client=None):
    """The function that reads free text: the keyword stand-in, or Groq.

    `client` is for tests (a fake with the same shape as the real one); without
    it, the real Groq client is created from GROQ_API_KEY.
    """

    return make_groq_extractor(client or make_groq_client(), model=model, mode=mode)


def main(argv: Sequence[str] | None = None, ask: Ask = input, say: Say = print, client=None) -> int:
    parser = argparse.ArgumentParser(description="Triage assistant, command-line prototype")
    parser.add_argument("--lang", choices=[language.value for language in Language],
                        help="force the language of the questions and the final screen")
    parser.add_argument("--debug", action="store_true", help="print what every step decided")
    parser.add_argument("--llm", choices=["demo", "groq"], default="demo",
                        help="who reads the free text: the keyword stand-in (default) or Groq")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Groq model (with --llm groq)")
    parser.add_argument("--mode", choices=MODES, default="strict", help="Groq output mode (with --llm groq)")
    args = parser.parse_args(argv)

    language = Language(args.lang) if args.lang else None
    try:
        extractor = build_extractor(args.llm, args.model, args.mode, client)
    except RuntimeError as error:                          # no key, or no groq package
        say(f"Error: {error}")
        return 2

    pipeline = load_pipeline(extractor)
    texts = load_texts()
    try:
        run_chat(pipeline, texts, ask, say, force_language=language, debug=args.debug)
    except (EOFError, KeyboardInterrupt):
        say("\n" + ui_for(language)["bye"])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())