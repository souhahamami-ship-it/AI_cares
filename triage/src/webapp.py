"""Web app (layer 1, step 16): the whole project in a browser.

    pip install fastapi uvicorn
    python webapp.py                     keyword extractor, no key needed
    TRIAGE_LLM=groq GROQ_API_KEY=... python webapp.py
    then open  http://127.0.0.1:8000

What this file is: a thin SERVER around the pipeline of step 9. It contains no
medical logic. For each request it does exactly what cli.py does for each line
typed: call handle_message / handle_intake, look at result.action, and build
the screen with texts + explanation. The only new idea is the session: the
pipeline is stateless (state in, new state out), so the server keeps each
patient's CaseState in memory between two requests.

    browser (web/app.js)  --JSON-->  this file  -->  pipeline (steps 1 to 9)
                          <--JSON--              <--  texts + explanation (step 10)

Decisions behind this file
--------------------------
1. SESSIONS LIVE IN MEMORY ONLY. Nothing is written to disk and nothing is
   logged. A session expires after SESSION_TTL_SECONDS of silence, and it is
   DELETED the moment the result is shown. The server never sends the state to
   the browser: only a "view" (the question, or the final screen).
2. THE BROWSER NEVER DECIDES. It sends text, intake answers and an optional
   language. Levels, rules, texts and the explanation all come from the server.
3. FAIL FAST: TRIAGE_LLM=groq without GROQ_API_KEY stops at startup. There is
   no silent fallback to the keyword reader.
4. LOCAL BY DEFAULT: it listens on 127.0.0.1 only. Putting it on the internet
   needs HTTPS, rate limiting, a real session store and a legal review: see the
   notes in the answer, not just this file.
5. STRICT BROWSER RULES: a Content-Security-Policy that allows only our own
   files, no cookies, no inline script, and `Cache-Control: no-store` on every
   API answer.
6. Every limit is enforced HERE (message length, age range, session count),
   because the browser can always be bypassed.
"""

import json
import os
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from cli import build_extractor
from effective_facts import effective_facts
from explain import build_explanation
from intake import IntakeAnswers, intake_needed
from llm_extractor import DEFAULT_MODEL
from pipeline import Action, Pipeline, TurnResult, handle_intake, handle_message, load_pipeline
from questions import OPEN_AGAIN_KEY, OPEN_QUESTION_KEY
from schema import CaseState, Language
from decision import Level
from text import DEFAULT_LANGUAGE, Texts, get_text, load_texts

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent

WEB_DIR = SRC_DIR / "web"
UI_STRINGS_PATH = ROOT / "data" / "ui_strings.json"

MAX_MESSAGE_CHARS = 1000
SESSION_TTL_SECONDS = 30 * 60
MAX_SESSIONS = 1000
RTL_LANGUAGES = frozenset({Language.AR, Language.DARIJA})
EMERGENCY_CALL = "tel:190"

CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


# --------------------------------------------------------------------------
# Interface strings (data, like the texts)
# --------------------------------------------------------------------------

def load_ui_strings(path: Path | str = UI_STRINGS_PATH) -> dict[str, dict[str, str]]:
    """language code -> {key -> text}. Raises ValueError if a language lacks a key."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)["strings"]
    codes = [language.value for language in Language]
    result: dict[str, dict[str, str]] = {code: {} for code in codes}
    for key, by_language in raw.items():
        if set(by_language) != set(codes):
            raise ValueError(f"ui string '{key}': languages must be exactly {sorted(codes)}")
        for code in codes:
            if not by_language[code].strip():
                raise ValueError(f"ui string '{key}' ({code}) is empty")
            result[code][key] = by_language[code]
    return result


# --------------------------------------------------------------------------
# Sessions: in memory, expiring, capped
# --------------------------------------------------------------------------

class SessionFullError(RuntimeError):
    """Too many conversations at the same time."""


class SessionStore:
    """CaseStates in memory, keyed by an unguessable id. Thread-safe.

    Nothing is persisted. `clock` is injectable so tests can move time.
    """

    def __init__(self, ttl: float = SESSION_TTL_SECONDS, max_sessions: int = MAX_SESSIONS,
                 clock: Callable[[], float] = time.monotonic):
        self._ttl = ttl
        self._max = max_sessions
        self._clock = clock
        self._items: dict[str, tuple[float, CaseState]] = {}
        self._lock = threading.Lock()

    def _purge(self, now: float) -> None:
        for session_id in [s for s, (deadline, _) in self._items.items() if deadline <= now]:
            del self._items[session_id]

    def save(self, session_id: str | None, state: CaseState) -> str:
        """Store `state` and return its id (a new id if `session_id` is None or unknown)."""
        with self._lock:
            now = self._clock()
            self._purge(now)
            if session_id is None or session_id not in self._items:
                if len(self._items) >= self._max:
                    raise SessionFullError("too many conversations")
                session_id = secrets.token_urlsafe(16)
            self._items[session_id] = (now + self._ttl, state.model_copy(deep=True))
            return session_id

    def get(self, session_id: str) -> CaseState | None:
        """A copy of the state, or None if unknown or expired. Reading renews the session."""
        with self._lock:
            now = self._clock()
            self._purge(now)
            item = self._items.get(session_id)
            if item is None:
                return None
            self._items[session_id] = (now + self._ttl, item[1])
            return item[1].model_copy(deep=True)

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._items.pop(session_id, None)

    def __len__(self) -> int:
        with self._lock:
            self._purge(self._clock())
            return len(self._items)


# --------------------------------------------------------------------------
# Requests and the view sent back
# --------------------------------------------------------------------------

class MessageIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str | None = Field(default=None, max_length=100)
    message: str = Field(max_length=MAX_MESSAGE_CHARS)
    lang: Language | None = None          # chosen BY HAND in the page
    hint: Language | None = None          # the browser's language, used until the patient's is detected


class IntakeIn(IntakeAnswers):
    """The intake answers (validated by IntakeAnswers) plus the session and the language."""

    session_id: str = Field(max_length=100)
    lang: Language | None = None
    hint: Language | None = None


def build_view(
    result: TurnResult,
    session_id: str | None,
    pipeline: Pipeline,
    texts: Texts,
    lang: Language | None,
    hint: Language | None,
    debug: bool,
) -> dict:
    """What the page needs to draw the next screen. Never the CaseState itself."""
    language = lang or result.state.language or hint or DEFAULT_LANGUAGE
    view: dict = {
        "session_id": session_id,
        "action": result.action.value,
        "language": language.value,
        "dir": "rtl" if language in RTL_LANGUAGES else "ltr",
        "question": None,
        "result": None,
    }

    if result.action == Action.ASK_QUESTION:
        key = result.question.key
        view["question"] = {
            "key": key,
            "text": get_text(texts, key, language),
            "kind": "open" if key in (OPEN_QUESTION_KEY, OPEN_AGAIN_KEY) else "yes_no",
        }

    if result.action == Action.SHOW_RESULT:
        explanation = build_explanation(result.decision, language, texts, pipeline.lookup)
        view["result"] = {
            "level": explanation.level.value,
            "level_label": explanation.level_label,
            "title": explanation.title,
            "sections": [
                {"heading": s.heading, "lines": list(s.lines), "numbered": s.numbered, "quoted": s.quoted}
                for s in explanation.sections
            ],
            "disclaimer": explanation.disclaimer,
            "call": EMERGENCY_CALL if explanation.level == Level.EMERGENCY else None,
        }

    if debug:
        decision = result.decision
        pending = result.state.pending_question
        view["debug"] = {
            "level": decision.level.value if decision.level else None,
            "final": decision.final,
            "reason": decision.reason.value,
            "rules": sorted(m.rule.id for m in decision.matches),
            "facts": {name.value: fact.status.value for name, fact in effective_facts(result.state).items()},
            "asked": list(result.state.asked_questions),
            "pending": pending.question_id if pending else None,
            "issues": [issue.kind.value for issue in result.issues],
        }
    return view


# --------------------------------------------------------------------------
# The app
# --------------------------------------------------------------------------

def create_app(
    pipeline: Pipeline,
    texts: Texts,
    ui_strings: Mapping[str, Mapping[str, str]],
    *,
    llm_name: str = "demo",
    debug: bool = False,
    store: SessionStore | None = None,
) -> FastAPI:
    store = store or SessionStore()
    app = FastAPI(title="AI Health Helper", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def respond(result: TurnResult, session_id: str | None, lang, hint) -> JSONResponse:
        if result.action == Action.SHOW_RESULT:
            if session_id:
                store.delete(session_id)                      # the conversation is over: forget it
            session_id = None
        else:
            try:
                session_id = store.save(session_id, result.state)
            except SessionFullError:
                raise HTTPException(status_code=503, detail="busy")
        return JSONResponse(build_view(result, session_id, pipeline, texts, lang, hint, debug))

    @app.get("/api/health")
    def health():
        return {"status": "ok", "llm": llm_name}

    @app.get("/api/ui")
    def ui(lang: Language = Query(...)):
        return {
            "lang": lang.value,
            "dir": "rtl" if lang in RTL_LANGUAGES else "ltr",
            "llm": llm_name,
            "strings": dict(ui_strings[lang.value]),
        }

    @app.post("/api/message")
    def post_message(body: MessageIn):
        if body.session_id is None:
            state = CaseState()
        else:
            state = store.get(body.session_id)
            if state is None:
                raise HTTPException(status_code=404, detail="session_expired")
        result = handle_message(pipeline, state, body.message)
        return respond(result, body.session_id, body.lang, body.hint)

    @app.post("/api/intake")
    def post_intake(body: IntakeIn):
        state = store.get(body.session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="session_expired")
        if not intake_needed(state, emergency=False):
            raise HTTPException(status_code=409, detail="intake_not_needed")
        answers = IntakeAnswers.model_validate(body.model_dump(exclude={"session_id", "lang", "hint"}))
        result = handle_intake(pipeline, state, answers)
        return respond(result, body.session_id, body.lang, body.hint)

    @app.delete("/api/session/{session_id}", status_code=204)
    def delete_session(session_id: str):
        store.delete(session_id)
        return Response(status_code=204)
    @app.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    #app.state.store = store                                     # for tests
    return app


def create_default_app(environ: Mapping[str, str] | None = None, client=None) -> FastAPI:
    """The app configured from environment variables.

        TRIAGE_LLM          demo (default) or groq
        GROQ_API_KEY        needed with groq (read by llm_extractor, never written anywhere)
        GROQ_MODEL          default openai/gpt-oss-20b
        GROQ_MODE           strict (default), best_effort or json_object
        TRIAGE_DEBUG        1 adds a "debug" part to every answer (development only)
        TRIAGE_SESSION_TTL  seconds of silence before a conversation is forgotten (default 1800)

    Raises RuntimeError at startup if groq is chosen without a usable key.
    """
    env = os.environ if environ is None else environ
    llm = env.get("TRIAGE_LLM", "groq").strip().lower()
    if llm not in ("groq"):
        raise RuntimeError(f"TRIAGE_LLM must be 'groq', not {llm!r}")
    extractor = build_extractor(llm, env.get("GROQ_MODEL", DEFAULT_MODEL), env.get("GROQ_MODE", "strict"), client)
    return create_app(
        load_pipeline(extractor),
        load_texts(),
        load_ui_strings(),
        llm_name=llm,
        debug=env.get("TRIAGE_DEBUG") == "1",
        store=SessionStore(ttl=float(env.get("TRIAGE_SESSION_TTL", SESSION_TTL_SECONDS))),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_default_app(), host=os.environ.get("HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", "8000")))
