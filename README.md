# Neuro-Symbolic Clinical Triage Assistant

A safety-first, multilingual clinical triage prototype combining **structured LLM fact extraction** (via Groq) with a **deterministic Python rule engine** and **verbatim evidence grounding**.

> **Medical Disclaimer:** This software is an engineering prototype for educational and portfolio demonstration purposes. It is **not** a certified medical device and does not provide medical diagnoses or replace professional clinical judgment. In a life-threatening emergency, call local emergency services immediately (e.g., **190** in Tunisia).

---

## Key Highlights

- **Neuro-Symbolic Architecture:** Separates natural language understanding from clinical decision-making. An LLM parses unstructured patient text into typed observations, while a deterministic, auditable rule engine computes urgency levels (`EMERGENCY`, `HIGH`, `LOW`).
- **Defense-in-Depth Safety Guardrails:**
  - **Strict JSON Schema Enforcement:** Constrains LLM output to closed symptom vocabularies and valid enum values.
  - **Verbatim Quote Grounding (`verify.py`):** Every extracted symptom must be anchored to an exact substring (or accent/punctuation-normalized span) of the patient's message; ungrounded facts are rejected as hallucinations.
  - **Deterministic Short-Answer Parser (`answers.py`):** Bypasses the LLM entirely for direct yes/no/unsure replies to follow-up questions across all supported languages, eliminating negation-flip risks.
  - **Fail-Safe Degradation:** API timeouts, malformed responses, or insufficient information never degrade silently to `LOW`—ambiguous or stalled sessions safely escalate to `HIGH` (`insufficient_information`).
- **Multilingual & RTL Native:** Supports **English (`en`)**, **French (`fr`)**, **Modern Standard Arabic (`ar`)**, and **Tunisian Darija (`darija`, Arabic & Latin/Arabizi script)** with automatic right-to-left (`dir="rtl"`) UI adaptation.
- **Privacy by Design:**
  - Data minimization: patient age, sex, chronic conditions, and prior facts never leave the local runtime—only the current utterance and active question target are sent to the LLM.
  - Ephemeral memory: web sessions reside strictly in memory with sliding TTL expiration and are purged immediately once a triage result is displayed.

---

## Architecture Overview

```text
Patient Message (EN / FR / AR / Darija)
        │
        ▼
┌───────────────────────────┐
│  1. Short-Answer Bypass   │ ──► Exact match on pending yes/no question? Apply directly.
└─────────────┬─────────────┘
              │ (free-text)
              ▼
┌───────────────────────────┐
│  2. Groq LLM Extractor    │ ──► Strict JSON Schema (`openai/gpt-oss-20b`, temp=0.0)
└─────────────┬─────────────┘     Emits untrusted raw dict (`facts`, `language`, `reporter`)
              │
              ▼
┌───────────────────────────┐
│  3. Verification Layer    │ ──► Verbatim quote grounding, enum validation, duration bucketing
└─────────────┬─────────────┘     Single automatic retry if a fact is dropped
              │
              ▼
┌───────────────────────────┐
│  4. Deterministic Engine  │ ──► Intake check -> Red-flag rule matching -> Checklist follow-ups
└─────────────┬─────────────┘     Computes final Level (`EMERGENCY` | `HIGH` | `LOW`)
              │
              ▼
┌───────────────────────────┐
│  5. Explanation Builder   │ ──► Localized explanation quoting the patient's own words
└───────────────────────────┘
```
```text
pipline /role
├── data/
│   ├── rules.json            # Deterministic clinical red-flag and urgency rules
│   ├── checklists.json       # Follow-up question trees per presenting complaint
│   ├── text.json             # Localized questions, explanations, and disclaimers (EN/FR/AR/Darija)
│   ├── short_answers.json    # Multilingual yes/no/unsure lexicon
│   ├── ui_strings.json       # Web interface labels and RTL strings
│   └── eval_cases.json       # Labeled multi-language evaluation & adversarial test cases
├── src/
│   ├── schema.py             # Pydantic v2 models, closed clinical vocabularies, and CaseState
│   ├── llm_extractor.py      # Groq API client, strict JSON schema builder, and prompt boundary
│   ├── verify.py             # Quote grounding, normalization, duration bucketing, and fault isolation
│   ├── answers.py            # Deterministic multilingual short-answer parser
│   ├── intake.py             # Demographic & chronic-condition intake validation
│   ├── rules.py              # Clinical rule loader and schema validator
│   ├── checklists.py         # Follow-up checklist loader
│   ├── matcher.py            # Rule evaluation against effective patient facts
│   ├── effective_facts.py    # Fact resolution (handles updates, negations, and temporal precedence)
│   ├── questions.py          # Next-question selector (checklist follow-ups & open clarification)
│   ├── decision.py           # Triage level state machine (`EMERGENCY` / `HIGH` / `LOW`)
│   ├── pipeline.py           # Stateless turn orchestrator (`handle_message`, `handle_intake`)
│   ├── explain.py            # Auditable, quote-backed explanation generator
│   ├── evaluate.py           # Automated safety & accuracy benchmark runner
│   ├── cli.py                # Interactive terminal interface
│   ├── webapp.py             # Hardened FastAPI web server with in-memory session store
│   └── web/                  # Static frontend (`index.html`, `app.js`, `style.css`)
└── tests/                    # 1,020+ unit, integration, guardrail, and adversarial tests
```
## Prerequisites
Python 3.11+

A Groq API key

## Installation
git clone <[text](https://github.com/souhahamami-ship-it/AI_cares.git)>
cd health_cure/triage
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install groq fastapi uvicorn pydantic pytest

## Configuration  # Windows (PowerShell)
$env:GROQ_API_KEY="gsk_your_api_key_here""

## Usage

python src/webapp.py

Open http://127.0.0.1:8000 in your browser.

![alt text](image.png)
