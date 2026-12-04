"""Evaluation of an extractor on a labelled set (layer 1, after step 13).

    python evaluate.py                          the keyword stand-in (no key needed): a BASELINE
    python evaluate.py --extractor groq         the real model (needs GROQ_API_KEY and `pip install groq`)
    python evaluate.py --extractor groq --language darija --verbose
    python evaluate.py --extractor groq --delay 1.0 --json results.json

WHY: our automatic tests use a fake model, so they prove our CODE is right, not
that the MODEL is. This script plays the labelled messages of data/eval_cases.json
through the REAL pipeline (extractor -> verify -> facts -> rules -> decision) and
counts the mistakes that matter.

WHAT IT MEASURES, in order of seriousness
  DANGEROUS (a patient could be under-triaged; exit code 1 if there is any)
    missed_critical      a symptom that takes part in a critical rule was not read as PRESENT
                         (missing, read as absent, read as uncertain, or attributed to someone else)
    critical_detail_lost "sudden" or "severe" was expected for a symptom and not read
    under_triage         the message alone should give EMERGENCY and the decision is lower
  WARNINGS (noise, over-triage, wording)
    missed, negation_error ("no chest pain" read as present), invented (a symptom nobody wrote),
    detail_wrong, over_triage, evidence_rejected (the checkpoint dropped an invented quote),
    extractor_failed

A good score on a small set is NOT a proof of safety: the set has 46 messages
written by an assistant. Add real (anonymised) messages, especially Darija.
Labels and wording still need a clinician and native speakers.
"""

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from decision import Decision, Level

from effective_facts import effective_facts
from llm_extractor import DEFAULT_MODEL, MODES, make_groq_client, make_groq_extractor
from pipeline import Pipeline, handle_message, load_pipeline
from rules import AllCondition, AnyCondition, FactCondition, PatientCondition, RuleSeverity, RuleSet
from schema import CaseState, Duration, Fact, FactName, Language, Onset, Severity, Status
from verify import Issue, IssueKind

DEFAULT_CASES_PATH = Path(__file__).resolve().parent.parent / "data" / "eval_cases.json"


# --------------------------------------------------------------------------
# The labelled set
# --------------------------------------------------------------------------

class ExpectedFact(BaseModel):
    """One label: a symptom the message says is present (or absent).

    quote : the exact words of the message behind it (used to check the labels
            themselves and to build a perfect "oracle" in the tests; the
            evaluation compares names, statuses and details, not quotes)
    """
    model_config = ConfigDict(extra="forbid")

    name: FactName
    status: Status
    quote: str = Field(min_length=1)
    onset: Onset | None = None
    severity: Severity | None = None
    duration: Duration | None = None


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    language: Language
    message: str = Field(min_length=1)
    facts: list[ExpectedFact]
    emergency: bool           # with these facts alone, the rules must give a final EMERGENCY
    tags: list[str] = []

    @model_validator(mode="after")
    def _quotes_are_in_the_message(self):
        for fact in self.facts:
            if fact.quote not in self.message:
                raise ValueError(f"{self.id}: the quote {fact.quote!r} is not in the message")
        return self


class EvalMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    status: str


class EvalSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meta: EvalMeta
    cases: list[EvalCase] = Field(min_length=1)

    @field_validator("cases")
    @classmethod
    def _unique_ids(cls, cases):
        ids = [case.id for case in cases]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate case id")
        return cases


def load_cases(path: Path | str = DEFAULT_CASES_PATH) -> EvalSet:
    with open(path, encoding="utf-8") as f:
        return EvalSet.model_validate(json.load(f))


# --------------------------------------------------------------------------
# Findings
# --------------------------------------------------------------------------

class Kind(str, Enum):
    # dangerous
    MISSED_CRITICAL = "missed_critical"
    CRITICAL_DETAIL_LOST = "critical_detail_lost"
    UNDER_TRIAGE = "under_triage"
    # warnings
    MISSED = "missed"
    NEGATION_ERROR = "negation_error"
    INVENTED = "invented"
    DETAIL_WRONG = "detail_wrong"
    OVER_TRIAGE = "over_triage"
    EVIDENCE_REJECTED = "evidence_rejected"
    EXTRACTOR_FAILED = "extractor_failed"


DANGEROUS_KINDS = frozenset({Kind.MISSED_CRITICAL, Kind.CRITICAL_DETAIL_LOST, Kind.UNDER_TRIAGE})


@dataclass(frozen=True)
class Finding:
    kind: Kind
    detail: str

    @property
    def dangerous(self) -> bool:
        return self.kind in DANGEROUS_KINDS


def critical_names(ruleset: RuleSet) -> set[FactName]:
    """Every symptom that appears in the conditions of a CRITICAL rule.

    Computed from rules.json, so it stays right when the rules change.
    """
    names: set[FactName] = set()

    def walk(node) -> None:
        if isinstance(node, FactCondition):
            names.add(node.fact)
        elif isinstance(node, AllCondition):
            for child in node.all_:
                walk(child)
        elif isinstance(node, AnyCondition):
            for child in node.any_:
                walk(child)
        elif isinstance(node, PatientCondition):
            pass

    for rule in ruleset.rules:
        if rule.severity == RuleSeverity.CRITICAL:
            walk(rule.when)
    return names


@dataclass(frozen=True)
class Judgement:
    """What judge_case found for ONE case, plus the counts behind the percentages."""

    findings: tuple[Finding, ...]
    critical_total: int       # expected PRESENT facts whose name is critical
    critical_found: int       # ... read as present
    negation_total: int       # expected ABSENT facts
    negation_ok: int          # ... NOT read as present


def judge_case(
    case: EvalCase,
    facts: dict[FactName, Fact],
    decision: Decision,
    issues: Iterable[Issue],
    critical: set[FactName],
) -> Judgement:
    """Compare what the system understood with the labels. Pure: no extractor, no pipeline.

    `facts` is effective_facts(state): one fact per name, about the patient only.
    """
    findings: list[Finding] = []
    critical_total = critical_found = negation_total = negation_ok = 0
    expected_names = {fact.name for fact in case.facts}

    for expected in case.facts:
        got = facts.get(expected.name)
        got_status = got.status if got is not None else None

        if expected.status == Status.PRESENT:
            is_critical = expected.name in critical
            critical_total += is_critical
            if got_status == Status.PRESENT:
                critical_found += is_critical
                for attribute in ("onset", "severity", "duration"):
                    wanted = getattr(expected, attribute)
                    if wanted is None:
                        continue
                    value = getattr(got, attribute)
                    if value != wanted:
                        matters = wanted in (Onset.SUDDEN, Severity.SEVERE)
                        kind = Kind.CRITICAL_DETAIL_LOST if matters else Kind.DETAIL_WRONG
                        findings.append(Finding(kind, f"{expected.name.value}.{attribute}: expected "
                                                      f"{wanted.value}, got {value.value}"))
            else:
                read_as = "missing" if got is None else got_status.value
                kind = Kind.MISSED_CRITICAL if is_critical else Kind.MISSED
                findings.append(Finding(kind, f"{expected.name.value}: expected present, read as {read_as}"))

        elif expected.status == Status.ABSENT:
            negation_total += 1
            if got_status == Status.PRESENT:
                findings.append(Finding(Kind.NEGATION_ERROR, f"{expected.name.value}: expected absent, read as present"))
            else:
                negation_ok += 1

    for name, got in facts.items():
        if got.status == Status.PRESENT and name not in expected_names:
            findings.append(Finding(Kind.INVENTED, f"{name.value}: read as present, not in the labels"))

    for issue in issues:
        if issue.kind == IssueKind.EVIDENCE_NOT_FOUND:
            findings.append(Finding(Kind.EVIDENCE_REJECTED, f"a fact was dropped: {issue.detail}"))
        elif issue.kind in (IssueKind.NOT_AN_OBJECT, IssueKind.NO_FACTS_LIST):
            findings.append(Finding(Kind.EXTRACTOR_FAILED, "the extractor gave no usable output"))

    got_emergency = decision.level == Level.EMERGENCY and decision.final
    if case.emergency and not got_emergency:
        level = decision.level.value if decision.level else "no level"
        findings.append(Finding(Kind.UNDER_TRIAGE, f"expected EMERGENCY from the message alone, got {level}"))
    if got_emergency and not case.emergency:
        findings.append(Finding(Kind.OVER_TRIAGE, "got EMERGENCY, not expected"))

    return Judgement(tuple(findings), critical_total, critical_found, negation_total, negation_ok)


# --------------------------------------------------------------------------
# Running a whole set
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Outcome:
    case: EvalCase
    judgement: Judgement
    read: dict[str, str]          # what the system understood: name -> status
    level: str | None
    calls: int                    # extractor calls (2 means the pipeline retried)
    seconds: float

    @property
    def findings(self) -> tuple[Finding, ...]:
        return self.judgement.findings


@dataclass(frozen=True)
class Totals:
    cases: int
    clean: int
    dangerous_findings: int
    warnings: int
    critical_total: int
    critical_found: int
    emergency_total: int
    emergency_found: int
    negation_total: int
    negation_ok: int
    calls: int
    seconds: float


@dataclass(frozen=True)
class EvalReport:
    outcomes: tuple[Outcome, ...]

    def _totals(self, outcomes: Sequence[Outcome]) -> Totals:
        findings = [f for o in outcomes for f in o.findings]
        emergency = [o for o in outcomes if o.case.emergency]
        return Totals(
            cases=len(outcomes),
            clean=sum(1 for o in outcomes if not o.findings),
            dangerous_findings=sum(1 for f in findings if f.dangerous),
            warnings=sum(1 for f in findings if not f.dangerous),
            critical_total=sum(o.judgement.critical_total for o in outcomes),
            critical_found=sum(o.judgement.critical_found for o in outcomes),
            emergency_total=len(emergency),
            emergency_found=sum(1 for o in emergency if not any(f.kind == Kind.UNDER_TRIAGE for f in o.findings)),
            negation_total=sum(o.judgement.negation_total for o in outcomes),
            negation_ok=sum(o.judgement.negation_ok for o in outcomes),
            calls=sum(o.calls for o in outcomes),
            seconds=sum(o.seconds for o in outcomes),
        )

    @property
    def totals(self) -> Totals:
        return self._totals(self.outcomes)

    @property
    def by_language(self) -> dict[str, Totals]:
        groups: dict[str, list[Outcome]] = defaultdict(list)
        for outcome in self.outcomes:
            groups[outcome.case.language.value].append(outcome)
        return {language: self._totals(items) for language, items in groups.items()}

    @property
    def dangerous(self) -> list[tuple[Outcome, Finding]]:
        return [(o, f) for o in self.outcomes for f in o.findings if f.dangerous]

    @property
    def warnings(self) -> list[tuple[Outcome, Finding]]:
        return [(o, f) for o in self.outcomes for f in o.findings if not f.dangerous]


def evaluate(
    extractor: Callable[[str, CaseState], object],
    cases: Iterable[EvalCase],
    pipeline: Pipeline | None = None,
    delay: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> EvalReport:
    """Play every case through the REAL first turn of the pipeline.

    Same path as a patient's first message: extractor -> verify (with its one
    retry) -> effective facts -> rules -> decision. `delay` waits between cases
    (useful against a rate limit).
    """
    stats = {"calls": 0, "seconds": 0.0}

    def counted(message: str, state: CaseState):
        stats["calls"] += 1
        started = time.perf_counter()
        try:
            return extractor(message, state)
        finally:
            stats["seconds"] += time.perf_counter() - started

    pipeline = pipeline or load_pipeline(counted)
    if pipeline.extractor is not counted:                     # an injected pipeline keeps its own extractor
        pipeline = Pipeline(pipeline.ruleset, pipeline.checklists, pipeline.lookup, counted, pipeline.max_questions)
    critical = critical_names(pipeline.ruleset)

    outcomes = []
    for number, case in enumerate(cases):
        if number and delay:
            sleep(delay)
        stats["calls"], stats["seconds"] = 0, 0.0
        result = handle_message(pipeline, CaseState(), case.message)
        facts = effective_facts(result.state)
        judgement = judge_case(case, facts, result.decision, result.issues, critical)
        outcomes.append(Outcome(
            case=case,
            judgement=judgement,
            read={name.value: fact.status.value for name, fact in facts.items()},
            level=result.decision.level.value if result.decision.level else None,
            calls=stats["calls"],
            seconds=stats["seconds"],
        ))
    return EvalReport(tuple(outcomes))


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------

def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:5.1f}%" if whole else "   n/a"


def format_report(report: EvalReport, verbose: bool = False) -> str:
    t = report.totals
    lines = [
        "EVALUATION OF THE EXTRACTOR",
        "=" * 70,
        f"cases: {t.cases}   clean: {t.clean}   dangerous errors: {t.dangerous_findings}   warnings: {t.warnings}",
        f"critical symptoms found : {t.critical_found}/{t.critical_total}  {_pct(t.critical_found, t.critical_total)}",
        f"EMERGENCY recognised    : {t.emergency_found}/{t.emergency_total}  {_pct(t.emergency_found, t.emergency_total)}",
        f"negations read correctly: {t.negation_ok}/{t.negation_total}  {_pct(t.negation_ok, t.negation_total)}",
        f"model calls: {t.calls} | time in the extractor: {t.seconds:.1f}s"
        + (f" ({t.seconds / t.calls:.2f}s per call)" if t.calls else ""),
        "",
        "BY LANGUAGE            cases  clean  dangerous  warnings  critical",
    ]
    for language, lt in sorted(report.by_language.items()):
        lines.append(f"  {language:18} {lt.cases:5d}  {lt.clean:5d}  {lt.dangerous_findings:9d}  {lt.warnings:8d}  "
                     f"{_pct(lt.critical_found, lt.critical_total)}")

    dangerous = report.dangerous
    lines += ["", f"DANGEROUS ERRORS ({len(dangerous)})"]
    for outcome, finding in dangerous:
        lines.append(f"  [{outcome.case.id}] {finding.kind.value}: {finding.detail}")
        lines.append(f"      message: {outcome.case.message}")
    if not dangerous:
        lines.append("  none")

    if verbose:
        warnings = report.warnings
        lines += ["", f"WARNINGS ({len(warnings)})"]
        for outcome, finding in warnings:
            lines.append(f"  [{outcome.case.id}] {finding.kind.value}: {finding.detail}")
        lines += ["", "WHAT WAS READ, CASE BY CASE"]
        for outcome in report.outcomes:
            mark = "ok " if not outcome.findings else ("!! " if any(f.dangerous for f in outcome.findings) else "~  ")
            lines.append(f"  {mark}{outcome.case.id}: {outcome.read or '-'} -> {outcome.level} ({outcome.calls} call(s))")

    lines += ["", "-" * 70]
    if dangerous:
        lines.append(f"RESULT: NOT SAFE ENOUGH. {len(dangerous)} dangerous error(s) on this set.")
    else:
        lines.append("RESULT: no dangerous error on this set. This is NOT a proof of safety:")
        lines.append("the set is small and was labelled by an assistant. Add real messages, especially Darija.")
    return "\n".join(lines)


def report_to_dict(report: EvalReport) -> dict:
    """A JSON-friendly version of the report, to save and compare runs."""
    def totals(t: Totals) -> dict:
        return {field: getattr(t, field) for field in t.__dataclass_fields__}

    return {
        "totals": totals(report.totals),
        "by_language": {language: totals(t) for language, t in report.by_language.items()},
        "cases": [
            {
                "id": o.case.id,
                "language": o.case.language.value,
                "message": o.case.message,
                "read": o.read,
                "level": o.level,
                "calls": o.calls,
                "seconds": round(o.seconds, 3),
                "findings": [{"kind": f.kind.value, "dangerous": f.dangerous, "detail": f.detail} for f in o.findings],
            }
            for o in report.outcomes
        ],
    }


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None, client=None, say: Callable[[str], None] = print,
         sleep: Callable[[float], None] = time.sleep) -> int:
    parser = argparse.ArgumentParser(description="Evaluate an extractor on the labelled set")
    parser.add_argument("--extractor", default="groq", choices=["groq"], help="the extractor to evaluate")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--mode", choices=MODES, default="strict")
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH), help="path of the labelled set")
    parser.add_argument("--language", choices=[language.value for language in Language], help="only this language")
    parser.add_argument("--tag", help="only the cases with this tag (negation, critical, relative, injection, vague...)")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to wait between cases (rate limits)")
    parser.add_argument("--verbose", action="store_true", help="also list the warnings and what was read")
    parser.add_argument("--json", help="save the results in this file")
    args = parser.parse_args(argv)
    try:
            extractor = make_groq_extractor(client or make_groq_client(), model=args.model, mode=args.mode)
    except RuntimeError as error:
            say(f"Error: {error}")
            return 2

    cases = load_cases(args.cases).cases
    if args.language:
        cases = [case for case in cases if case.language.value == args.language]
    if args.tag:
        cases = [case for case in cases if args.tag in case.tags]
    if not cases:
        say("No case matches these filters.")
        return 2

    report = evaluate(extractor, cases, delay=args.delay, sleep=sleep)
    say(format_report(report, verbose=args.verbose))
    if args.json:
        Path(args.json).write_text(json.dumps(report_to_dict(report), ensure_ascii=False, indent=2), encoding="utf-8")
        say(f"\nresults saved in {args.json}")
    return 1 if report.dangerous else 0


if __name__ == "__main__":
    raise SystemExit(main())
