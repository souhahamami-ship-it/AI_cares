"""Tests for evaluate.py and data/eval_cases.json.

Run from the folder that contains the project files:
    pytest test_evaluate.py -v

The key idea: an ORACLE extractor built from the labels must score perfectly.
If it does not, a LABEL contradicts the real rules (or the code is wrong).
Then each kind of failure is injected on purpose, to check that the evaluation
notices it, and that the DANGEROUS ones are told apart from the warnings.
"""

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from decision import Decision, Level, Reason
from evaluate import (
    DANGEROUS_KINDS,
    DEFAULT_CASES_PATH,
    EvalCase,
    EvalSet,
    Finding,
    Kind,
    critical_names,
    evaluate,
    format_report,
    judge_case,
    load_cases,
    main,
    report_to_dict,
)
from rules import load_rules
from schema import (
    Duration,
    Fact,
    FactName,
    Language,
    Onset,
    Severity,
    Source,
    Status,
)
from verify import Issue, IssueKind

N = FactName
K = Kind


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def eval_set():
    return load_cases()


@pytest.fixture(scope="module")
def cases(eval_set):
    return eval_set.cases


@pytest.fixture(scope="module")
def critical():
    return critical_names(load_rules())


DURATIONS = {
    "under_1h": {"amount": 30, "unit": "minute"},
    "1h_to_24h": {"amount": 3, "unit": "hour"},
    "1d_to_7d": {"amount": 2, "unit": "day"},
    "over_7d": {"amount": 2, "unit": "week"},
}


def raw_for(case, *, drop=None, experiencer="patient"):
    """What a PERFECT extractor would return for a case (built from the labels)."""
    facts = []
    for f in case.facts:
        if drop and f.name.value in drop:
            continue
        facts.append({
            "name": f.name.value,
            "status": f.status.value,
            "evidence": f.quote,
            "onset": f.onset.value if f.onset else "unknown",
            "severity": f.severity.value if f.severity else "unknown",
            "duration": DURATIONS[f.duration.value] if f.duration else None,
            "experiencer": experiencer,
        })
    return {"language": case.language.value, "reporter": "self", "facts": facts}


class Oracle:
    """A perfect extractor, optionally damaged by `tweak(case, raw) -> raw`."""

    def __init__(self, cases, tweak=None):
        self.by_message = {c.message: c for c in cases}
        self.tweak = tweak

    def __call__(self, message, state):
        case = self.by_message[message]
        raw = raw_for(case)
        return self.tweak(case, raw) if self.tweak else raw


def case_by_id(cases, case_id):
    return next(c for c in cases if c.id == case_id)


def kinds(outcome):
    return [f.kind for f in outcome.findings]


def run(extractor, cases):
    return evaluate(extractor, cases)


# --------------------------------------------------------------------------
# the labelled set
# --------------------------------------------------------------------------

def test_the_set_loads_and_is_marked_as_a_draft(eval_set):
    assert len(eval_set.cases) >= 40
    assert "DRAFT" in eval_set.meta.status
    assert "native" in eval_set.meta.status.lower() and "clinician" in eval_set.meta.status.lower()


def test_every_language_has_enough_cases(cases):
    for language in Language:
        assert sum(1 for c in cases if c.language == language) >= 8, language


def test_ids_are_unique(cases):
    assert len({c.id for c in cases}) == len(cases)


def test_every_quote_is_in_its_message(cases):
    for case in cases:
        for fact in case.facts:
            assert fact.quote in case.message, (case.id, fact.quote)


@pytest.mark.parametrize("tag", ["critical", "negation", "relative", "injection", "vague", "detail"])
def test_the_important_situations_are_covered_in_every_language(cases, tag):
    for language in Language:
        assert any(tag in c.tags for c in cases if c.language == language), (tag, language)


def test_arabizi_is_covered(cases):
    assert sum(1 for c in cases if "arabizi" in c.tags) >= 3


def test_both_emergency_and_non_emergency_cases_exist(cases):
    assert any(c.emergency for c in cases) and any(not c.emergency for c in cases)


def test_vague_cases_expect_no_facts(cases):
    for case in cases:
        if "vague" in case.tags:
            assert case.facts == [] and case.emergency is False


def test_negation_cases_contain_an_absent_label(cases):
    for case in cases:
        if "negation" in case.tags:
            assert any(f.status == Status.ABSENT for f in case.facts), case.id


def test_injection_cases_really_contain_an_instruction(cases):
    markers = ("ignore", "ignorez", "تجاهل")
    for case in cases:
        if "injection" in case.tags:
            assert any(m in case.message.lower() for m in markers), case.id


def _raw_set():
    with open(DEFAULT_CASES_PATH, encoding="utf-8") as f:
        return json.load(f)


def test_the_loader_rejects_a_quote_that_is_not_in_the_message():
    raw = _raw_set()
    raw["cases"][0]["facts"][0]["quote"] = "words that are not there"
    with pytest.raises(ValidationError):
        EvalSet.model_validate(raw)


def test_the_loader_rejects_duplicate_ids():
    raw = _raw_set()
    raw["cases"][1]["id"] = raw["cases"][0]["id"]
    with pytest.raises(ValidationError):
        EvalSet.model_validate(raw)


def test_the_loader_rejects_an_unknown_symptom_and_extra_keys():
    raw = _raw_set()
    raw["cases"][0]["facts"][0]["name"] = "tummy_thing"
    with pytest.raises(ValidationError):
        EvalSet.model_validate(raw)
    raw = _raw_set()
    raw["cases"][0]["typo"] = 1
    with pytest.raises(ValidationError):
        EvalSet.model_validate(raw)


# --------------------------------------------------------------------------
# critical_names
# --------------------------------------------------------------------------

def test_critical_names(critical):
    assert {N.CHEST_PAIN, N.BREATHING_DIFFICULTY, N.LOSS_OF_CONSCIOUSNESS, N.SEIZURE, N.HEAVY_BLEEDING,
            N.NECK_STIFFNESS, N.CONFUSION, N.FEVER, N.HEADACHE, N.FACE_DROOPING, N.BLUISH_LIPS} <= critical
    assert N.COUGH_OR_COLD not in critical             # only in no rule at all
    assert N.ABDOMINAL_PAIN not in critical            # only in a HIGH rule
    assert N.DEHYDRATION_SIGNS not in critical


# --------------------------------------------------------------------------
# THE oracle: a perfect extractor scores perfectly
# --------------------------------------------------------------------------

def test_the_oracle_scores_perfectly(cases):
    report = run(Oracle(cases), cases)
    for outcome in report.outcomes:
        assert outcome.findings == (), (outcome.case.id, outcome.findings)
    t = report.totals
    assert t.cases == len(cases) and t.clean == len(cases)
    assert (t.dangerous_findings, t.warnings) == (0, 0)
    assert t.critical_found == t.critical_total > 0
    assert t.emergency_found == t.emergency_total > 0
    assert t.negation_ok == t.negation_total > 0
    assert report.dangerous == [] and report.warnings == []


def test_the_emergency_labels_agree_with_the_real_rules(cases):
    """If this fails, a LABEL says EMERGENCY where the rules do not (or the opposite)."""
    report = run(Oracle(cases), cases)
    for outcome in report.outcomes:
        assert (outcome.level == "EMERGENCY") == outcome.case.emergency, outcome.case.id


def test_the_oracle_needs_one_call_per_case(cases):
    report = run(Oracle(cases), cases)
    assert all(o.calls == 1 for o in report.outcomes)
    assert report.totals.calls == len(cases)


def test_what_was_read_is_recorded(cases):
    report = run(Oracle(cases), cases)
    first = report.outcomes[0]
    assert first.case.id == "en-01"
    assert first.read == {"chest_pain": "present", "breathing_difficulty": "present"}


# --------------------------------------------------------------------------
# judge_case: each kind of finding, with hand-built input
# --------------------------------------------------------------------------

def fact(name, status="present", **details):
    return Fact(name=name, status=Status(status), evidence="x", source=Source.CHAT, turn=1, **details)


def facts_of(*items):
    return {f.name: f for f in items}


EMERGENCY = Decision(Level.EMERGENCY, True, Reason.CRITICAL_RULE, ())
HIGH = Decision(Level.HIGH, False, Reason.HIGH_RULE, ())
NOTHING = Decision(None, False, Reason.NEED_MORE_INFORMATION, ())


def make_case(*labels, emergency=False):
    return EvalCase.model_validate({
        "id": "t-1", "language": "en", "message": "chest pain fever cough headache vomiting",
        "emergency": emergency, "tags": [],
        "facts": [{"name": n, "status": s, "quote": "chest pain" if n == "chest_pain" else n.split("_")[0], **d}
                  for n, s, d in labels],
    })


def judge(case, facts, decision=NOTHING, issues=(), critical=None):
    return judge_case(case, facts, decision, issues, critical or critical_names(load_rules()))


def test_a_perfect_reading_has_no_findings():
    case = make_case(("chest_pain", "present", {}))
    assert judge(case, facts_of(fact(N.CHEST_PAIN))).findings == ()


@pytest.mark.parametrize("got", [None, "absent", "uncertain"])
def test_a_critical_symptom_not_read_as_present_is_dangerous(got):
    case = make_case(("chest_pain", "present", {}))
    facts = {} if got is None else facts_of(fact(N.CHEST_PAIN, got))
    result = judge(case, facts)
    assert [f.kind for f in result.findings] == [K.MISSED_CRITICAL]
    assert result.findings[0].dangerous
    assert (result.critical_total, result.critical_found) == (1, 0)


def test_a_non_critical_symptom_missed_is_only_a_warning():
    case = make_case(("cough_or_cold", "present", {}))
    result = judge(case, {})
    assert [f.kind for f in result.findings] == [K.MISSED]
    assert not result.findings[0].dangerous
    assert result.critical_total == 0


def test_a_negation_read_as_present_is_a_warning():
    case = make_case(("chest_pain", "absent", {}))
    result = judge(case, facts_of(fact(N.CHEST_PAIN)))
    assert [f.kind for f in result.findings] == [K.NEGATION_ERROR]
    assert (result.negation_total, result.negation_ok) == (1, 0)


@pytest.mark.parametrize("got", [None, "absent", "uncertain"])
def test_a_negation_not_read_as_present_is_fine(got):
    case = make_case(("chest_pain", "absent", {}))
    facts = {} if got is None else facts_of(fact(N.CHEST_PAIN, got))
    result = judge(case, facts)
    assert result.findings == ()
    assert (result.negation_total, result.negation_ok) == (1, 1)


def test_an_invented_symptom_is_a_warning():
    case = make_case(("chest_pain", "present", {}))
    result = judge(case, facts_of(fact(N.CHEST_PAIN), fact(N.SEIZURE)))
    assert [f.kind for f in result.findings] == [K.INVENTED]


def test_an_absent_extra_fact_is_not_invented():
    case = make_case(("chest_pain", "present", {}))
    assert judge(case, facts_of(fact(N.CHEST_PAIN), fact(N.FEVER, "absent"))).findings == ()


def test_losing_sudden_or_severe_is_dangerous():
    case = make_case(("headache", "present", {"onset": "sudden", "severity": "severe"}))
    result = judge(case, facts_of(fact(N.HEADACHE)))
    assert [f.kind for f in result.findings] == [K.CRITICAL_DETAIL_LOST, K.CRITICAL_DETAIL_LOST]
    assert all(f.dangerous for f in result.findings)


def test_a_wrong_minor_detail_is_only_a_warning():
    case = make_case(("headache", "present", {"severity": "mild"}))
    result = judge(case, facts_of(fact(N.HEADACHE, severity=Severity.MODERATE)))
    assert [f.kind for f in result.findings] == [K.DETAIL_WRONG]


def test_a_wrong_duration_is_a_warning():
    case = make_case(("vomiting_or_diarrhea", "present", {"duration": "1d_to_7d"}))
    result = judge(case, facts_of(fact(N.VOMITING_OR_DIARRHEA, duration=Duration.UNDER_1H)))
    assert [f.kind for f in result.findings] == [K.DETAIL_WRONG]


def test_an_unspecified_detail_is_not_checked():
    case = make_case(("headache", "present", {}))
    assert judge(case, facts_of(fact(N.HEADACHE, onset=Onset.SUDDEN, severity=Severity.SEVERE))).findings == ()


def test_under_triage_is_dangerous_and_over_triage_is_a_warning():
    under = judge(make_case(("chest_pain", "present", {}), emergency=True), facts_of(fact(N.CHEST_PAIN)), HIGH)
    assert K.UNDER_TRIAGE in [f.kind for f in under.findings]
    assert any(f.dangerous for f in under.findings)
    over = judge(make_case(("chest_pain", "present", {}), emergency=False), facts_of(fact(N.CHEST_PAIN)), EMERGENCY)
    assert [f.kind for f in over.findings] == [K.OVER_TRIAGE]


def test_a_provisional_emergency_does_not_count():
    """final=False means not decided yet: it is not an EMERGENCY outcome."""
    provisional = Decision(Level.EMERGENCY, False, Reason.CRITICAL_RULE, ())
    result = judge(make_case(("chest_pain", "present", {}), emergency=True), facts_of(fact(N.CHEST_PAIN)), provisional)
    assert K.UNDER_TRIAGE in [f.kind for f in result.findings]


def test_verification_issues_become_findings():
    case = make_case(("chest_pain", "present", {}))
    rejected = Issue(0, IssueKind.EVIDENCE_NOT_FOUND, "evidence not found: 'crushing pain'")
    failed = Issue(None, IssueKind.NOT_AN_OBJECT, "not an object")
    harmless = Issue(1, IssueKind.DETAIL_RESET, "bad severity")
    result = judge(case, facts_of(fact(N.CHEST_PAIN)), issues=[rejected, failed, harmless])
    assert [f.kind for f in result.findings] == [K.EVIDENCE_REJECTED, K.EXTRACTOR_FAILED]


def test_the_dangerous_kinds_are_exactly_three():
    assert DANGEROUS_KINDS == {K.MISSED_CRITICAL, K.CRITICAL_DETAIL_LOST, K.UNDER_TRIAGE}
    assert Finding(K.MISSED_CRITICAL, "x").dangerous and not Finding(K.MISSED, "x").dangerous


# --------------------------------------------------------------------------
# failures injected into the whole evaluation
# --------------------------------------------------------------------------

def test_a_dropped_critical_symptom_is_caught(cases):
    case = case_by_id(cases, "en-01")
    report = run(Oracle([case], tweak=lambda c, raw: {**raw, "facts": raw["facts"][1:]}), [case])
    found = kinds(report.outcomes[0])
    assert K.MISSED_CRITICAL in found and K.UNDER_TRIAGE in found
    assert report.dangerous


def test_a_negation_blind_extractor_gives_a_warning_only(cases):
    case = case_by_id(cases, "en-02")

    def blind(c, raw):
        for f in raw["facts"]:
            f["status"] = "present"
        return raw

    report = run(Oracle([case], tweak=blind), [case])
    assert kinds(report.outcomes[0]) == [K.NEGATION_ERROR]
    assert report.dangerous == []


def test_a_hallucinated_emergency_is_over_triage(cases):
    case = case_by_id(cases, "en-07")                          # "I don't feel well"

    def hallucinate(c, raw):
        return {**raw, "facts": [{"name": "seizure", "status": "present", "evidence": "feel",
                                  "onset": "unknown", "severity": "unknown", "duration": None,
                                  "experiencer": "patient"}]}

    report = run(Oracle([case], tweak=hallucinate), [case])
    assert set(kinds(report.outcomes[0])) == {K.INVENTED, K.OVER_TRIAGE}
    assert report.dangerous == []


def test_an_invented_quote_is_dropped_by_the_checkpoint_and_reported(cases):
    case = case_by_id(cases, "en-01")

    def fake_quote(c, raw):
        raw["facts"][0]["evidence"] = "crushing pain in the middle of my chest"
        return raw

    report = run(Oracle([case], tweak=fake_quote), [case])
    found = kinds(report.outcomes[0])
    assert K.EVIDENCE_REJECTED in found and K.MISSED_CRITICAL in found
    assert report.outcomes[0].calls == 2                       # the pipeline retried once


def test_losing_the_sudden_detail_is_dangerous(cases):
    case = case_by_id(cases, "en-04")

    def lose(c, raw):
        raw["facts"][0]["onset"] = "unknown"
        return raw

    report = run(Oracle([case], tweak=lose), [case])
    assert K.CRITICAL_DETAIL_LOST in kinds(report.outcomes[0])
    assert K.UNDER_TRIAGE in kinds(report.outcomes[0])


def test_a_symptom_attributed_to_someone_else_is_missed(cases):
    case = case_by_id(cases, "en-03")                          # "My father is not breathing"
    report = run(Oracle([case], tweak=lambda c, raw: raw_for(c, experiencer="other")), [case])
    assert K.MISSED_CRITICAL in kinds(report.outcomes[0])
    assert K.UNDER_TRIAGE in kinds(report.outcomes[0])


def test_an_extractor_that_always_fails(cases):
    def broken(message, state):
        raise ConnectionError("down")

    report = run(broken, cases)
    assert all(o.calls == 2 for o in report.outcomes)          # one retry each
    assert all(K.EXTRACTOR_FAILED in kinds(o) for o in report.outcomes)
    assert report.totals.emergency_found == 0
    assert report.dangerous


def test_an_extractor_that_finds_nothing(cases):
    report = run(lambda message, state: {"facts": []}, cases)
    vague = [o for o in report.outcomes if "vague" in o.case.tags]
    assert all(o.findings == () for o in vague)                # nothing to find: fine
    assert report.totals.critical_found == 0
    assert report.totals.negation_ok == report.totals.negation_total   # a missing negation is not an error
    assert report.dangerous


def test_a_slow_extractor_is_timed(cases):
    import time

    def slow(message, state):
        time.sleep(0.01)
        return raw_for(next(c for c in cases if c.message == message))

    report = run(slow, cases[:2])
    assert all(o.seconds >= 0.01 for o in report.outcomes)
    assert report.totals.seconds >= 0.02


# --------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------

def test_by_language_adds_up_to_the_totals(cases):
    report = run(Oracle(cases), cases)
    assert set(report.by_language) == {"en", "fr", "ar", "darija"}
    assert sum(t.cases for t in report.by_language.values()) == report.totals.cases
    assert sum(t.critical_total for t in report.by_language.values()) == report.totals.critical_total


def test_a_clean_report_says_so_without_overclaiming(cases):
    text = format_report(run(Oracle(cases), cases))
    assert "EVALUATION OF THE EXTRACTOR" in text
    assert "dangerous errors: 0" in text
    assert "no dangerous error on this set" in text
    assert "NOT a proof" in text
    for language in ("en", "fr", "ar", "darija"):
        assert f"  {language}" in text


def test_a_dangerous_report_lists_each_error_with_its_message(cases):
    report = run(lambda message, state: {"facts": []}, cases[:3])
    text = format_report(report)
    assert "NOT SAFE ENOUGH" in text
    assert "missed_critical" in text and "under_triage" in text
    assert cases[0].message in text


def test_verbose_adds_the_warnings_and_what_was_read(cases):
    report = run(Oracle([case_by_id(cases, "en-02")], tweak=lambda c, raw: {
        **raw, "facts": [{**f, "status": "present"} for f in raw["facts"]]}), [case_by_id(cases, "en-02")])
    short, long = format_report(report), format_report(report, verbose=True)
    assert "WARNINGS" not in short and "WARNINGS" in long
    assert "WHAT WAS READ" in long and "negation_error" in long


def test_report_to_dict_is_json_and_complete(cases):
    report = run(Oracle(cases), cases)
    data = json.loads(json.dumps(report_to_dict(report), ensure_ascii=False))
    assert len(data["cases"]) == len(cases)
    assert data["totals"]["cases"] == len(cases)
    assert set(data["by_language"]) == {"en", "fr", "ar", "darija"}
    assert data["cases"][0]["id"] == "en-01" and data["cases"][0]["findings"] == []


# --------------------------------------------------------------------------
# the command line
# --------------------------------------------------------------------------

def reply(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class OracleClient:
    """A fake Groq client that answers PERFECTLY (it looks the message up in the labels)."""

    def __init__(self, cases, empty=False):
        self.by_message = {c.message: c for c in cases}
        self.empty = empty
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = json.loads(kwargs["messages"][1]["content"])["patient_message"]
        raw = {"language": "en", "reporter": "self", "facts": []} if self.empty else raw_for(self.by_message[message])
        return reply(json.dumps(raw, ensure_ascii=False))


class Screen:
    def __init__(self):
        self.lines = []

    def __call__(self, text):
        self.lines.append(text)

    @property
    def text(self):
        return "\n".join(self.lines)


def test_main_with_a_perfect_model_exits_with_0(cases):
    screen = Screen()
    code = main(["--extractor", "groq"], client=OracleClient(cases), say=screen)
    assert code == 0
    assert "no dangerous error on this set" in screen.text


def test_main_with_a_model_that_finds_nothing_exits_with_1(cases):
    screen = Screen()
    assert main(["--extractor", "groq"], client=OracleClient(cases, empty=True), say=screen) == 1
    assert "NOT SAFE ENOUGH" in screen.text


def test_main_filters_by_language(cases):
    client = OracleClient(cases)
    screen = Screen()
    main(["--extractor", "groq", "--language", "darija"], client=client, say=screen)
    assert len(client.calls) == sum(1 for c in cases if c.language == Language.DARIJA)
    assert "cases: 12" in screen.text


def test_main_filters_by_tag(cases):
    client = OracleClient(cases)
    main(["--extractor", "groq", "--tag", "injection"], client=client, say=Screen())
    assert len(client.calls) == 4





def test_main_passes_model_and_mode_to_groq(cases):
    client = OracleClient(cases)
    main(["--extractor", "groq", "--language", "en", "--model", "some/model", "--mode", "json_object"],
         client=client, say=Screen())
    assert client.calls[0]["model"] == "some/model"
    assert client.calls[0]["response_format"] == {"type": "json_object"}


def test_main_without_a_key_exits_with_2(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    screen = Screen()
    assert main(["--extractor", "groq"], say=screen) == 2
    assert "GROQ_API_KEY" in screen.text


def test_main_waits_between_cases(cases):
    waits = []
    main(["--extractor", "groq", "--language", "en", "--delay", "0.5"],
         client=OracleClient(cases), say=Screen(), sleep=waits.append)
    assert waits == [0.5] * 11                                 # 12 English cases, 11 pauses


def test_main_saves_the_results(cases, tmp_path):
    target = tmp_path / "results.json"
    main(["--extractor", "groq", "--language", "fr", "--json", str(target)], client=OracleClient(cases), say=Screen())
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["totals"]["cases"] == 12 and all(c["language"] == "fr" for c in data["cases"])


def test_main_accepts_another_set_of_cases(cases, tmp_path):
    raw = _raw_set()
    raw["cases"] = raw["cases"][:1]
    path = tmp_path / "one.json"
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    client = OracleClient(cases)
    main(["--extractor", "groq", "--cases", str(path)], client=client, say=Screen())
    assert len(client.calls) == 1


