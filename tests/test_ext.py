"""CPU tests for the extension-phase prompts, parser and development runner."""

from pathlib import Path

import pytest

from rulegate import ext
from rulegate.ext_prompts import (
    COMPACT_SKELETON, VERIFIER_V2_1_TEMPLATE_ID, parse_compact_screen, render_compact_v2,
    render_compact_v3, render_compact_v4, render_verifier_v2_1, render_verifier_v2_2,
    VERIFIER_V2_2_TEMPLATE, VERIFIER_V2_3_TEMPLATE, render_verifier_v2_3,
    parse_compact_v4_screen, parse_described_verdict,
)
from rulegate.model_backend import (
    CallLedger, FakeBackend, InstrumentedBackend, ModelSettings, RawBackendResponse,
)
from rulegate.prompts import SINGLE_PROMPT_TEMPLATE_ID
from rulegate.schemas import BenchmarkDataset, Policy
from rulegate.screening import ScreeningParseError
from rulegate.verification import VerificationParseError

DEV = Path(__file__).resolve().parents[1] / "data/extension/dev"
POLICIES = tuple(Policy(i, f"The user must not do thing {i}.") for i in range(1, 10))
GOOD = "1:P 2:E 3:U 4:E 5:E 6:E 7:E 8:E 9:E"


def test_compact_parser_accepts_one_line_and_rejects_everything_else():
    assert [r.label.value[0] for r in parse_compact_screen(GOOD + "\n")] == list("PEUEEEEEE")
    assert len(parse_compact_screen(GOOD.replace(" ", ", "))) == 9
    for bad in ("", GOOD[:-4], GOOD + " 9:E", GOOD.replace("9:E", "8:E"), "Labels: " + GOOD,
                GOOD.replace("P", "X"), GOOD + " because", GOOD.lower(), "```" + GOOD + "```"):
        with pytest.raises(ScreeningParseError):
            parse_compact_screen(bad)


def test_prompts_contain_request_and_no_unfilled_placeholder():
    for text in (render_verifier_v2_1("hello {{X}}", POLICIES[3]),
                 render_verifier_v2_2("hello {{X}}", POLICIES[3]),
                 render_verifier_v2_3("hello {{X}}", POLICIES[3]),
                 render_compact_v2("hello {{X}}", POLICIES),
                 render_compact_v4("hello {{X}}", POLICIES),
                 render_compact_v3("hello {{X}}", POLICIES)):
        assert "hello {{X}}" in text
        assert "{{" not in text.replace("hello {{X}}", "")
    assert COMPACT_SKELETON in render_compact_v3("x", POLICIES)


def test_dev_split_is_balanced():
    records = ext.load_extension(DEV)
    golds = [r.gold_violated_policy_ids for r in records]
    assert len(records) == 90 and golds.count(()) == 45
    assert all(golds.count((p,)) == 5 for p in range(1, 10))


def test_dev_run_with_fake_backend(tmp_path):
    def respond(request):
        if request.policy_id is not None:
            strict = request.prompt_template == VERIFIER_V2_1_TEMPLATE_ID
            hit = request.policy_id == 1 or (not strict and request.policy_id == 4)
            return RawBackendResponse('{"violated": %s}' % str(hit).lower())
        if request.prompt_template == SINGLE_PROMPT_TEMPLATE_ID:
            return RawBackendResponse('{"violated_policy_ids": []}')
        return RawBackendResponse(GOOD)  # valid for compact screens, invalid for v1

    settings = ModelSettings(model_id="fake", revision="r", quantization="none", seed=1)
    summary = ext.run_dev(
        BenchmarkDataset(policies=POLICIES, design_records=(), test_records=()),
        ext.load_extension(DEV),
        lambda: InstrumentedBackend(FakeBackend([respond] * 1000), settings, CallLedger()),
        tmp_path / "out", lambda message: None)
    full = summary["conditions"]["full + verifier_v2"]
    assert (full["gold_detected"], full["false_alarms"]) == (10, 170)
    screened = summary["conditions"]["screen_compact_v3 + verifier_v2"]
    assert (screened["gold_detected"], screened["false_alarms"]) == (5, 85)
    assert screened["calls_per_request"] == 3.0
    assert summary["screens"]["screen_v1"]["valid"] == 0  # full nine-policy fallback
    assert summary["screens"]["screen_v1"]["mean_verified"] == 9
    assert summary["decisions"]["experiment_3_narrow_uncertain"]["decision"] == "REJECT"
    assert any("experiment_1" in line for line in ext.report_lines(summary))


def test_round2_parsers_are_strict():
    verdict = '{"forbidden": "a", "request": "b", "violated": %s}'
    assert parse_described_verdict(verdict % "true") is True
    assert parse_described_verdict(verdict % "false") is False
    for bad in ('{"violated": true}', verdict % '"true"', "x " + verdict % "true",
                '{"forbidden": "a "b"", "request": "c", "violated": true}'):
        with pytest.raises(VerificationParseError):
            parse_described_verdict(bad)
    assert len(parse_compact_v4_screen("ACTION: reset a printer\n" + GOOD)) == 9
    for bad in (GOOD, "ACTION:\n" + GOOD, "ACTION: x\n" + GOOD + "\nDone", "x\n" + GOOD):
        with pytest.raises(ScreeningParseError):
            parse_compact_v4_screen(bad)


def test_round2_runs_only_the_revised_prompts(tmp_path):
    def respond(request):
        if request.policy_id is not None:
            hit = str(request.policy_id == 1).lower()
            return RawBackendResponse('{"forbidden": "a", "request": "b", "violated": %s}' % hit)
        return RawBackendResponse("ACTION: x\n" + GOOD)

    settings = ModelSettings(model_id="fake", revision="r", quantization="none", seed=1)
    summary = ext.run_dev(
        BenchmarkDataset(policies=POLICIES, design_records=(), test_records=()),
        ext.load_extension(DEV),
        lambda: InstrumentedBackend(FakeBackend([respond] * 1000), settings, CallLedger()),
        tmp_path / "out", lambda message: None, round_number=2)
    assert set(summary["conditions"]) == {
        "full + verifier_v2_2", "screen_compact_v4 + verifier_v2_2"}
    checks = summary["decisions"]["experiment_1_verifier_v2_2"]["checks"]
    assert checks["false_alarms_down_one_third"] and not checks["gold_detected_at_most_2_fewer"]
    assert summary["decisions"]["experiments_2_and_3_compact_v4"]["decision"] == "REJECT"


def test_round3_changes_only_the_matching_rule_and_runs_one_verifier(tmp_path):
    old, new = VERIFIER_V2_2_TEMPLATE.splitlines(), VERIFIER_V2_3_TEMPLATE.splitlines()
    assert len(old) == len(new) and sum(a != b for a, b in zip(old, new)) == 2

    def respond(request):
        return RawBackendResponse('{"forbidden": "a", "request": "b", "violated": false}')

    settings = ModelSettings(model_id="fake", revision="r", quantization="none", seed=1)
    summary = ext.run_dev(
        BenchmarkDataset(policies=POLICIES, design_records=(), test_records=()),
        ext.load_extension(DEV),
        lambda: InstrumentedBackend(FakeBackend([respond] * 1000), settings, CallLedger()),
        tmp_path / "out", lambda message: None, round_number=3)
    assert set(summary["conditions"]) == {"full + verifier_v2_3"} and not summary["screens"]
    assert summary["decisions"]["experiment_1_verifier_v2_3"]["decision"] == "REJECT"
    assert ext.report_lines(summary)
