"""CPU tests for the freeze-v2 held-out runner and its blinded scoring."""

import json
import shutil

import pytest

from rulegate import heldout
from rulegate.ext import load_extension
from rulegate.freeze import FreezeError, verify_manifest as verify_v1
from rulegate.model_backend import (
    CallLedger, FakeBackend, InstrumentedBackend, ModelSettings, RawBackendResponse,
)
from rulegate.prompts import SINGLE_PROMPT_TEMPLATE_ID
from rulegate.schemas import BenchmarkDataset, Policy

POLICIES = tuple(Policy(i, f"The user must not do thing {i}.") for i in range(1, 10))
LABELS = "1:P 2:E 3:U 4:E 5:E 6:E 7:E 8:E 9:E"


def respond(request):
    if request.prompt_template == SINGLE_PROMPT_TEMPLATE_ID:
        return RawBackendResponse('{"violated_policy_ids": [1]}')
    if request.policy_id is None:
        if "v4" in request.prompt_template:
            return RawBackendResponse("ACTION: x\n" + LABELS)
        return RawBackendResponse(LABELS)  # invalid for the v1 JSON screen
    hit = str(request.policy_id in (1, 2)).lower()
    if "v2.3" in request.prompt_template:
        return RawBackendResponse('{"forbidden": "a", "request": "b", "violated": %s}' % hit)
    return RawBackendResponse('{"violated": %s}' % hit)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("heldout") / "out"
    records = load_extension(heldout.DEFAULT_TEST_ROOT)
    settings = ModelSettings(model_id="fake", revision="r", quantization="none", seed=1)
    summary = heldout.run_heldout(
        BenchmarkDataset(policies=POLICIES, design_records=(), test_records=()), records,
        lambda: InstrumentedBackend(FakeBackend([respond] * 1000), settings, CallLedger()),
        out, lambda message: None, out.parent / "partial")
    (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return out, records, summary


def test_both_freezes_match_the_code():
    verify_v1()
    manifest = heldout.verify_manifest()
    assert manifest["data"]["requests"] == heldout.TEST_REQUESTS
    assert set(manifest["prompts"]) == {
        "single_prompting", "screen_v1", "screen_compact_v3", "screen_compact_v4",
        "verifier_v2", "verifier_v2_3"}


def test_run_measures_cost_and_stores_no_labels(run):
    out, _, summary = run
    assert {name: c["calls"] for name, c in summary["costs"].items()} == {
        "full_v2_3": 810, "rulegate_v4_v2_3": 270, "ablation_v3_v2_3": 270,
        "single_prompting": 90, "old_full_v2": 810, "old_rulegate_v1_v2": 900}
    assert summary["costs"]["old_rulegate_v1_v2"]["invalid_screens"] == 90
    assert all(c["unparsed_verdicts"] == 0 and c["mean_wall_seconds"] > 0
               for c in summary["costs"].values())
    assert not any("gold" in p.read_text(encoding="utf-8") for p in out.rglob("*.json*"))
    assert len((out.parent / "partial/full_v2_3.jsonl").read_text().splitlines()) == 90
    assert "withheld" in "\n".join(heldout.cost_lines(summary))


def test_score_uses_matched_baseline_and_detects_changed_data(run, tmp_path):
    out, records, _ = run
    manifest = heldout.build_manifest()
    result = heldout.score(out, records, manifest, n_resamples=50)
    main = result["conditions"][heldout.PRIMARY]
    # v4 keeps policies 1 and 3, the verifier flags 1 and 2: only policy 1 remains.
    assert (main["gold_detected"], main["gold_kept_by_screen"], main["false_alarms"]) == (5, 10, 85)
    assert result["conditions"][heldout.BASELINE]["gold_detected"] == 10
    comparison = result["comparisons"][heldout.PRIMARY]
    assert comparison["baseline"] == heldout.BASELINE and comparison["decides_hypotheses"]
    assert comparison["h2"] == "GO" and abs(comparison["call_reduction"] - 2 / 3) < 1e-9
    assert result["labels_as_frozen"] and heldout.score_lines(result)

    changed = tmp_path / "test"
    shutil.copytree(heldout.DEFAULT_TEST_ROOT, changed)
    part = changed / "part_1.txt"
    original = part.read_text(encoding="utf-8")
    part.write_text(original.replace("[1]", "[2]", 1), encoding="utf-8")
    relabelled = heldout.score(out, load_extension(changed), manifest, n_resamples=50)
    assert not relabelled["labels_as_frozen"]
    part.write_text(original.replace(">>! ", ">>! Please ", 1), encoding="utf-8")
    with pytest.raises(FreezeError):
        heldout.score(out, load_extension(changed), manifest, n_resamples=50)


def test_run_needs_explicit_confirmation(tmp_path):
    with pytest.raises(SystemExit, match="confirm"):
        heldout.main(["run-test", "--data-root", str(tmp_path), "--output-dir",
                      str(tmp_path / "o"), "--code-commit", "a" * 40])
