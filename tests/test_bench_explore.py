"""CPU tests for the exploratory freeze-v2 run on the benchmark requests."""

import pytest

from rulegate import bench_explore, heldout
from rulegate.ext import load_extension
from rulegate.model_backend import CallLedger, FakeBackend, InstrumentedBackend, ModelSettings
from rulegate.schemas import BenchmarkDataset

from test_heldout import POLICIES, respond


def test_runs_frozen_conditions_and_scores_with_benchmark_labels(tmp_path):
    # The extension split stands in for the benchmark records; only shape matters.
    records = load_extension(heldout.DEFAULT_TEST_ROOT)
    settings = ModelSettings(model_id="fake", revision="r", quantization="none", seed=1)
    summary = bench_explore.run(
        BenchmarkDataset(policies=POLICIES, design_records=(), test_records=()), records,
        lambda: InstrumentedBackend(FakeBackend([respond] * 1000), settings, CallLedger()),
        tmp_path / "out", lambda message: None, tmp_path / "partial")
    assert [c.name for c in bench_explore.CONDITIONS] == [
        "full_v2_3", "rulegate_v4_v2_3", "ablation_v3_v2_3", "single_prompting"]
    assert all(c in heldout.CONDITIONS for c in bench_explore.CONDITIONS)  # frozen objects
    assert {n: c["calls"] for n, c in summary["costs"].items()} == {
        "full_v2_3": 810, "rulegate_v4_v2_3": 270, "ablation_v3_v2_3": 270,
        "single_prompting": 90}
    main = summary["conditions"][bench_explore.PRIMARY]
    assert (main["gold_detected"], main["gold_kept_by_screen"], main["mean_verified"]) == (5, 10, 2)
    comparison = summary["comparisons"][bench_explore.PRIMARY]
    assert comparison["baseline"] == "full_v2_3" and comparison["h2"] == "GO"
    assert summary["exploratory_outcome"] in {"SUPPORTED", "INCONCLUSIVE", "NOT SUPPORTED"}
    assert "exploratory" in "\n".join(bench_explore.report_lines(summary))
    assert len((tmp_path / "partial/single_prompting.jsonl").read_text().splitlines()) == 90


def test_run_needs_explicit_confirmation(tmp_path):
    with pytest.raises(SystemExit, match="confirm"):
        bench_explore.main(["run", "--data-root", str(tmp_path), "--output-dir",
                            str(tmp_path / "o"), "--code-commit", "a" * 40])
