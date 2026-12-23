"""The published tables must be reproducible from the committed prediction file."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import reproduce_results as rr  # noqa: E402
from rulegate.bootstrap import paired_bootstrap_delta_f1  # noqa: E402

DATA = json.loads(rr.DATA.read_text(encoding="utf-8"))


def test_splits_and_every_condition_are_present():
    sizes = {name: len(split["requests"]) for name, split in DATA["splits"].items()}
    assert sizes == {"design": 18, "bench": 225, "rerun": 225, "heldout": 90, "extdev": 90}
    # single prompting, 4 verifiers alone, 4 screens x 4 verifiers
    assert len(rr.compose_dev(DATA["splits"]["extdev"])) == 1 + 4 + 16


def test_prediction_file_holds_no_text():
    def strings(value):
        if isinstance(value, dict):
            for v in value.values():
                yield from strings(v)
        elif isinstance(value, list):
            for v in value:
                yield from strings(v)
        elif isinstance(value, str):
            yield value

    assert all(s.endswith(".txt") for s in strings(DATA["splits"]))


def test_intervals_match_the_frozen_paired_bootstrap():
    split = DATA["splits"]["heldout"]
    gold = [r[2] for r in split["requests"]]
    rows, _ = rr.score(gold, split["systems"], n_resamples=200)
    ours, full = (split["systems"][s]["predicted"] for s in ("RuleGate v4 + V2.3", "Full V2.3"))
    frozen = paired_bootstrap_delta_f1(gold, ours, full, n_resamples=200)
    new = rows["RuleGate v4 + V2.3"]
    assert abs(new["delta_f1"] - frozen.point_estimate) < 1e-12
    assert abs(new["delta_ci"][0] - frozen.confidence_low) < 1e-12
    assert abs(new["delta_ci"][1] - frozen.confidence_high) < 1e-12
