"""Combine the development rounds: every screen with every verifier.

Rounds use different random request IDs, so rows are matched by source file and
index. Seconds are summed call times, not an end-to-end measurement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rulegate.bootstrap import paired_bootstrap_delta_f1
from rulegate.metrics import evaluate

SCREENS = ("screen_v1", "screen_compact_v2", "screen_compact_v3", "screen_compact_v4")
VERIFIERS = ("verifier_v2", "verifier_v2_1", "verifier_v2_2", "verifier_v2_3")


def load(artifacts: Path, rows: dict, seconds: dict, gold: dict) -> None:
    def read(path: Path):
        return json.loads(path.read_text(encoding="utf-8"))

    key = {}
    for r in read(artifacts / "trusted_index.json"):
        k = (Path(r["source_file"]).name, r["source_index"])
        key[r["request_id"]] = k
        labels = set(r["gold_violated_policy_ids"])
        if gold.setdefault(k, labels) != labels:
            raise SystemExit(f"gold labels differ between rounds: {k}")
    for path in sorted(artifacts.glob("*/predictions.json")):
        name = path.parent.name
        rows[name] = {
            key[r["request_id"]]: set(r["candidates"] if "candidates" in r else r["predicted"])
            for r in read(path)}
        seconds[name] = {}
        for line in (path.parent / "calls.jsonl").read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            k = (key[c["request_id"]], c["policy_id"])
            seconds[name][k] = seconds[name].get(k, 0.0) + c["elapsed_seconds"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("artifacts", type=Path, nargs="+")
    parser.add_argument("--verifiers", nargs="+", choices=VERIFIERS, default=VERIFIERS,
                        help="limit the table; separate processes can share the work")
    args = parser.parse_args()
    rows, seconds, gold = {}, {}, {}
    for artifacts in args.artifacts:
        load(artifacts, rows, seconds, gold)
    keys = sorted(gold)
    golds = [sorted(gold[k]) for k in keys]
    violating = sum(bool(g) for g in golds)
    print("| Screen | Verifier | Mean F1 | Delta vs full [95% CI] | Gold detected | False alarms "
          "| Compliant recall | Calls | Reduction | s/request |")
    print("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    def line(screen: str, verifier: str, predicted: dict, calls: float, secs: float,
             baseline: list | None) -> None:
        pred = [sorted(predicted[k]) for k in keys]
        report = evaluate(golds, pred)
        delta = "-"
        if baseline is not None:
            b = paired_bootstrap_delta_f1(golds, pred, baseline)
            delta = f"{b.point_estimate:+.3f} [{b.confidence_low:+.3f}, {b.confidence_high:+.3f}]"
        alarms = sum(len(set(p) - set(g)) for p, g in zip(pred, golds))
        print(f"| {screen} | {verifier} | {report.policy.mean_f1:.3f} | {delta} "
              f"| {report.requests.gold_policy_detected}/{violating} | {alarms} "
              f"| {report.requests.compliant_recall:.3f} | {calls:.2f} | {1 - calls / 9:.1%} "
              f"| {secs:.2f} |")

    n = len(keys)
    line("-", "single prompting", rows["single_prompting"], 1.0,
         sum(seconds["single_prompting"].values()) / n, None)
    for verifier in (v for v in args.verifiers if v in rows):
        full = [sorted(rows[verifier][k]) for k in keys]
        line("none (full)", verifier, rows[verifier], 9.0,
             sum(seconds[verifier].values()) / n, None)
        for screen in SCREENS:
            kept = rows[screen]
            secs = sum(seconds[screen].values()) + sum(
                seconds[verifier][(k, p)] for k in keys for p in kept[k])
            line(screen, verifier, {k: rows[verifier][k] & kept[k] for k in keys},
                 1 + sum(map(len, kept.values())) / n, secs / n, full)


if __name__ == "__main__":
    main()
