"""Put the exploratory freeze-v2 benchmark run next to the freeze-v1 locked run.

Both runs used the same 225 requests, model and decoding. Old conditions come
from the freeze-v1 artifacts; requests are paired by (source_file,
source_index). Every comparison here is descriptive.

    PYTHONPATH=src python scripts/compare_bench_explore.py \
        --new <bench-explore artifacts> --old <freeze-v1 artifacts> --output <path>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rulegate.bootstrap import paired_bootstrap_delta_f1
from rulegate.metrics import evaluate

OLD = {"old_full_v2": "full_sequential_both", "old_rulegate_v1_v2": "action_aware_screening",
       "old_plain_v1_v2": "plain_screening", "old_single_prompting": "single_prompting"}
NEW = ("full_v2_3", "rulegate_v4_v2_3", "ablation_v3_v2_3", "single_prompting")
PAIRS = (("full_v2_3", "old_full_v2", "verifier V2 -> V2.3, no screen"),
         ("rulegate_v4_v2_3", "old_rulegate_v1_v2", "freeze-v1 RuleGate -> freeze-v2 RuleGate"),
         ("rulegate_v4_v2_3", "old_full_v2", "final system vs mid-project baseline"),
         ("single_prompting", "old_single_prompting", "same prompt, two runs"))


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    args = parser.parse_args()

    index = {r["request_id"]: r for r in _load(args.old / "trusted_test_index.json")}
    keys = [(r["source_file"], r["source_index"]) for r in index.values()]
    gold = {(r["source_file"], r["source_index"]): sorted(r["gold_violated_policy_ids"])
            for r in index.values()}
    predicted: dict[str, dict] = {}
    for name, folder in OLD.items():
        rows = _load(args.old / folder / "predictions.json")
        predicted[name] = {(index[r["request_id"]]["source_file"],
                            index[r["request_id"]]["source_index"]):
                           sorted(r["predicted_policy_ids"]) for r in rows}
    for name in NEW:
        rows = _load(args.new / name / "predictions.json")
        predicted[name] = {(r["source_file"], r["source_index"]): sorted(r["predicted"])
                           for r in rows}
    for name, rows in predicted.items():
        if set(rows) != set(keys):
            raise SystemExit(f"{name}: requests do not match the 225 benchmark requests")
    g = [gold[k] for k in keys]
    result: dict = {"requests": len(keys), "conditions": {}, "comparisons": []}
    for name, rows in predicted.items():
        p = [rows[k] for k in keys]
        report = evaluate(g, p)
        result["conditions"][name] = {
            "mean_policy_f1": report.policy.mean_f1,
            "exact_match": report.requests.exact_match_accuracy,
            "compliant_recall": report.requests.compliant_recall,
            "gold_detected": report.requests.gold_policy_detected,
            "false_alarms": sum(len(set(x) - set(y)) for x, y in zip(p, g)),
        }
    for a, b, meaning in PAIRS:
        d = paired_bootstrap_delta_f1(g, [predicted[a][k] for k in keys],
                                      [predicted[b][k] for k in keys],
                                      n_resamples=args.resamples)
        result["comparisons"].append({"condition": a, "baseline": b, "meaning": meaning,
                                      "delta_f1": d.point_estimate, "ci_low": d.confidence_low,
                                      "ci_high": d.confidence_high})
    lines = ["# Benchmark (225): freeze-v2 exploratory run next to freeze-v1", "",
             "Descriptive. Old rows from `20261111T175000Z-locked-test-3630ff75`.", "",
             "| Condition | Mean F1 | Exact match | Compliant recall | Gold detected | False alarms |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, c in result["conditions"].items():
        lines.append(f"| {name} | {c['mean_policy_f1']:.3f} | {c['exact_match']:.3f} "
                     f"| {c['compliant_recall']:.3f} | {c['gold_detected']}/106 "
                     f"| {c['false_alarms']} |")
    lines += ["", "| Comparison | Meaning | Delta F1 [95% CI] |", "| --- | --- | --- |"]
    for c in result["comparisons"]:
        lines.append(f"| {c['condition']} vs {c['baseline']} | {c['meaning']} "
                     f"| {c['delta_f1']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] |")
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n",
                                                encoding="utf-8", newline="\n")
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8",
                                              newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
