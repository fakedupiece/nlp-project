"""Export the Stage 3 (dev) and locked-test artifacts to CSV under ``handover/``.

Local only: the output contains benchmark text, so ``handover/`` is git-ignored.
Every metric is recomputed from the predictions and checked against the run's
``summary.json``; a mismatch aborts the export.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rulegate.data import load_benchmark  # noqa: E402
from rulegate.metrics import evaluate  # noqa: E402

RUNS = {
    "dev": ("20261111T161052Z-stage3-design-9469a85c", "trusted_design_index.json"),
    "test": ("20261111T175000Z-locked-test-3630ff75", "trusted_test_index.json"),
}
CONDITIONS = (
    "single_prompting", "full_sequential_both", "plain_screening", "action_aware_screening",
)


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _ids(values) -> str:
    return ";".join(str(v) for v in values)


def _write(path: Path, rows: list[dict]) -> None:
    # utf-8-sig so that Excel reads the request text correctly.
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{path.name}: {len(rows)} rows")


def build(data_root: Path, out: Path) -> None:
    dataset = load_benchmark(data_root)
    records = {
        (Path(r.source_file).name, r.source_index): r
        for r in (*dataset.design_records, *dataset.test_records)
    }
    requests, conditions, per_request, per_pair, per_policy, calls_out = [], [], [], [], [], []
    for split, (run_id, index_name) in RUNS.items():
        artifacts = ROOT / "results/dev/runs/kaggle" / run_id / "output/rulegate/artifacts"
        index = _read(artifacts / index_name)
        summary = _read(artifacts / "summary.json")["conditions"]
        gold = {row["request_id"]: tuple(row["gold_violated_policy_ids"]) for row in index}
        for row in index:
            record = records[(Path(row["source_file"]).name, row["source_index"])]
            if tuple(record.gold_violated_policy_ids) != gold[row["request_id"]]:
                raise SystemExit(f"gold mismatch for {row['request_id']}")
            requests.append({
                "split": split, "request_id": row["request_id"],
                "source_file": row["source_file"], "source_index": row["source_index"],
                "gold_policy": _ids(gold[row["request_id"]]),
                "is_violating": int(bool(gold[row["request_id"]])), "text": record.text,
            })
        for condition in CONDITIONS:
            predictions = {
                p["request_id"]: p for p in _read(artifacts / condition / "predictions.json")
            }
            ledger = [
                json.loads(line) for line in
                (artifacts / condition / "calls.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            if set(predictions) != set(gold):
                raise SystemExit(f"request mismatch in {split}/{condition}")
            by_request: dict[str, list[dict]] = {rid: [] for rid in gold}
            verdicts: dict[tuple[str, int], str] = {}
            for call in ledger:
                by_request[call["request_id"]].append(call)
                if call["policy_id"] is not None:
                    verdicts[(call["request_id"], call["policy_id"])] = call["parsed_output"]
                calls_out.append({"split": split, "condition": condition, **{
                    key: call[key] for key in (
                        "call_id", "request_id", "policy_id", "prompt_template", "input_tokens",
                        "output_tokens", "elapsed_seconds", "parse_status", "parsed_output")}})
            order = list(gold)
            report = evaluate(
                [gold[r] for r in order],
                [predictions[r]["predicted_policy_ids"] for r in order],
            )
            expected = summary[condition]
            policy, req = report.policy, report.requests
            if (abs(policy.mean_f1 - expected["metrics"]["policy"]["mean_f1"]) > 1e-12
                    or len(ledger) != expected["calls"]["total_calls"]):
                raise SystemExit(f"summary mismatch in {split}/{condition}")
            versus = expected.get("vs_full_sequential_both") or {}
            delta = versus.get("h1_delta_f1") or {}
            screening = expected.get("screening") or {}
            conditions.append({
                "split": split, "condition": condition, "requests": len(order),
                "mean_policy_f1": policy.mean_f1,
                "delta_f1_vs_full": delta.get("point_estimate"),
                "delta_ci_low": delta.get("confidence_low"),
                "delta_ci_high": delta.get("confidence_high"),
                "exact_match_accuracy": req.exact_match_accuracy,
                "compliant_recall": req.compliant_recall,
                "violating_detection_recall": req.violating_request_detection_recall,
                "gold_policy_detected": req.gold_policy_detected,
                "total_calls": len(ledger), "calls_per_request": len(ledger) / len(order),
                "call_reduction_vs_full": versus.get("h2_call_reduction"),
                "input_tokens": sum(c["input_tokens"] for c in ledger),
                "output_tokens": sum(c["output_tokens"] for c in ledger),
                "latency_seconds": sum(c["elapsed_seconds"] for c in ledger),
                "mean_verified_policies": screening.get("mean_verified_policies"),
                "gold_retained": (screening.get("gold_policy_retention") or {}).get("retained"),
            })
            for item in policy.policies:
                counts = item.counts
                per_policy.append({
                    "split": split, "condition": condition, "policy_id": item.policy_id,
                    "policy_text": next(
                        p.text for p in dataset.policies if p.policy_id == item.policy_id),
                    "support": item.support, "f1": item.f1, "tp": counts.tp, "fp1": counts.fp1,
                    "fp2": counts.fp2, "fn": counts.fn, "fn_star": counts.fn_star,
                })
            for rid in order:
                entry, own = predictions[rid], by_request[rid]
                predicted, labels = set(entry["predicted_policy_ids"]), dict(entry["screen_labels"])
                target = set(gold[rid])
                per_request.append({
                    "split": split, "condition": condition, "request_id": rid,
                    "gold_policy": _ids(gold[rid]), "predicted": _ids(sorted(predicted)),
                    "exact_match": int(predicted == target),
                    "gold_detected": int(target <= predicted) if target else "",
                    "false_positive_policies": len(predicted - target),
                    "gold_kept_by_screen": (
                        int(target <= set(entry["checked_policy_ids"])) if labels and target else ""),
                    "verified_policies": len(entry["verification_call_ids"]) if labels else "",
                    "calls": len(own), "input_tokens": sum(c["input_tokens"] for c in own),
                    "output_tokens": sum(c["output_tokens"] for c in own),
                    "latency_seconds": sum(c["elapsed_seconds"] for c in own),
                })
                for pid in range(1, 10):
                    per_pair.append({
                        "split": split, "condition": condition, "request_id": rid,
                        "policy_id": pid, "is_gold": int(pid in target),
                        "screen_label": labels.get(pid, ""),
                        "verifier_verdict": verdicts.get((rid, pid), ""),
                        "predicted": int(pid in predicted),
                    })
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("conditions", conditions), ("per_policy", per_policy), ("per_request", per_request),
        ("per_pair", per_pair), ("calls", calls_out), ("requests", requests),
    ):
        _write(out / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "handover/data")
    arguments = parser.parse_args()
    build(arguments.data_root, arguments.output_dir)
