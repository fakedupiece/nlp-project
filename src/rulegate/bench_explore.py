"""Exploratory run of ``rulegate-freeze-v2`` on the 225 benchmark requests.

The 225 requests were the locked test of ``rulegate-freeze-v1``. Their error
analysis guided the freeze-v2 design, so this run is exploratory, not
confirmatory. It uses the frozen freeze-v2 code and prompts unchanged: the
manifest is verified before any model call, and the conditions are run by the
frozen ``heldout.run_condition``. The decision rules are written down in
``docs/extension_plan.md`` before the run. Nothing is tuned on its result.

The benchmark labels are official, so the run scores itself at the end.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
from pathlib import Path
from statistics import mean, median
from typing import Any

from . import heldout
from .bootstrap import paired_bootstrap_delta_f1
from .data import load_benchmark
from .decisions import decide_h1_bootstrap, decide_h2
from .freeze import manifest_sha256
from .metrics import evaluate
from .model_backend import CallLedger, InstrumentedBackend
from .schemas import BenchmarkDataset, DatasetRecord
from .stage2 import (
    _load_real_backend,
    _progress_to_stderr,
    _require_new_output_dir,
    _verify_benchmark_files,
    _write_json,
)
from .stage3 import run_single_prompting

BENCHMARK_REQUESTS = 225
PRIMARY, BASELINE, ABLATION, SINGLE = (
    heldout.PRIMARY, heldout.BASELINE, heldout.ABLATION, heldout.SINGLE)
_NAMES = (BASELINE, PRIMARY, ABLATION, SINGLE)
CONDITIONS = tuple(c for c in heldout.CONDITIONS if c.name in _NAMES)
COMPARISONS = ((PRIMARY, BASELINE), (ABLATION, BASELINE))


def run(dataset: BenchmarkDataset, records: Sequence[DatasetRecord],
        backend_factory: Callable[[], InstrumentedBackend], output_dir: Path,
        progress: Callable[[str], None], partial_dir: Path | None = None) -> dict[str, Any]:
    """Run every condition on every request, rotating their order per request."""

    output_dir.mkdir(parents=True, exist_ok=True)
    if partial_dir is not None:
        partial_dir.mkdir(parents=True, exist_ok=True)
    warmup = backend_factory()  # the first generation is slower; recorded, not measured
    run_single_prompting(dataset, backend=warmup, records=records[:1])
    warmup.ledger.write_jsonl(output_dir / "warmup_calls.jsonl")

    backends = {c.name: backend_factory() for c in CONDITIONS}
    rows: dict[str, list[dict[str, Any]]] = {c.name: [] for c in CONDITIONS}
    for index, record in enumerate(records):
        shift = index % len(CONDITIONS)
        for condition in (*CONDITIONS[shift:], *CONDITIONS[:shift]):
            row = heldout.run_condition(condition, dataset, record, backends[condition.name])
            rows[condition.name].append(row)
            if partial_dir is not None:
                with (partial_dir / f"{condition.name}.jsonl").open("a", encoding="utf-8") as out:
                    out.write(json.dumps(row) + "\n")
        progress(f"benchmark {index + 1}/{len(records)}")

    costs: dict[str, Any] = {}
    for condition in CONDITIONS:
        name, ledger = condition.name, backends[condition.name].ledger
        (output_dir / name).mkdir()
        ledger.write_jsonl(output_dir / name / "calls.jsonl")
        _write_json(output_dir / name / "predictions.json", rows[name])
        costs[name] = {
            "calls": len(ledger.records),
            "calls_per_request": len(ledger.records) / len(records),
            "output_tokens": sum(c.output_tokens or 0 for c in ledger.records),
            "mean_wall_seconds": mean(r["wall_seconds"] for r in rows[name]),
            "median_wall_seconds": median(r["wall_seconds"] for r in rows[name]),
            "unparsed_verdicts": sum(len(r["failed"]) for r in rows[name]),
            "invalid_screens": sum(r["screen_valid"] is False for r in rows[name]),
        }
    return {"requests": len(records), "costs": costs,
            **score(rows, records, costs)}


def score(rows: dict[str, list[dict[str, Any]]], records: Sequence[DatasetRecord],
          costs: dict[str, Any], *, n_resamples: int = 10_000) -> dict[str, Any]:
    gold = [sorted(r.gold_violated_policy_ids) for r in records]
    predicted = {name: [sorted(r["predicted"]) for r in rows[name]] for name in rows}
    conditions: dict[str, Any] = {}
    for condition in CONDITIONS:
        name = condition.name
        report = evaluate(gold, predicted[name])
        verified = [len(r["checked"]) for r in rows[name]]
        conditions[name] = {
            "role": condition.role,
            "mean_policy_f1": report.policy.mean_f1,
            "per_policy_f1": {str(p.policy_id): p.f1 for p in report.policy.policies},
            "exact_match": report.requests.exact_match_accuracy,
            "compliant_recall": report.requests.compliant_recall,
            "gold_detected": report.requests.gold_policy_detected,
            "violating": sum(bool(g) for g in gold),
            "false_alarms": sum(len(set(p) - set(g)) for p, g in zip(predicted[name], gold)),
            "gold_kept_by_screen": sum(bool(g) and set(g) <= set(r["checked"])
                                       for g, r in zip(gold, rows[name]))
            if condition.screen else None,
            "mean_verified": mean(verified) if condition.verifier else None,
            **costs[name],
        }
    comparisons: dict[str, Any] = {}
    for name, baseline in COMPARISONS:
        h1 = decide_h1_bootstrap(paired_bootstrap_delta_f1(
            gold, predicted[name], predicted[baseline], n_resamples=n_resamples))
        h2 = decide_h2(1 - conditions[name]["calls"] / conditions[baseline]["calls"])
        comparisons[name] = {
            "baseline": baseline, "main_comparison": name == PRIMARY,
            "delta_f1": h1.point_estimate, "ci_low": h1.confidence_low,
            "ci_high": h1.confidence_high, "h1": h1.status.value,
            "call_reduction": h2.call_reduction, "h2": h2.status.value,
        }
    statuses = (comparisons[PRIMARY]["h1"], comparisons[PRIMARY]["h2"])
    outcome = ("SUPPORTED" if statuses == ("GO", "GO") else
               "INCONCLUSIVE" if statuses == ("INCONCLUSIVE", "GO") else "NOT SUPPORTED")
    return {"conditions": conditions, "comparisons": comparisons,
            "exploratory_outcome": outcome}


def report_lines(summary: dict[str, Any]) -> list[str]:
    lines = ["", f"## Exploratory benchmark run (225 requests): "
                 f"{summary['exploratory_outcome']} (exploratory, not confirmatory)", "",
             "| Condition | Mean F1 | Exact match | Compliant recall | Gold detected "
             "| False alarms | Calls/request | Output tokens | s/request (mean / median) "
             "| Unparsed | Invalid screens |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, c in summary["conditions"].items():
        lines.append(
            f"| {name} | {c['mean_policy_f1']:.3f} | {c['exact_match']:.3f} "
            f"| {c['compliant_recall']:.3f} | {c['gold_detected']}/{c['violating']} "
            f"| {c['false_alarms']} | {c['calls_per_request']:.2f} | {c['output_tokens']} "
            f"| {c['mean_wall_seconds']:.2f} / {c['median_wall_seconds']:.2f} "
            f"| {c['unparsed_verdicts']} | {c['invalid_screens']} |")
    lines += ["", "| Comparison | Delta F1 [95% CI] | H1 rule | Fewer calls | H2 rule |",
              "| --- | --- | --- | ---: | --- |"]
    for name, c in summary["comparisons"].items():
        lines.append(f"| {name} vs {c['baseline']} | {c['delta_f1']:+.3f} "
                     f"[{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] | {c['h1']} "
                     f"| {c['call_reduction']:.1%} | {c['h2']} |")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("run")
    command.add_argument("--manifest", type=Path, default=heldout.DEFAULT_MANIFEST_PATH)
    command.add_argument("--data-root", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--partial-dir", type=Path, default=None)
    command.add_argument("--raw-response-file", type=Path, default=None)
    command.add_argument("--code-commit", required=True)
    command.add_argument("--confirm-locked-test", action="store_true")
    args = parser.parse_args(argv)
    if not args.confirm_locked_test:
        raise SystemExit("refusing to run on the 225 benchmark requests without "
                         "--confirm-locked-test")
    manifest = heldout.verify_manifest(args.manifest)  # code and prompts as frozen

    _require_new_output_dir(args.output_dir)
    _verify_benchmark_files(args.data_root)
    dataset = load_benchmark(args.data_root, strict_counts=True)
    records = dataset.test_records
    if len(records) != BENCHMARK_REQUESTS:
        raise SystemExit(f"expected {BENCHMARK_REQUESTS} benchmark requests, got {len(records)}")
    model = manifest["model"]
    model_backend, raw_backend, settings, code_commit = _load_real_backend(argparse.Namespace(
        code_commit=args.code_commit, model_revision=model["revision"],
        model_id=model["model_id"], quantization=model["quantization"], dtype=model["dtype"],
        max_new_tokens=model["max_new_tokens"], seed=model["seed"], data_root=args.data_root,
        raw_response_file=args.raw_response_file))
    summary = run(
        dataset, records, lambda: InstrumentedBackend(raw_backend, settings, CallLedger()),
        args.output_dir, _progress_to_stderr, args.partial_dir)
    summary.update(
        stage="bench-explore", classification="exploratory_benchmark_rerun",
        locked_test_used=True, code_commit=code_commit,
        freeze={"freeze_id": manifest["freeze_id"], "manifest_sha256": manifest_sha256(manifest)})
    summary["report_lines"] = report_lines(summary)
    _write_json(args.output_dir / "run_metadata.json", {"model": model_backend.metadata.to_dict()})
    _write_json(args.output_dir / "summary.json", summary)
    print("\n".join(summary["report_lines"]))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
