"""Extension phase: prompt selection on the new 90-request development split.

Each verifier version checks all nine policies once and each screen runs once.
The verifier is deterministic (greedy) and sees only the request and one policy,
so every screen x verifier combination follows from these ledgers without more
model calls. Combined latency is the sum of measured call times ("composed"),
not an end-to-end measurement.

Decision rules are fixed in ``docs/extension_plan.md`` before the run.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import secrets
from typing import Any

from .data import _records_for_file, load_benchmark
from .ext_prompts import (
    COMPACT_MAX_NEW_TOKENS,
    COMPACT_SYSTEM_PROMPT,
    COMPACT_V2_SHA256,
    COMPACT_V2_TEMPLATE_ID,
    COMPACT_V3_SHA256,
    COMPACT_V3_TEMPLATE_ID,
    COMPACT_V4_SHA256,
    COMPACT_V4_SYSTEM_PROMPT,
    COMPACT_V4_TEMPLATE_ID,
    VERIFIER_V2_1_SHA256,
    VERIFIER_V2_1_SYSTEM_PROMPT,
    VERIFIER_V2_1_TEMPLATE_ID,
    VERIFIER_V2_2_SHA256,
    VERIFIER_V2_2_SYSTEM_PROMPT,
    VERIFIER_V2_2_TEMPLATE_ID,
    VERIFIER_V2_3_SHA256,
    VERIFIER_V2_3_SYSTEM_PROMPT,
    VERIFIER_V2_3_TEMPLATE_ID,
    parse_compact_screen,
    parse_compact_v4_screen,
    parse_described_verdict,
    render_compact_v2,
    render_compact_v3,
    render_compact_v4,
    render_verifier_v2_1,
    render_verifier_v2_2,
    render_verifier_v2_3,
)
from .methods import MethodName
from .metrics import evaluate
from .model_backend import CallLedger, InstrumentedBackend
from .prompts import (
    SEQUENTIAL_BOTH_SYSTEM_PROMPT,
    SEQUENTIAL_BOTH_TEMPLATE_ID,
    SEQUENTIAL_BOTH_TEMPLATE_SHA256,
    render_sequential_both_prompt,
)
from .schemas import POLICY_IDS, BenchmarkDataset, DatasetRecord, Policy, Split
from .screening import PolicyRoute, parse_action_aware_screen_response, run_screening
from .screening_prompts import (
    ACTION_AWARE_SCREENING_TEMPLATE_ID,
    ACTION_AWARE_SCREENING_TEMPLATE_SHA256,
    SCREENING_MAX_NEW_TOKENS,
    SCREENING_SYSTEM_PROMPT_V1,
    render_action_aware_screening_prompt,
)
from .stage2 import (
    _load_real_backend,
    _progress_to_stderr,
    _require_new_output_dir,
    _verify_benchmark_files,
    _write_json,
    add_real_model_arguments,
)
from .stage3 import _verify_each, run_single_prompting
from .verification import SequentialBothVerifier, parse_json_verdict

DEV_REQUESTS = 90
DEFAULT_DEV_ROOT = Path("data/extension/dev")


@dataclass(frozen=True, slots=True)
class VerifierVersion:
    name: str
    template_id: str
    sha256: str
    system_prompt: str | None
    render: Callable[[str, Policy], str]
    parser: Callable[[str], bool] = parse_json_verdict


@dataclass(frozen=True, slots=True)
class ScreenVersion:
    name: str
    template_id: str
    sha256: str
    system_prompt: str
    render: Callable[[str, Sequence[Policy]], str]
    parser: Callable[[str], tuple[PolicyRoute, ...]]
    max_new_tokens: int


VERIFIERS = (
    VerifierVersion("verifier_v2", SEQUENTIAL_BOTH_TEMPLATE_ID, SEQUENTIAL_BOTH_TEMPLATE_SHA256,
                    SEQUENTIAL_BOTH_SYSTEM_PROMPT, render_sequential_both_prompt),
    VerifierVersion("verifier_v2_1", VERIFIER_V2_1_TEMPLATE_ID, VERIFIER_V2_1_SHA256,
                    VERIFIER_V2_1_SYSTEM_PROMPT, render_verifier_v2_1),
)
SCREENS = (
    ScreenVersion("screen_v1", ACTION_AWARE_SCREENING_TEMPLATE_ID,
                  ACTION_AWARE_SCREENING_TEMPLATE_SHA256, SCREENING_SYSTEM_PROMPT_V1,
                  render_action_aware_screening_prompt, parse_action_aware_screen_response,
                  SCREENING_MAX_NEW_TOKENS),
    ScreenVersion("screen_compact_v2", COMPACT_V2_TEMPLATE_ID, COMPACT_V2_SHA256,
                  COMPACT_SYSTEM_PROMPT, render_compact_v2, parse_compact_screen,
                  COMPACT_MAX_NEW_TOKENS),
    ScreenVersion("screen_compact_v3", COMPACT_V3_TEMPLATE_ID, COMPACT_V3_SHA256,
                  COMPACT_SYSTEM_PROMPT, render_compact_v3, parse_compact_screen,
                  COMPACT_MAX_NEW_TOKENS),
)

# Round 2: one revised prompt per rejected experiment (docs/extension_plan.md).
ROUND2_VERIFIERS = (
    VerifierVersion("verifier_v2_2", VERIFIER_V2_2_TEMPLATE_ID, VERIFIER_V2_2_SHA256,
                    VERIFIER_V2_2_SYSTEM_PROMPT, render_verifier_v2_2, parse_described_verdict),
)
ROUND2_SCREENS = (
    ScreenVersion("screen_compact_v4", COMPACT_V4_TEMPLATE_ID, COMPACT_V4_SHA256,
                  COMPACT_V4_SYSTEM_PROMPT, render_compact_v4, parse_compact_v4_screen,
                  COMPACT_MAX_NEW_TOKENS),
)
# Round 3: one more verifier, requested by the research lead after round 2.
ROUND3_VERIFIERS = (
    VerifierVersion("verifier_v2_3", VERIFIER_V2_3_TEMPLATE_ID, VERIFIER_V2_3_SHA256,
                    VERIFIER_V2_3_SYSTEM_PROMPT, render_verifier_v2_3, parse_described_verdict),
)
ROUNDS: dict[int, tuple[tuple[ScreenVersion, ...], tuple[VerifierVersion, ...]]] = {
    1: (SCREENS, VERIFIERS), 2: (ROUND2_SCREENS, ROUND2_VERIFIERS), 3: ((), ROUND3_VERIFIERS),
}
COMMANDS = {"run-dev": 1, "run-dev-round2": 2, "run-dev-round3": 3}
# Verifier V2 on the full nine policies, run 20261220T142222Z-ext-dev-f0854857.
ROUND1_V2 = {"false_alarms": 210, "gold_detected": 41}
MIN_GOLD_RETAINED = 43


def load_extension(root: Path, *, id_key: bytes | None = None) -> tuple[DatasetRecord, ...]:
    key = id_key or secrets.token_bytes(32)
    records = tuple(
        record
        for policy_id in POLICY_IDS
        for record in _records_for_file(
            Path(root) / f"part_{policy_id}.txt", split=Split.DESIGN, id_key=key
        )
    )
    if len({r.text for r in records}) != len(records):
        raise ValueError("extension split contains duplicate requests")
    return records


def run_verifier(version: VerifierVersion, policies: Sequence[Policy],
                 records: Sequence[DatasetRecord], backend: InstrumentedBackend,
                 progress: Callable[[str], None]) -> list[dict[str, Any]]:
    by_id = {p.policy_id: p for p in policies}
    verifier = SequentialBothVerifier(
        backend=backend, prompt_template=version.template_id,
        system_prompt=version.system_prompt, verdict_parser=version.parser,
        prompt_builder=lambda text, policy_id: version.render(text, by_id[policy_id]),
    )
    rows = []
    for index, record in enumerate(records, 1):
        predicted, failed, calls = _verify_each(
            verifier, record.to_inference_request(), POLICY_IDS, max_attempts=1,
            fallback_used=False, fallback_type=None)
        rows.append({"request_id": record.request_id, "predicted": predicted,
                     "failed": failed, "call_ids": calls})
        progress(f"{version.name} {index}/{len(records)}")
    return rows


def run_screen(version: ScreenVersion, policies: Sequence[Policy],
               records: Sequence[DatasetRecord], backend: InstrumentedBackend,
               progress: Callable[[str], None]) -> list[dict[str, Any]]:
    rows = []
    for index, record in enumerate(records, 1):
        request = record.to_inference_request()
        decision = run_screening(
            backend=backend, request=request, prompt=version.render(request.text, policies),
            prompt_template=version.template_id, method=MethodName.ACTION_AWARE_SCREENING,
            system_prompt=version.system_prompt, max_new_tokens=version.max_new_tokens,
            parser=version.parser)
        rows.append({"request_id": record.request_id, "valid": decision.valid,
                     "candidates": list(decision.candidate_ids),
                     "labels": [[r.policy_id, r.label.value] for r in decision.routes],
                     "failure": decision.screening_failure_reason,
                     "call_ids": list(decision.call_ids)})
        progress(f"{version.name} {index}/{len(records)}")
    return rows


def _seconds(ledger: CallLedger) -> dict[tuple[str, int | None], float]:
    out: dict[tuple[str, int | None], float] = {}
    for call in ledger.records:
        key = (call.request_id, call.policy_id)
        out[key] = out.get(key, 0.0) + call.elapsed_seconds
    return out


def summarize(records: Sequence[DatasetRecord], verifier_rows: dict[str, list[dict[str, Any]]],
              screen_rows: dict[str, list[dict[str, Any]]], single_rows: list[dict[str, Any]] | None,
              ledgers: dict[str, CallLedger]) -> dict[str, Any]:
    ids = [r.request_id for r in records]
    gold = {r.request_id: set(r.gold_violated_policy_ids) for r in records}
    n, violating = len(ids), sum(bool(g) for g in gold.values())

    def quality(predicted: dict[str, set[int]]) -> dict[str, Any]:
        report = evaluate([sorted(gold[i]) for i in ids], [sorted(predicted[i]) for i in ids])
        return {
            "mean_policy_f1": report.policy.mean_f1,
            "exact_match": report.requests.exact_match_accuracy,
            "compliant_recall": report.requests.compliant_recall,
            "gold_detected": report.requests.gold_policy_detected,
            "false_alarms": sum(len(predicted[i] - gold[i]) for i in ids),
            "per_policy_f1": {p.policy_id: p.f1 for p in report.policy.policies},
        }

    verdicts = {name: {r["request_id"]: set(r["predicted"]) for r in rows}
                for name, rows in verifier_rows.items()}
    times = {name: _seconds(ledger) for name, ledger in ledgers.items()}
    conditions: dict[str, Any] = {}
    if single_rows is not None:
        conditions["single_prompting"] = {
            **quality({r["request_id"]: set(r["predicted"]) for r in single_rows}),
            "calls_per_request": 1.0,
            "seconds_per_request": sum(times["single_prompting"].values()) / n,
        }
    for name, predicted in verdicts.items():
        conditions[f"full + {name}"] = {
            **quality(predicted), "calls_per_request": 9.0,
            "seconds_per_request": sum(times[name].values()) / n,
            "failed_verdicts": sum(len(r["failed"]) for r in verifier_rows[name]),
        }
    screens: dict[str, Any] = {}
    for name, rows in screen_rows.items():
        kept = {r["request_id"]: set(r["candidates"]) for r in rows}
        tokens = [c.output_tokens or 0 for c in ledgers[name].records]
        labels = [label for r in rows for _, label in r["labels"]]
        mean_verified = sum(map(len, kept.values())) / n
        screens[name] = {
            "valid": sum(r["valid"] for r in rows), "requests": n,
            "mean_output_tokens": sum(tokens) / len(tokens), "max_output_tokens": max(tokens),
            "seconds_per_screen": sum(times[name].values()) / n,
            "gold_retained": sum(bool(gold[i]) and gold[i] <= kept[i] for i in ids),
            "violating": violating, "mean_verified": mean_verified,
            "requests_with_at_least_7": sum(len(k) >= 7 for k in kept.values()),
            "labels": {label: labels.count(label) for label in ("POSSIBLE", "UNCERTAIN", "EXCLUDE")},
        }
        for verifier, predicted in verdicts.items():
            seconds = sum(times[name].values()) + sum(
                times[verifier][(i, p)] for i in ids for p in kept[i])
            conditions[f"{name} + {verifier}"] = {
                **quality({i: predicted[i] & kept[i] for i in ids}),
                "calls_per_request": 1.0 + mean_verified,
                "call_reduction": 1.0 - (1.0 + mean_verified) / 9.0,
                "seconds_per_request": seconds / n,
            }
    return {"requests": n, "violating": violating, "conditions": conditions, "screens": screens}


def _rule(checks: dict[str, bool]) -> dict[str, Any]:
    return {"decision": "ACCEPT" if all(checks.values()) else "REJECT", "checks": checks}


def decide(summary: dict[str, Any]) -> dict[str, Any]:
    """Apply the rules fixed in docs/extension_plan.md."""

    old = summary["conditions"]["full + verifier_v2"]
    new = summary["conditions"]["full + verifier_v2_1"]
    total = summary["requests"] * 9
    compact = summary["screens"]["screen_compact_v2"]
    narrow = summary["screens"]["screen_compact_v3"]
    return {
        "experiment_1_verifier_v2_1": _rule({
            "all_outputs_parsed": new["failed_verdicts"] <= 0.02 * total,
            "false_alarms_down_one_third": new["false_alarms"] <= old["false_alarms"] * 2 / 3,
            "gold_detected_at_most_2_fewer": new["gold_detected"] >= old["gold_detected"] - 2,
        }),
        "experiment_2_compact_output": _rule({
            "valid_at_least_98_percent": compact["valid"] >= 0.98 * compact["requests"],
            "mean_output_at_most_40_tokens": compact["mean_output_tokens"] <= 40,
            "gold_retained_at_least_43": compact["gold_retained"] >= MIN_GOLD_RETAINED,
        }),
        "experiment_3_narrow_uncertain": _rule({
            "valid_at_least_98_percent": narrow["valid"] >= 0.98 * narrow["requests"],
            "gold_retained_at_least_43": narrow["gold_retained"] >= MIN_GOLD_RETAINED,
            "mean_verified_at_most_3_5": narrow["mean_verified"] <= 3.5,
        }),
    }


def _decide_verifier(summary: dict[str, Any], name: str) -> dict[str, Any]:
    """The round 1 limits for a later verifier; round 1 supplies the V2 values."""

    new = summary["conditions"][f"full + {name}"]
    return _rule({
        "all_outputs_parsed": new["failed_verdicts"] <= 0.02 * summary["requests"] * 9,
        "false_alarms_down_one_third": new["false_alarms"] <= ROUND1_V2["false_alarms"] * 2 / 3,
        "gold_detected_at_most_2_fewer": new["gold_detected"] >= ROUND1_V2["gold_detected"] - 2,
    })


def decide_round3(summary: dict[str, Any]) -> dict[str, Any]:
    return {"experiment_1_verifier_v2_3": _decide_verifier(summary, "verifier_v2_3")}


def decide_round2(summary: dict[str, Any]) -> dict[str, Any]:
    screen = summary["screens"]["screen_compact_v4"]
    return {
        "experiment_1_verifier_v2_2": _decide_verifier(summary, "verifier_v2_2"),
        "experiments_2_and_3_compact_v4": _rule({
            "valid_at_least_98_percent": screen["valid"] >= 0.98 * screen["requests"],
            "mean_output_at_most_40_tokens": screen["mean_output_tokens"] <= 40,
            "gold_retained_at_least_43": screen["gold_retained"] >= MIN_GOLD_RETAINED,
            "mean_verified_at_most_3_5": screen["mean_verified"] <= 3.5,
        }),
    }


def report_lines(summary: dict[str, Any]) -> list[str]:
    lines = [
        "", "## Extension development split (90 new requests; prompt selection only)", "",
        "| Condition | Mean policy F1 | Exact match | Compliant recall | Gold detected "
        "| False alarms | Calls/request | s/request |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, c in summary["conditions"].items():
        lines.append(
            f"| {name} | {c['mean_policy_f1']:.3f} | {c['exact_match']:.3f} "
            f"| {c['compliant_recall']:.3f} | {c['gold_detected']}/{summary['violating']} "
            f"| {c['false_alarms']} | {c['calls_per_request']:.2f} "
            f"| {c['seconds_per_request']:.2f} |")
    lines += [
        "", "Screened rows combine one screen run with one full verifier run; their seconds are "
        "summed call times, not an end-to-end measurement.", "",
        "| Screen | Valid | Gold kept | Mean verified | >= 7 verified | Output tokens (mean/max) "
        "| s/screen | P / U / E |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, s in summary["screens"].items():
        lines.append(
            f"| {name} | {s['valid']}/{s['requests']} | {s['gold_retained']}/{s['violating']} "
            f"| {s['mean_verified']:.2f} | {s['requests_with_at_least_7']} "
            f"| {s['mean_output_tokens']:.0f}/{s['max_output_tokens']} "
            f"| {s['seconds_per_screen']:.2f} | "
            + " / ".join(str(v) for v in s["labels"].values()) + " |")
    lines += ["", "### Decisions (rules in docs/extension_plan.md)", ""]
    for name, d in summary["decisions"].items():
        detail = ", ".join(f"{k}={'pass' if v else 'FAIL'}" for k, v in d["checks"].items())
        lines.append(f"- {name}: **{d['decision']}** ({detail})")
    return lines


def run_dev(dataset: BenchmarkDataset, records: Sequence[DatasetRecord],
            backend_factory: Callable[[], InstrumentedBackend], output_dir: Path,
            progress: Callable[[str], None], *, round_number: int = 1) -> dict[str, Any]:
    screens, verifiers = ROUNDS[round_number]
    output_dir.mkdir(parents=True, exist_ok=True)
    ledgers: dict[str, CallLedger] = {}

    def save(name: str, rows: Any, ledger: CallLedger) -> None:
        ledgers[name] = ledger
        (output_dir / name).mkdir()
        ledger.write_jsonl(output_dir / name / "calls.jsonl")
        _write_json(output_dir / name / "predictions.json", rows)

    _write_json(output_dir / "trusted_index.json", [
        {"request_id": r.request_id, "source_file": r.source_file,
         "source_index": r.source_index,
         "gold_violated_policy_ids": list(r.gold_violated_policy_ids)} for r in records])
    screen_rows, verifier_rows = {}, {}
    for screen in reversed(screens):  # short screens first: a format failure shows early
        backend = backend_factory()
        screen_rows[screen.name] = run_screen(screen, dataset.policies, records, backend, progress)
        save(screen.name, screen_rows[screen.name], backend.ledger)
    for version in verifiers:
        backend = backend_factory()
        verifier_rows[version.name] = run_verifier(version, dataset.policies, records, backend,
                                                   progress)
        save(version.name, verifier_rows[version.name], backend.ledger)
    single_rows = None
    if round_number == 1:
        backend = backend_factory()
        single = run_single_prompting(dataset, backend=backend, records=records,
                                      progress=progress)
        single_rows = [{"request_id": p.request_id, "predicted": list(p.predicted_policy_ids),
                        "status": p.status} for p in single.predictions]
        save("single_prompting", single_rows, backend.ledger)

    screen_rows = {s.name: screen_rows[s.name] for s in screens}
    summary = summarize(records, verifier_rows, screen_rows, single_rows, ledgers)
    summary["decisions"] = {1: decide, 2: decide_round2, 3: decide_round3}[round_number](summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for command in COMMANDS:
        run = sub.add_parser(command)
        run.add_argument("--dev-root", type=Path, default=DEFAULT_DEV_ROOT)
        add_real_model_arguments(run)
    args = parser.parse_args(argv)
    round_number = COMMANDS[args.command]
    _require_new_output_dir(args.output_dir)
    _verify_benchmark_files(args.data_root)
    dataset = load_benchmark(args.data_root, strict_counts=True)
    records = load_extension(args.dev_root)
    if len(records) != DEV_REQUESTS:
        raise SystemExit(f"expected {DEV_REQUESTS} development requests, got {len(records)}")
    model_backend, raw_backend, settings, code_commit = _load_real_backend(args)
    summary = run_dev(dataset, records,
                      lambda: InstrumentedBackend(raw_backend, settings, CallLedger()),
                      args.output_dir, _progress_to_stderr, round_number=round_number)
    summary.update(
        stage="ext-dev", round=round_number, classification="extension_development",
        locked_test_used=False,
        code_commit=code_commit,
        templates={v.name: {"id": v.template_id, "sha256": v.sha256}
                   for group in ROUNDS[round_number] for v in group},
    )
    summary["report_lines"] = report_lines(summary)
    _write_json(args.output_dir / "run_metadata.json",
                {"model": model_backend.metadata.to_dict(), "settings": asdict(settings)})
    _write_json(args.output_dir / "summary.json", summary)
    print("\n".join(summary["report_lines"]))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
