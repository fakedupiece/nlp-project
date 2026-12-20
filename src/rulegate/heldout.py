"""Held-out run on the 90 new test requests with ``rulegate-freeze-v2``.

``run-test`` produces model outputs only. It writes no gold label into an
artifact and computes no quality score, because the team had not confirmed the
labels when the run started. ``score`` joins the stored outputs with the
confirmed labels afterwards and applies the decision rules of the manifest.

Every condition runs end to end on every request. The order of the conditions
rotates from request to request, so warm-up or drift does not favour one of
them, and the wall-clock time of each request is measured per condition.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any

from .bootstrap import paired_bootstrap_delta_f1
from .data import load_benchmark
from .decisions import decide_h1_bootstrap, decide_h2
from .ext import (
    ROUND2_SCREENS,
    ROUND3_VERIFIERS,
    SCREENS,
    VERIFIERS,
    ScreenVersion,
    VerifierVersion,
    load_extension,
)
from .freeze import (
    FROZEN_SOURCE_FILES,
    MODEL_REVISION,
    PACKAGE_ROOT,
    REPO_ROOT,
    FreezeError,
    _differences,
    _file_sha256,
    manifest_sha256,
)
from .methods import MethodName
from .metrics import evaluate
from .model_backend import CallLedger, InstrumentedBackend
from .prompts import SINGLE_PROMPT_TEMPLATE_ID, SINGLE_PROMPT_TEMPLATE_SHA256
from .schemas import POLICY_IDS, BenchmarkDataset, DatasetRecord, Policy
from .screening import run_screening
from .stage2 import (
    DEFAULT_MODEL_ID,
    DEFAULT_SEED,
    _load_real_backend,
    _progress_to_stderr,
    _require_new_output_dir,
    _verify_benchmark_files,
    _write_json,
)
from .stage3 import _verify_each, run_single_prompting
from .verification import SequentialBothVerifier

FREEZE_ID = "rulegate-freeze-v2"
FROZEN_ON = "2026-12-20"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "configs" / "freeze_v2.json"
DEFAULT_TEST_ROOT = REPO_ROOT / "data" / "extension" / "test"
TEST_REQUESTS = 90
FROZEN_FILES = (*FROZEN_SOURCE_FILES, "ext.py", "ext_prompts.py", "heldout.py")


@dataclass(frozen=True, slots=True)
class Condition:
    name: str
    role: str
    screen: ScreenVersion | None = None
    verifier: VerifierVersion | None = None  # None: Single Prompting


_SCREENS = {s.name: s for s in (*SCREENS, *ROUND2_SCREENS)}
_VERIFIERS = {v.name: v for v in (*VERIFIERS, *ROUND3_VERIFIERS)}
PRIMARY, BASELINE, SINGLE = "rulegate_v4_v2_3", "full_v2_3", "single_prompting"
ABLATION = "ablation_v3_v2_3"
OLD, OLD_BASELINE = "old_rulegate_v1_v2", "old_full_v2"
CONDITIONS = (
    Condition(BASELINE, "matched baseline: all nine policies, verifier V2.3",
              None, _VERIFIERS["verifier_v2_3"]),
    Condition(PRIMARY, "primary: compact screen v4 + verifier V2.3",
              _SCREENS["screen_compact_v4"], _VERIFIERS["verifier_v2_3"]),
    Condition(ABLATION, "ablation: compact screen v3 + verifier V2.3",
              _SCREENS["screen_compact_v3"], _VERIFIERS["verifier_v2_3"]),
    Condition(SINGLE, "reference: one call for all nine policies"),
    Condition(OLD_BASELINE, "descriptive: old baseline, verifier V2",
              None, _VERIFIERS["verifier_v2"]),
    Condition(OLD, "descriptive: freeze-v1 RuleGate, screen v1 + verifier V2",
              _SCREENS["screen_v1"], _VERIFIERS["verifier_v2"]),
)
# (condition, its baseline); only the first pair decides H1 and H2.
COMPARISONS = ((PRIMARY, BASELINE), (ABLATION, BASELINE), (OLD, OLD_BASELINE))


def _json_sha256(value: Any) -> str:
    return sha256(json.dumps(value, ensure_ascii=False).encode("utf-8")).hexdigest()


def data_fingerprint(records: Sequence[DatasetRecord]) -> dict[str, Any]:
    return {
        "requests": len(records),
        "texts_sha256": _json_sha256([[r.source_file, r.source_index, r.text] for r in records]),
        "labels_sha256": _json_sha256(
            [[r.source_file, r.source_index, list(r.gold_violated_policy_ids)] for r in records]),
    }


def build_manifest(test_root: Path = DEFAULT_TEST_ROOT) -> dict[str, Any]:
    prompts = {SINGLE: {"template_id": SINGLE_PROMPT_TEMPLATE_ID,
                        "sha256": SINGLE_PROMPT_TEMPLATE_SHA256}}
    for condition in CONDITIONS:
        for part in (condition.screen, condition.verifier):
            if part is not None:
                prompts[part.name] = {"template_id": part.template_id, "sha256": part.sha256}
    return {
        "freeze_id": FREEZE_ID,
        "frozen_on": FROZEN_ON,
        "data": {"path": "data/extension/test", **data_fingerprint(load_extension(test_root))},
        "model": {
            "model_id": DEFAULT_MODEL_ID, "revision": MODEL_REVISION, "quantization": "none",
            "dtype": "float16", "temperature": 0.0, "do_sample": False, "max_new_tokens": 128,
            "seed": DEFAULT_SEED, "max_attempts": 1,
            "screen_max_new_tokens": {
                c.screen.name: c.screen.max_new_tokens for c in CONDITIONS if c.screen},
            "runtime": "Kaggle NvidiaTeslaT4 (2 x Tesla T4), device_map=auto",
        },
        "prompts": prompts,
        "conditions": {c.name: c.role for c in CONDITIONS},
        "analysis": {
            "primary_metric": "mean of nine Appendix D policy-specific F1 scores",
            "h1": f"F1({PRIMARY}) - F1({BASELINE}); paired bootstrap over requests, 10000 "
                  "resamples, seed 484654; GO if 95% CI low > -0.05, FAIL if CI high <= -0.05, "
                  "otherwise INCONCLUSIVE",
            "h2": f"GO if 1 - calls({PRIMARY}) / calls({BASELINE}) >= 0.50 on measured ledgers",
            "overall": "SUPPORTED requires H1 GO and H2 GO",
            "latency": "wall-clock seconds per request, end to end, conditions interleaved",
            "unparsed_verdict": "counts as not violated and is reported",
            "invalid_screen": "falls back to all nine policies",
            "other_comparisons": "descriptive",
            "scoring": "only after the team confirms the labels; corrected labels are reported",
        },
        "frozen_source_sha256": {n: _file_sha256(PACKAGE_ROOT / n) for n in sorted(FROZEN_FILES)},
    }


def verify_manifest(path: str | Path = DEFAULT_MANIFEST_PATH,
                    test_root: Path = DEFAULT_TEST_ROOT) -> dict[str, Any]:
    observed = json.loads(Path(path).read_text(encoding="utf-8"))
    diffs = _differences(build_manifest(test_root), observed)
    if diffs:
        raise FreezeError("freeze-v2 does not match the code or data:\n  " + "\n  ".join(diffs))
    return observed


def run_condition(condition: Condition, dataset: BenchmarkDataset, record: DatasetRecord,
                  backend: InstrumentedBackend) -> dict[str, Any]:
    """Run one condition on one request and time it end to end."""

    by_id: dict[int, Policy] = {p.policy_id: p for p in dataset.policies}
    request = record.to_inference_request()
    row: dict[str, Any] = {"source_file": record.source_file, "source_index": record.source_index,
                           "request_id": record.request_id, "screen_valid": None, "labels": None}
    first_call = len(backend.ledger.records)
    started = perf_counter()
    if condition.verifier is None:
        prediction = run_single_prompting(
            dataset, backend=backend, records=(record,)).predictions[0]
        row["predicted"] = list(prediction.predicted_policy_ids)
        row["failed"] = [] if prediction.status == "ok" else list(POLICY_IDS)
        row["checked"] = list(POLICY_IDS)
    else:
        version, checked = condition.verifier, tuple(POLICY_IDS)
        fallback_used, fallback_type = False, None
        if condition.screen is not None:
            screen = condition.screen
            decision = run_screening(
                backend=backend, request=request,
                prompt=screen.render(request.text, dataset.policies),
                prompt_template=screen.template_id, method=MethodName.ACTION_AWARE_SCREENING,
                system_prompt=screen.system_prompt, max_new_tokens=screen.max_new_tokens,
                parser=screen.parser)
            checked = decision.candidate_ids
            fallback_used, fallback_type = decision.fallback_used, decision.fallback_type
            row["screen_valid"] = decision.valid
            row["labels"] = [[r.policy_id, r.label.value] for r in decision.routes]
        verifier = SequentialBothVerifier(
            backend=backend, prompt_template=version.template_id,
            system_prompt=version.system_prompt, verdict_parser=version.parser,
            prompt_builder=lambda text, policy_id: version.render(text, by_id[policy_id]))
        row["predicted"], row["failed"], _ = _verify_each(
            verifier, request, checked, max_attempts=1,
            fallback_used=fallback_used, fallback_type=fallback_type)
        row["checked"] = list(checked)
    row["wall_seconds"] = perf_counter() - started
    row["calls"] = len(backend.ledger.records) - first_call
    return row


def run_heldout(dataset: BenchmarkDataset, records: Sequence[DatasetRecord],
                backend_factory: Callable[[], InstrumentedBackend], output_dir: Path,
                progress: Callable[[str], None], partial_dir: Path | None = None) -> dict[str, Any]:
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
            row = run_condition(condition, dataset, record, backends[condition.name])
            rows[condition.name].append(row)
            if partial_dir is not None:
                with (partial_dir / f"{condition.name}.jsonl").open("a", encoding="utf-8") as out:
                    out.write(json.dumps(row) + "\n")
        progress(f"held-out {index + 1}/{len(records)}")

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
    return {"requests": len(records), "costs": costs}


def cost_lines(summary: dict[str, Any]) -> list[str]:
    lines = ["", "## Held-out extension test (90 requests)", "",
             "Quality scores are withheld until the team confirms the labels.", "",
             "| Condition | Calls | Calls/request | Output tokens | s/request (mean / median) "
             "| Unparsed verdicts | Invalid screens |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, c in summary["costs"].items():
        lines.append(f"| {name} | {c['calls']} | {c['calls_per_request']:.2f} "
                     f"| {c['output_tokens']} | {c['mean_wall_seconds']:.2f} / "
                     f"{c['median_wall_seconds']:.2f} | {c['unparsed_verdicts']} "
                     f"| {c['invalid_screens']} |")
    return lines


def score(artifacts: Path, records: Sequence[DatasetRecord], manifest: dict[str, Any],
          *, n_resamples: int = 10_000) -> dict[str, Any]:
    """Join stored outputs with confirmed labels and apply the frozen rules."""

    data = data_fingerprint(records)
    if data["texts_sha256"] != manifest["data"]["texts_sha256"]:
        raise FreezeError("request texts differ from the frozen test split")
    keys = [(r.source_file, r.source_index) for r in records]
    gold = [sorted(r.gold_violated_policy_ids) for r in records]
    run = json.loads((artifacts / "summary.json").read_text(encoding="utf-8"))
    predicted: dict[str, list[list[int]]] = {}
    conditions: dict[str, Any] = {}
    for condition in CONDITIONS:
        stored = json.loads(
            (artifacts / condition.name / "predictions.json").read_text(encoding="utf-8"))
        by_key = {(r["source_file"], r["source_index"]): r for r in stored}
        if set(by_key) != set(keys) or len(stored) != len(keys):
            raise FreezeError(f"{condition.name}: stored outputs do not match the test split")
        rows = [by_key[k] for k in keys]
        predicted[condition.name] = [sorted(r["predicted"]) for r in rows]
        report = evaluate(gold, predicted[condition.name])
        conditions[condition.name] = {
            "role": condition.role,
            "mean_policy_f1": report.policy.mean_f1,
            "per_policy_f1": {str(p.policy_id): p.f1 for p in report.policy.policies},
            "exact_match": report.requests.exact_match_accuracy,
            "compliant_recall": report.requests.compliant_recall,
            "gold_detected": report.requests.gold_policy_detected,
            "violating": sum(bool(g) for g in gold),
            "false_alarms": sum(len(set(p) - set(g))
                                for p, g in zip(predicted[condition.name], gold)),
            "gold_kept_by_screen": sum(bool(g) and set(g) <= set(r["checked"])
                                       for g, r in zip(gold, rows)) if condition.screen else None,
            **run["costs"][condition.name],
        }
    comparisons: dict[str, Any] = {}
    for name, baseline in COMPARISONS:
        h1 = decide_h1_bootstrap(paired_bootstrap_delta_f1(
            gold, predicted[name], predicted[baseline], n_resamples=n_resamples))
        h2 = decide_h2(1 - conditions[name]["calls"] / conditions[baseline]["calls"])
        comparisons[name] = {
            "baseline": baseline, "decides_hypotheses": name == PRIMARY,
            "delta_f1": h1.point_estimate, "ci_low": h1.confidence_low,
            "ci_high": h1.confidence_high, "h1": h1.status.value,
            "call_reduction": h2.call_reduction, "h2": h2.status.value,
        }
    statuses = (comparisons[PRIMARY]["h1"], comparisons[PRIMARY]["h2"])
    overall = ("SUPPORTED" if statuses == ("GO", "GO") else
               "INCONCLUSIVE" if statuses == ("INCONCLUSIVE", "GO") else "NOT SUPPORTED")
    return {"stage": "ext-test-score", "freeze_id": manifest["freeze_id"],
            "manifest_sha256": manifest_sha256(manifest),
            "labels_as_frozen": data["labels_sha256"] == manifest["data"]["labels_sha256"],
            "requests": len(records), "conditions": conditions, "comparisons": comparisons,
            "overall": overall}


def score_lines(result: dict[str, Any]) -> list[str]:
    lines = [f"# Held-out extension test: {result['overall']}", "",
             f"- Freeze `{result['freeze_id']}` (`{result['manifest_sha256']}`)",
             f"- Labels confirmed by: {result.get('labels_confirmed_by', 'n/a')}; "
             f"identical to the frozen labels: `{result['labels_as_frozen']}`", "",
             "| Condition | Mean F1 | Exact match | Compliant recall | Gold detected "
             "| False alarms | Calls/request | s/request |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, c in result["conditions"].items():
        lines.append(f"| {name} | {c['mean_policy_f1']:.3f} | {c['exact_match']:.3f} "
                     f"| {c['compliant_recall']:.3f} | {c['gold_detected']}/{c['violating']} "
                     f"| {c['false_alarms']} | {c['calls_per_request']:.2f} "
                     f"| {c['mean_wall_seconds']:.2f} |")
    lines += ["", "| Comparison | Delta F1 [95% CI] | H1 | Fewer calls | H2 | Role |",
              "| --- | --- | --- | ---: | --- | --- |"]
    for name, c in result["comparisons"].items():
        lines.append(f"| {name} vs {c['baseline']} | {c['delta_f1']:+.3f} "
                     f"[{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] | {c['h1']} "
                     f"| {c['call_reduction']:.1%} | {c['h2']} "
                     f"| {'decides H1 and H2' if c['decides_hypotheses'] else 'descriptive'} |")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("freeze", "verify", "run-test", "score"):
        command = sub.add_parser(name)
        command.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
        command.add_argument("--test-root", type=Path, default=DEFAULT_TEST_ROOT)
    run = sub.choices["run-test"]
    run.add_argument("--data-root", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--partial-dir", type=Path, default=None)
    run.add_argument("--raw-response-file", type=Path, default=None)
    run.add_argument("--code-commit", required=True)
    run.add_argument("--confirm-locked-test", action="store_true")
    scoring = sub.choices["score"]
    scoring.add_argument("--artifacts", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--labels-confirmed-by", required=True)
    args = parser.parse_args(argv)

    if args.command == "score":
        # Labels may be corrected before scoring; texts must match the manifest.
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        result = score(args.artifacts, load_extension(args.test_root), manifest)
        result["labels_confirmed_by"] = args.labels_confirmed_by
        _write_json(args.output.with_suffix(".json"), result)
        text = "\n".join(score_lines(result)) + "\n"
        args.output.with_suffix(".md").write_text(text, encoding="utf-8", newline="\n")
        print(text)
        return 0
    if args.command == "freeze":
        if args.manifest.exists():
            raise SystemExit(f"{args.manifest} exists; a frozen manifest is never overwritten")
        args.manifest.write_text(
            json.dumps(build_manifest(args.test_root), indent=2, sort_keys=True) + "\n",
            encoding="utf-8", newline="\n")
    if args.command == "run-test" and not args.confirm_locked_test:
        raise SystemExit("refusing to run the held-out test without --confirm-locked-test")
    manifest = verify_manifest(args.manifest, args.test_root)
    if args.command in ("freeze", "verify"):
        print(manifest_sha256(manifest))
        return 0

    _require_new_output_dir(args.output_dir)
    _verify_benchmark_files(args.data_root)
    dataset = load_benchmark(args.data_root, strict_counts=True)
    records = load_extension(args.test_root)
    model = manifest["model"]
    model_backend, raw_backend, settings, code_commit = _load_real_backend(argparse.Namespace(
        code_commit=args.code_commit, model_revision=model["revision"],
        model_id=model["model_id"], quantization=model["quantization"], dtype=model["dtype"],
        max_new_tokens=model["max_new_tokens"], seed=model["seed"], data_root=args.data_root,
        raw_response_file=args.raw_response_file))
    summary = run_heldout(
        dataset, records, lambda: InstrumentedBackend(raw_backend, settings, CallLedger()),
        args.output_dir, _progress_to_stderr, args.partial_dir)
    summary.update(
        stage="ext-test", classification="extension_heldout_test", locked_test_used=False,
        code_commit=code_commit,
        freeze={"freeze_id": manifest["freeze_id"], "manifest_sha256": manifest_sha256(manifest)})
    summary["report_lines"] = cost_lines(summary)
    _write_json(args.output_dir / "run_metadata.json", {"model": model_backend.metadata.to_dict()})
    _write_json(args.output_dir / "summary.json", summary)
    print("\n".join(summary["report_lines"]))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
