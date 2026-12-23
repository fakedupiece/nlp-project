"""Reproduce every dev and test result table with 95% bootstrap intervals.

    python scripts/reproduce_results.py

Needs only Python >= 3.11 and this repository: no GPU, model, token, raw run or
package install. Input is results/predictions/predictions.json: predicted policy
IDs, gold labels, screen decisions, call counts and call seconds exported from the
stored runs (no request text, no raw model output). The script exits with an
error if a recomputed value differs from a committed score file.

Intervals use the project's frozen bootstrap: 10,000 request resamples,
random.Random(484654), 95% percentile interval. All systems of one data split
share the draws, so a difference is the paired interval of
rulegate.bootstrap.paired_bootstrap_delta_f1.

Maintainers rebuild the input file from the local raw runs with
    python scripts/reproduce_results.py --export results/dev/runs/kaggle
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from rulegate.bootstrap import _percentile  # noqa: E402
from rulegate.metrics import evaluate  # noqa: E402
from system_ci import POLICIES, _contributions, _mean_f1  # noqa: E402

DATA = ROOT / "results/predictions/predictions.json"
OUTPUT = ROOT / "results/report_stats/all_results"
RESAMPLES, SEED = 10_000, 484654

RUNS = {
    "design": "20261111T161052Z-stage3-design-9469a85c",
    "design_v3": "20261111T164456Z-run-design-d5bcd515",
    "bench": "20261111T175000Z-locked-test-3630ff75",
    "dev1": "20261220T142222Z-ext-dev-f0854857",
    "dev2": "20261220T154030Z-ext-dev-2-a1eef9a1",
    "dev3": "20261220T181105Z-ext-dev-3-1029f1bd",
    "heldout": "20261220T201404Z-ext-test-12ad4b55",
    "rerun": "20261221T085633Z-bench-explore-2f2986d5",
}
PHASE1 = {"Full V2": "full_sequential_both", "RuleGate v1 + V2": "action_aware_screening",
          "Plain v1 + V2": "plain_screening", "Single Prompting": "single_prompting"}
FREEZE2 = {"Full V2.3": "full_v2_3", "RuleGate v4 + V2.3": "rulegate_v4_v2_3",
           "RuleGate v3 + V2.3": "ablation_v3_v2_3", "Single Prompting": "single_prompting"}
OLD_ON_HELDOUT = {"Full V2": "old_full_v2", "RuleGate v1 + V2": "old_rulegate_v1_v2"}
SCREENS = {"v1": "screen_v1", "compact v2": "screen_compact_v2",
           "compact v3": "screen_compact_v3", "compact v4": "screen_compact_v4"}
VERIFIERS = {"V2": "verifier_v2", "V2.1": "verifier_v2_1", "V2.2": "verifier_v2_2",
             "V2.3": "verifier_v2_3"}
TITLES = {
    "heldout": "Test 2: held-out extension test (90 requests, freeze-v2, confirmatory)",
    "bench": "Test 1: benchmark (225 requests, freeze-v1, confirmatory)",
    "rerun": "Test 1 rerun: benchmark (225 requests, freeze-v2, exploratory)",
    "design": "Dev 1: benchmark design split (18 requests)",
    "extdev": "Dev 2: extension development split (90 requests, used in three rounds)",
}

# Extra paired differences that the report or slides mention. Descriptive: none of them
# was a pre-registered test.
PAIRS = {
    "heldout": [("RuleGate v4 + V2.3", "RuleGate v3 + V2.3"),
                ("RuleGate v4 + V2.3", "Single Prompting"), ("Full V2.3", "Full V2")],
    "bench": [("RuleGate v1 + V2", "Single Prompting")],
    "rerun": [("RuleGate v4 + V2.3", "RuleGate v3 + V2.3"),
              ("RuleGate v4 + V2.3", "Single Prompting")],
    "design": [("Full literal V3 (rejected)", "Full V2")],
    "extdev": [("Full V2.1", "Full V2"), ("Full V2.2", "Full V2"), ("Full V2.3", "Full V2"),
               ("Full V2.3", "Full V2.2"), ("compact v4 + V2.3", "compact v3 + V2.3"),
               ("compact v4 + V2.3", "Single Prompting")],
}


# ---------------------------------------------------------------- export (local only)

def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _seconds(path: Path) -> dict[tuple[str, int | None], float]:
    out: dict = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        k = (c["request_id"], c["policy_id"])
        out[k] = out.get(k, 0.0) + c["elapsed_seconds"]
    return out


def export(raw_root: Path) -> dict:
    """Copy IDs, labels, counts and seconds out of the raw runs; never any text."""

    sources: dict[str, str] = {}

    def art(run: str) -> Path:
        return raw_root / RUNS[run] / "output/rulegate/artifacts"

    def load(path: Path):
        sources[path.relative_to(raw_root).as_posix()] = hashlib.sha256(
            path.read_bytes()).hexdigest()
        return _read(path)

    def index(run: str, name: str) -> dict:
        return {r["request_id"]: ((Path(r["source_file"]).name, r["source_index"]),
                                  sorted(r["gold_violated_policy_ids"]))
                for r in load(art(run) / name)}

    def by_id(run: str, preds: str, calls: str, ids: list[str]) -> dict:
        rows = {r["request_id"]: r for r in load(art(run) / preds)}
        secs, n_calls = Counter(), Counter()
        for line in (art(run) / calls).read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            secs[c["request_id"]] += c["elapsed_seconds"]
            n_calls[c["request_id"]] += 1
        system = {"predicted": [sorted(rows[i]["predicted_policy_ids"]) for i in ids],
                  "calls": [n_calls[i] for i in ids],
                  "seconds": [round(secs[i], 4) for i in ids]}
        if any(rows[i].get("screen_valid") is not None for i in ids):
            system["checked"] = [sorted(rows[i]["checked_policy_ids"]) for i in ids]
        return system

    splits: dict = {}

    # Phase 1 runs: request order is the order of the trusted index.
    for split, run, name in (("design", "design", "trusted_design_index.json"),
                             ("bench", "bench", "trusted_test_index.json")):
        idx = index(run, name)
        ids = list(idx)
        splits[split] = {
            "requests": [[*idx[i][0], idx[i][1]] for i in ids],
            "systems": {label: by_id(run, f"{folder}/predictions.json",
                                     f"{folder}/calls.jsonl", ids)
                        for label, folder in PHASE1.items()}}
    idx = index("design_v3", "trusted_design_index.json")
    by_key = {key: i for i, (key, _) in idx.items()}
    ids = [by_key[(f, n)] for f, n, _ in splits["design"]["requests"]]
    splits["design"]["systems"]["Full literal V3 (rejected)"] = by_id(
        "design_v3", "full_sequential_predictions.json", "full_sequential_calls.jsonl", ids)

    # Freeze-v2 runs: rows carry source file, index, calls and wall-clock seconds.
    def freeze2(run: str, folder: str, requests: list) -> dict:
        rows = {(Path(r["source_file"]).name, r["source_index"]): r
                for r in load(art(run) / folder / "predictions.json")}
        rows = [rows[(f, n)] for f, n, _ in requests]
        system = {"predicted": [sorted(r["predicted"]) for r in rows],
                  "calls": [r["calls"] for r in rows],
                  "seconds": [round(r["wall_seconds"], 4) for r in rows]}
        if any(r["labels"] for r in rows):
            system["checked"] = [sorted(r["checked"]) for r in rows]
        return system

    splits["rerun"] = {"requests": splits["bench"]["requests"], "systems": {
        label: freeze2("rerun", folder, splits["bench"]["requests"])
        for label, folder in FREEZE2.items()}}

    from rulegate.ext import load_extension
    requests = [[Path(r.source_file).name, r.source_index, sorted(r.gold_violated_policy_ids)]
                for r in load_extension(ROOT / "data/extension/test")]
    splits["heldout"] = {"requests": requests, "systems": {
        label: freeze2("heldout", folder, requests)
        for label, folder in {**FREEZE2, **OLD_ON_HELDOUT}.items()}}

    # Extension development: single screens and verifiers, combined at run time.
    gold: dict = {}
    parts: dict = {}
    for run in ("dev1", "dev2", "dev3"):
        idx = index(run, "trusted_index.json")
        for key, labels in idx.values():
            if gold.setdefault(key, labels) != labels:
                raise SystemExit(f"gold labels differ between rounds: {key}")
        for path in sorted(art(run).glob("*/predictions.json")):
            secs = _seconds(path.parent / "calls.jsonl")
            rows = {}
            for r in load(path):
                i = r["request_id"]
                if "candidates" in r or path.parent.name == "single_prompting":
                    s = round(secs[(i, None)], 4)
                else:
                    s = [round(secs[(i, p)], 4) for p in POLICIES]
                rows[idx[i][0]] = (sorted(r.get("candidates", r.get("predicted"))), s)
            parts[path.parent.name] = rows
    keys = sorted(gold)
    splits["extdev"] = {"requests": [[*k, gold[k]] for k in keys], "components": {
        name: {"policies": [rows[k][0] for k in keys], "seconds": [rows[k][1] for k in keys]}
        for name, rows in parts.items()}}
    return {"about": "Exported by scripts/reproduce_results.py --export. Policy IDs, labels, "
                     "call counts and seconds only; no request text or model output.",
            "runs": RUNS, "source_sha256": sources, "splits": splits}


def write_data(data: dict) -> None:
    """One request-level list per line, so the file stays reviewable."""

    def dump(value, depth: int) -> str:
        if isinstance(value, dict):
            pad = "  " * (depth + 1)
            body = ",\n".join(f"{pad}{json.dumps(k)}: {dump(v, depth + 1)}"
                              for k, v in value.items())
            return "{\n" + body + "\n" + "  " * depth + "}"
        return json.dumps(value, separators=(",", ":"))

    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(dump(data, 0) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- recompute

def compose_dev(split: dict) -> dict:
    """Every screen with every verifier (same rule as scripts/compose_ext_dev.py)."""

    parts, n = split["components"], len(split["requests"])
    single = parts["single_prompting"]
    systems = {"Single Prompting": {"predicted": single["policies"], "calls": [1] * n,
                                    "seconds": single["seconds"]}}
    for v_label, v_name in VERIFIERS.items():
        v = parts[v_name]
        systems[f"Full {v_label}"] = {"predicted": v["policies"], "calls": [9] * n,
                                      "seconds": [sum(s) for s in v["seconds"]]}
        for s_label, s_name in SCREENS.items():
            s = parts[s_name]
            systems[f"{s_label} + {v_label}"] = {
                "predicted": [sorted(set(p) & set(k))
                              for p, k in zip(v["policies"], s["policies"])],
                "calls": [1 + len(k) for k in s["policies"]],
                "seconds": [t + sum(vt[p - 1] for p in k) for t, vt, k in
                            zip(s["seconds"], v["seconds"], s["policies"])],
                "checked": s["policies"]}
    return systems


def baseline_of(name: str) -> str | None:
    """The full system with the same verifier; None for baselines and references."""

    return f"Full {name.split(' + ')[1]}" if " + " in name else None


def error_category(gold: list[int], predicted: list[int], checked: list[int]) -> str | None:
    g, p = set(gold), set(predicted)
    if g == p:
        return None
    if not g:
        return "D compliant flagged"
    if not p:
        return ("B2 missed: verifier rejected gold" if g <= set(checked)
                else "B1 missed: screen dropped gold")
    if g <= p:
        return "A1 gold + one extra" if len(p - g) == 1 else "A2 gold + two or more extra"
    return "C wrong policy only"


def score(gold: list[list[int]], systems: dict, n_resamples: int = RESAMPLES,
          pairs: list[tuple[str, str]] = ()) -> tuple[dict, list[dict]]:
    n = len(gold)
    contrib = {s: [_contributions(g, p) for g, p in zip(gold, v["predicted"], strict=True)]
               for s, v in systems.items()}
    samples: dict[str, list[float]] = {s: [] for s in systems}
    rng = random.Random(SEED)
    for _ in range(n_resamples):
        draw = Counter(rng.randrange(n) for _ in range(n)).items()
        for s, rows in contrib.items():
            num, den = dict.fromkeys(POLICIES, 0), dict.fromkeys(POLICIES, 0)
            for k, times in draw:
                for i, a, b in rows[k]:
                    num[i] += a * times
                    den[i] += b * times
            samples[s].append(_mean_f1(num, den))

    def interval(values: list[float]) -> list[float]:
        values = sorted(values)
        return [_percentile(values, 0.025), _percentile(values, 0.975)]

    out = {}
    for s, v in systems.items():
        report = evaluate(gold, v["predicted"])
        checked = v.get("checked")
        errors = Counter(filter(None, (
            error_category(g, p, c) for g, p, c in
            zip(gold, v["predicted"], checked or [list(POLICIES)] * n))))
        row = {
            "f1": report.policy.mean_f1, "f1_ci": interval(samples[s]),
            "exact_match": report.requests.exact_match_accuracy,
            "compliant_recall": report.requests.compliant_recall,
            "gold_detected": report.requests.gold_policy_detected,
            "false_alarms": sum(len(set(p) - set(g)) for g, p in zip(gold, v["predicted"])),
            "gold_kept": None if checked is None else sum(
                bool(g) and set(g) <= set(c) for g, c in zip(gold, checked)),
            "total_calls": sum(v["calls"]), "calls_per_request": sum(v["calls"]) / n,
            "seconds_per_request": sum(v["seconds"]) / n,
            "errors": dict(sorted(errors.items()))}
        base = baseline_of(s)
        if base in systems:
            row |= {"baseline": base,
                    "delta_f1": row["f1"] - evaluate(gold, systems[base]["predicted"]).policy.mean_f1,
                    "delta_ci": interval([a - b for a, b in zip(samples[s], samples[base])]),
                    "call_reduction": 1 - sum(v["calls"]) / sum(systems[base]["calls"])}
        out[s] = row
    extra = [{"system": a, "against": b, "delta_f1": out[a]["f1"] - out[b]["f1"],
              "delta_ci": interval([x - y for x, y in zip(samples[a], samples[b])])}
             for a, b in pairs]
    return out, extra


def recompute(data: dict, n_resamples: int = RESAMPLES) -> dict:
    result = {}
    for split in TITLES:
        block = data["splits"][split]
        gold = [r[2] for r in block["requests"]]
        systems = block.get("systems") or compose_dev(block)
        rows, extra = score(gold, systems, n_resamples, PAIRS[split])
        result[split] = {"requests": len(gold), "violating": sum(map(bool, gold)),
                         "systems": rows, "other_pairs": extra}
    return result


# ---------------------------------------------------------------- check and print

def check(result: dict) -> list[str]:
    """Compare with the score files committed when each run was scored."""

    problems: list[str] = []
    compared = 0

    def same(where: str, new: float, old: float) -> None:
        nonlocal compared
        compared += 1
        if abs(new - old) > 1e-9:
            problems.append(f"{where}: recomputed {new!r}, committed {old!r}")

    held = _read(ROOT / "results/extension_test" / f"{RUNS['heldout']}-score.json")
    for label, name in {**FREEZE2, **OLD_ON_HELDOUT}.items():
        new, old = result["heldout"]["systems"][label], held["conditions"][name]
        for a, b in (("f1", "mean_policy_f1"), ("exact_match", "exact_match"),
                     ("compliant_recall", "compliant_recall"), ("gold_detected", "gold_detected"),
                     ("false_alarms", "false_alarms"), ("total_calls", "calls")):
            same(f"heldout {label} {a}", new[a], old[b])
        if name in held["comparisons"]:
            c = held["comparisons"][name]
            same(f"heldout {label} delta", new["delta_f1"], c["delta_f1"])
            same(f"heldout {label} delta low", new["delta_ci"][0], c["ci_low"])
            same(f"heldout {label} delta high", new["delta_ci"][1], c["ci_high"])
            same(f"heldout {label} call reduction", new["call_reduction"], c["call_reduction"])
    ci = _read(ROOT / "results/report_stats/system_ci.json")
    for split, block, names in (
            ("heldout", "heldout_90", {**FREEZE2, **OLD_ON_HELDOUT}),
            ("rerun", "benchmark_225", FREEZE2),
            ("bench", "benchmark_225", {
                "Full V2": "old_full_v2", "RuleGate v1 + V2": "old_rulegate_v1_v2",
                "Plain v1 + V2": "old_plain_v1_v2", "Single Prompting": "old_single_prompting"})):
        for label, name in names.items():
            new, old = result[split]["systems"][label], ci[block][name]
            same(f"{split} {label} f1", new["f1"], old["mean_policy_f1"])
            same(f"{split} {label} low", new["f1_ci"][0], old["ci_low"])
            same(f"{split} {label} high", new["f1_ci"][1], old["ci_high"])
    print(f"Check against committed score files: {compared - len(problems)}/{compared} "
          f"values identical.")
    return problems


def tables(result: dict) -> list[str]:
    lines = ["# All development and test results", "",
             "Generated by `python scripts/reproduce_results.py` from stored predictions. "
             "Intervals: 95% percentile bootstrap over requests, 10,000 resamples, seed 484654. "
             "Delta F1 is paired, against all nine policies with the same verifier.", ""]
    for split, title in TITLES.items():
        block = result[split]
        lines += [f"## {title}", "",
                  "| System | Mean F1 [95% CI] | Delta F1 vs matched full [95% CI] | Exact match "
                  "| Compliant recall | Gold kept by screen | Gold detected | False alarms "
                  "| Calls/req | Fewer calls | s/req |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name, r in block["systems"].items():
            v = block["violating"]
            delta = fewer = "-"
            if "baseline" in r:
                lo, hi = r["delta_ci"]
                delta = f"{r['delta_f1']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                fewer = f"{r['call_reduction']:.1%}"
            kept = "-" if r["gold_kept"] is None else f"{r['gold_kept']}/{v}"
            lines.append(
                f"| {name} | {r['f1']:.3f} [{r['f1_ci'][0]:.3f}, {r['f1_ci'][1]:.3f}] | {delta} "
                f"| {r['exact_match']:.3f} | {r['compliant_recall']:.3f} | {kept} "
                f"| {r['gold_detected']}/{v} | {r['false_alarms']} | {r['calls_per_request']:.2f} "
                f"| {fewer} | {r['seconds_per_request']:.2f} |")
        lines += ["", "| Other paired difference (descriptive) | Delta F1 [95% CI] |",
                  "| --- | --- |"]
        for x in block["other_pairs"]:
            lo, hi = x["delta_ci"]
            lines.append(f"| {x['system']} vs {x['against']} "
                         f"| {x['delta_f1']:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        lines.append("")
    lines += ["Seconds are end-to-end wall time in the two freeze-v2 runs and summed model-call "
              "time in the others. Dev 2 screened rows combine a stored screen run with a stored "
              "verifier run, so they are not end-to-end measurements.", ""]
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--export", type=Path, metavar="RAW_ROOT",
                        help="rebuild the prediction file from local raw runs, then recompute")
    args = parser.parse_args()
    if args.export:
        write_data(export(args.export))
    result = recompute(_read(DATA))
    text = "\n".join(tables(result))
    OUTPUT.with_suffix(".md").write_text(text, encoding="utf-8", newline="\n")
    OUTPUT.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n",
                                           encoding="utf-8", newline="\n")
    print(text)
    problems = check(result)
    for p in problems:
        print("MISMATCH", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
