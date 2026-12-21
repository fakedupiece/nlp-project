"""Per-system 95% bootstrap intervals for mean policy F1 (descriptive).

Uses stored predictions only; no model calls. Same resampling as the paired H1
bootstrap (request indices drawn with random.Random(484654).randrange, 10,000
replicates, percentile interval), applied to each system on its own. All systems
of one test set share the same draws.

Usage:
  PYTHONPATH=src python scripts/system_ci.py --heldout <ext-test artifacts> \
      --ext-test-root data/extension/test --bench-new <bench-explore artifacts> \
      --bench-old <freeze-v1 locked-test artifacts> --output results/report_stats/system_ci
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from rulegate.bootstrap import _percentile
from rulegate.ext import load_extension
from rulegate.metrics import evaluate

POLICIES = tuple(range(1, 10))
HELDOUT = ("full_v2_3", "rulegate_v4_v2_3", "ablation_v3_v2_3", "single_prompting",
           "old_full_v2", "old_rulegate_v1_v2")
OLD = {"old_full_v2": "full_sequential_both", "old_rulegate_v1_v2": "action_aware_screening",
       "old_plain_v1_v2": "plain_screening", "old_single_prompting": "single_prompting"}
NEW = ("full_v2_3", "rulegate_v4_v2_3", "ablation_v3_v2_3", "single_prompting")


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _contributions(gold: list[int], predicted: list[int]) -> list[tuple[int, int, int]]:
    """Sparse Appendix D contributions: (policy, numerator part, denominator part)."""

    out = []
    g, p = set(gold), set(predicted)
    for i in POLICIES:
        if i in g:
            tp = int(i in p)
            fn = int(not p)
            fn_star = int(bool(p) and any(o != i for o in p))
            out.append((i, 2 * tp, 2 * tp + fn + fn_star))
        elif i in p:
            out.append((i, 0, 1))
    return out


def _mean_f1(num: dict[int, int], den: dict[int, int]) -> float:
    return sum((num[i] / den[i]) if den[i] else 0.0 for i in POLICIES) / len(POLICIES)


def intervals(gold: list[list[int]], systems: dict[str, list[list[int]]],
              n_resamples: int = 10_000, seed: int = 484654) -> dict[str, dict]:
    n = len(gold)
    contrib = {s: [_contributions(g, p) for g, p in zip(gold, preds)]
               for s, preds in systems.items()}
    samples: dict[str, list[float]] = {s: [] for s in systems}
    rng = random.Random(seed)
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        for s, rows in contrib.items():
            num = dict.fromkeys(POLICIES, 0)
            den = dict.fromkeys(POLICIES, 0)
            for k in idx:
                for i, a, b in rows[k]:
                    num[i] += a
                    den[i] += b
            samples[s].append(_mean_f1(num, den))
    result = {}
    for s, preds in systems.items():
        point = evaluate(gold, preds).policy.mean_f1
        vals = sorted(samples[s])
        mean = sum(vals) / len(vals)
        sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        result[s] = {"mean_policy_f1": point, "ci_low": _percentile(vals, 0.025),
                     "ci_high": _percentile(vals, 0.975), "bootstrap_sd": sd}
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--ext-test-root", type=Path, required=True)
    ap.add_argument("--bench-new", type=Path, required=True)
    ap.add_argument("--bench-old", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    records = load_extension(args.ext_test_root)
    keys = [(r.source_file, r.source_index) for r in records]
    gold = [sorted(r.gold_violated_policy_ids) for r in records]
    systems = {}
    for name in HELDOUT:
        by_key = {(r["source_file"], r["source_index"]): sorted(r["predicted"])
                  for r in _load(args.heldout / name / "predictions.json")}
        systems[name] = [by_key[k] for k in keys]
    heldout = intervals(gold, systems)

    index = {r["request_id"]: r for r in _load(args.bench_old / "trusted_test_index.json")}
    bkeys = [(r["source_file"], r["source_index"]) for r in index.values()]
    bgold = [sorted(r["gold_violated_policy_ids"]) for r in index.values()]
    bsys = {}
    for name, folder in OLD.items():
        by_key = {(index[r["request_id"]]["source_file"], index[r["request_id"]]["source_index"]):
                  sorted(r["predicted_policy_ids"])
                  for r in _load(args.bench_old / folder / "predictions.json")}
        bsys[name] = [by_key[k] for k in bkeys]
    for name in NEW:
        by_key = {(r["source_file"], r["source_index"]): sorted(r["predicted"])
                  for r in _load(args.bench_new / name / "predictions.json")}
        bsys[name] = [by_key[k] for k in bkeys]
    bench = intervals(bgold, bsys)

    out = {"heldout_90": heldout, "benchmark_225": bench}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n",
                                                encoding="utf-8", newline="\n")
    lines = ["# Per-system 95% bootstrap intervals (descriptive)", "",
             "Percentile bootstrap over requests, 10,000 replicates, seed 484654.", ""]
    for title, block in (("Held-out test (90)", heldout), ("Benchmark (225)", bench)):
        lines += [f"## {title}", "", "| System | Mean F1 | 95% CI | Bootstrap SD |",
                  "| --- | ---: | --- | ---: |"]
        for s, v in block.items():
            lines.append(f"| {s} | {v['mean_policy_f1']:.3f} | [{v['ci_low']:.3f}, "
                         f"{v['ci_high']:.3f}] | {v['bootstrap_sd']:.3f} |")
        lines.append("")
    args.output.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
