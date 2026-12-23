# RuleGate

RuleGate evaluates a fixed architecture for policy-compliance screening:

`one conservative all-policy screen -> unchanged Cisneros Sequential Prompting with Both verifier for retained policies`

The screener routes every policy as `POSSIBLE`, `UNCERTAIN`, or `EXCLUDE`.
`POSSIBLE` and `UNCERTAIN` policies are verified; invalid screens fall back to
all nine policies. Candidate counts are adaptive. This project does not implement
BM25, dense retrieval, RRF, similarity ranking, or fixed Top-k selection.

## Reproduce the results

One command recomputes every dev and test table with 95% bootstrap intervals and
checks the test values against the committed score files. It needs only Python 3.11 or
newer: no GPU, model, token or package install.

```bash
git clone -b stage2-kaggle-loop https://github.com/fakedupiece/nlp-project.git
cd nlp-project
python scripts/reproduce_results.py
```

It reads [results/predictions/predictions.json](results/predictions/README.md) and writes
[all_results.md](results/report_stats/all_results.md). This recomputes scores from
stored predictions; it does not run the model again.

**Final results.** Held-out extension test (90 requests, freeze-v2): RuleGate F1 0.416
vs 0.354 for the matched baseline, 57.2% fewer calls, both hypotheses pass. Original
benchmark (225 requests): quality is kept but calls fall by only 41.0% (freeze-v1,
confirmatory) and 44.3% (freeze-v2, exploratory), so H2 fails there.

## Status up to the first locked test

Stage 0/1 is complete. **Stage 2 is GO** (2026-11-11): Single Prompting and
Full Sequential Prompting with Both ran on the 18 design requests with
Llama-3.1-8B-Instruct on Kaggle (float16, 2 x T4) and passed every check of
`rulegate.stage2_gate`; see [Stage 2 status](docs/stage2_status.md).
**Stage 3 is GO** for action-aware screening on the 18 design requests (9/9
gold policies retained, 3.44 policies verified per request, 0 invalid screens);
see [Stage 3 status](docs/stage3_status.md). The configuration was frozen as
`rulegate-freeze-v1` ([frozen protocol](docs/frozen_protocol.md)).
**Stage 5, the one locked-test run, is complete: H1 GO, H2 FAIL, overall NOT
SUPPORTED.** RuleGate kept quality (ΔF1 +0.029, 95% CI [+0.016, +0.040]) but
used 41.0% fewer calls, below the 50% target; see
[Stage 5 status](docs/stage5_status.md). The
official benchmark was loaded and audited at commit
`2d1944f2efa362021f931638b724714f7b74f288`:

- 9 policies;
- 18 design requests (9 compliant and one violation for each policy);
- 225 locked-test requests (119 compliant, 106 violating);
- one exact duplicate pair with matching gold `[7]`, preserved in place.

The 225 locked requests were not used for prompting or tuning. They were
evaluated once, after the freeze, through `rulegate.stage5`; the Stage 2 and
Stage 3 CLIs have no locked-test route. They must not be used for tuning now.

See [the protocol](docs/protocol.md), [data audit](docs/data_audit.md),
[experiment log](docs/experiment_log.md), and
[Kaggle handoff](docs/kaggle_execution.md). Stage 2 source decisions and current
gate status are in [source review](docs/source_review.md) and
[Stage 2 status](docs/stage2_status.md).

## Install and test

Python 3.11 or newer is required. The Stage 0/1 package has no runtime
dependencies outside the standard library.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

The current suite has 175 tests covering multiline parsing, leakage
boundaries, Appendix D F1 corner cases, paired bootstrap decisions, strict screen
parsing, full fallback, retry accounting, tokens, latency, baseline prompts,
design-only artifacts, the optional Transformers adapter, H2 call reduction, the
GPU diagnostic path, and the Kaggle runner/controller.

On Windows, clone the benchmark with `git -c core.autocrlf=false clone ...`;
CRLF conversion changes the file hashes that Stage 2 verifies.

## Run on Kaggle GPUs

`python kaggle_exec/controller.py run --mode probe|smoke-gpu|run-design` pushes
a private GPU script kernel with the Kaggle CLI, waits for it, downloads its
outputs and writes a report. See [Kaggle execution](docs/kaggle_execution.md)
and the [debugging log](docs/debug_log.md).

## Obtain and audit the benchmark

Raw data is not redistributed because the upstream repository does not provide a
standard data license. Clone the official source outside this repository and
point the audit command to it:

```bash
git clone https://github.com/PedroCV/policy-compliance-requests-AI.git /tmp/policy-compliance-requests-AI
RULEGATE_DATA_ROOT=/tmp/policy-compliance-requests-AI
PYTHONPATH=src python -m rulegate.data audit --data-root "$RULEGATE_DATA_ROOT"
```

The loader reads the gold label only from the final nonblank line of each `>>!`
request block, so multiline code and internal label-like text remain inert. It
keeps trusted provenance and gold values in `DatasetRecord`; model-facing
`InferenceRequest` contains only a keyed-HMAC request ID and text. The HMAC key is
generated per load unless a trusted runner supplies a private key for cross-
process joins; it must never be put in a model prompt or exported result. Gold
and source metadata have no field in the model-facing type.

## Metrics and synthetic acceptance examples

The primary metric is the fixed mean of nine Appendix D policy-specific F1
scores. It implements the paper's unusual rule that gold `[2]`, prediction
`[2,7]` contributes `TP_2`, `FNstar_2`, and `FP2_7`. A paired 10,000-resample
bootstrap compares RuleGate with Full Sequential Prompting with Both.

Synthetic test fixtures currently demonstrate:

| Gate | Fixture result | Decision |
| --- | --- | --- |
| H1 preservation | delta `0.0000`, 95% CI `[0.0000, 0.0000]` | GO |
| H1 preservation | delta `-0.0741`, 95% CI `[-0.2222, 0.0000]` | INCONCLUSIVE |
| H1 preservation | delta `-0.1111`, 95% CI `[-0.1111, -0.1111]` | FAIL |
| H2 measured calls | full `18`, screened `8`, reduction `55.56%` | GO |
| H2 measured calls | full `9`, screened `6`, reduction `33.33%` | FAIL |

These are deliberately synthetic infrastructure checks, not benchmark results.
The H1 GO rule is `CI_lower(delta) > -0.05`; the negative sign corrects the old
proposal typo. H2 counts every observed backend attempt, including screening,
verification, retries, auxiliary calls, and full fallback.

## Package map

- `src/rulegate/data.py`, `schemas.py`: read-only loader, audit, trusted/model
  boundary.
- `src/rulegate/metrics.py`: Appendix D and request-level metrics.
- `src/rulegate/bootstrap.py`, `decisions.py`: paired H1 bootstrap and gates.
- `src/rulegate/model_backend.py`, `accounting.py`: fake backend and complete
  measured call ledger for H2.
- `src/rulegate/screening.py`, `verification.py`: strict routing, safe fallback,
  and a shared unchanged verifier path.
- `src/rulegate/prompts.py`, `baselines.py`: versioned documented prompt
  reimplementations and Stage 2 baseline runners. Exact author strings are not
  published.
- `src/rulegate/transformers_backend.py`: optional pinned Kaggle/Hugging Face
  backend with no import-time GPU dependency.
- `src/rulegate/stage2.py`: design-only baseline CLI (`smoke`, `smoke-gpu`,
  `run-design`) and safe artifact writer.
- `src/rulegate/screening_prompts.py`, `stage3.py`: versioned plain and
  action-aware screening prompts and the Stage 3 design runner (full reference
  plus screened conditions, screening recall, induced misses, indicative H1/H2).
  See [Stage 3 plan](docs/stage3_plan.md).
- `src/rulegate/stage2_gate.py`: mechanical Stage 2 GO audit.
- `src/rulegate/freeze.py`, `stage5.py`, `configs/freeze_v1.json`: frozen
  manifest and the only execution route to the 225 locked requests.
- `kaggle_exec/runner.py`, `kaggle_exec/controller.py`: remote Kaggle runner
  template and local push/poll/fetch/report controller.
- `src/rulegate/methods.py`: typed method contracts.
