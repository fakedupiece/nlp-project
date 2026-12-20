# Stage 5 locked-test status

Decision: **NOT SUPPORTED** (2026-11-11). H1 (quality) **GO**, H2 (call
reduction) **FAIL**. The rule was fixed before the run in
`docs/frozen_protocol.md`: a research GO needs both.

## Run

- `20261111T175000Z-locked-test-3630ff75` (kernel `edudum/rulegate-runner` v11),
  report `results/locked_test/20261111T175000Z-locked-test-3630ff75.md`.
- Freeze `rulegate-freeze-v1`, code `3630ff7`, 225 locked requests (119
  compliant, 106 violating), one confirmatory run, no rerun.
- 4,774 model calls, all recorded and parsed; 0 invalid screens, 0 fallbacks.
  The F1 deltas and intervals were reproduced locally from the predictions.

## Results (test split, n = 225)

| Condition | Mean policy F1 [95% CI] | ΔF1 vs full [95% CI] | Calls/request | Exact match | Latency s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single Prompting | 0.322 [0.279, 0.355] | +0.128 [0.093, 0.157] | 1.00 | 10.7% | 309 |
| Full Sequential with Both | 0.194 [0.172, 0.211] | reference | 9.00 | 17.3% | 1,512 |
| Plain screening (ablation) | 0.230 [0.205, 0.249] | +0.036 [0.024, 0.047] | 5.91 (-34.4%) | 23.1% | 3,398 |
| Action-aware screening (RuleGate) | 0.223 [0.197, 0.242] | +0.029 [0.016, 0.040] | 5.31 (-41.0%) | 26.7% | 3,791 |

| Screening measure | Action-aware | Plain |
| --- | ---: | ---: |
| Gold-policy retention | 96/106 | 100/106 |
| Mean verified policies (all / compliant / violating) | 4.31 / 2.76 / 6.05 | 4.91 / 3.52 / 6.46 |
| Requests with >= 7 verified | 75 | 89 |
| Screening-induced false negatives (proposal definition) | 2 | 1 |
| Gold excluded although the full verifier flagged it | 6 | 3 |

- **H1 GO:** CI lower bound +0.016 > -0.05.
- **H2 FAIL:** 1,195 vs 2,025 calls, 40.99% fewer; the threshold was 50%.

Only action-aware vs full is confirmatory. Everything else is descriptive or
exploratory.

## Interpretation and caveats

- **Why H2 failed.** The 50% target needs about 3.5 verified policies per
  request; the test mean was 4.31 (3.44 on the design split). A third of the
  requests (75/225) still sent seven or more policies to the verifier.
- **The baseline over-flags.** The v2 verifier flags 88/119 compliant requests
  and 772/1,919 non-gold pairs (40.2%). Its F1 (0.194) is far below the
  paper's 0.364, so this is not a reproduction of the paper's baseline.
- **The F1 gain probably comes from removing verifier false positives.** It does
  not show that screening understands policies better. H1 was easier to pass
  with an over-flagging verifier.
- **Single Prompting has the highest mean policy F1 and the fewest calls**, but
  the lowest exact-match accuracy. The design split had the opposite F1 order.
- **Fewer calls is not lower cost.** RuleGate took 2.51x the latency of full
  Sequential and wrote 3.0x the output tokens (0.80x the input tokens).

## What is allowed from here

The locked test has been used. Prompts, parsers, thresholds and settings must
not be tuned on it. Further analysis of these outputs is exploratory and must
be labelled so; any changed system needs a new freeze and fresh test data for a
confirmatory claim.

`python scripts/build_handover.py` exports the local run artifacts to CSV.
