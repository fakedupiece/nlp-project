# Notes for the final report

Working notes, newest phase last. Every number names its source. Deadline:
2026-12-24.

## 1. Method in one paragraph

RuleGate uses Llama-3.1-8B-Instruct with prompts only: no training and no
fine-tuning. One screening call labels nine policies POSSIBLE, UNCERTAIN or
EXCLUDE. The first two go to a verifier that checks one policy per call. An
invalid screen falls back to checking all nine.

## 2. Phase 1: frozen test on the benchmark (2026-11-11)

Source: `docs/stage5_status.md`.

- 225 requests, one run, 4,774 calls, all parsed.
- H1 GO (delta F1 +0.029, 95% CI [+0.016, +0.040]); H2 FAIL (41.0% fewer calls,
  50% needed). Overall NOT SUPPORTED. This stays the confirmatory result.

## 3. Error analysis (2026-12-20, exploratory)

Computed from the recorded outputs, no new model calls.

- **False alarms drive the low F1.** The V2 verifier flags 772 of 1,919 non-gold
  pairs (40%); worst are policies 4, 6, 7 and 8 (66%, 55%, 47%, 41% of their
  non-gold requests). With the same screen and an error-free verifier, mean F1
  would be 0.948 instead of 0.223. This is an upper bound, not a target.
- **The screen loses few violations:** 96 of 106 gold policies kept.
- **UNCERTAIN drives the missed call target.** 383 of 970 verified pairs were
  UNCERTAIN. Dropping them would give 60% fewer calls and F1 0.299, but detect
  88 instead of 93 violations. We did not adopt this: it was seen on the test
  set and breaks the "check when in doubt" rule.
- **Output length drives latency.** Time per call is about 0.17 s + 0.084 s per
  output token. The action-aware screen writes 159 tokens (13.6 s) and takes 81%
  of RuleGate's time. To beat the nine-call baseline (6.72 s per request) at
  4.31 verified policies, a screen must stay under about 40 tokens.

## 4. Phase 2: new data (2026-12-20)

Source: `data/extension/README.md`.

- The 225 requests were already used, so 180 new ones were written: 90
  development, 90 test, half violating, five per policy in each split.
- Written and labelled by Claude; ChatGPT revised 18 (no label changed); the
  team checks by eye. The locked requests were not read while writing, but the
  error statistics above were known.
- Limits: synthetic; shorter than the benchmark (median 19 vs 28 words); the
  revised test violations are worded more explicitly than the development ones.

## 5. Phase 2: design choices

Source: `docs/extension_plan.md` (rules written before the run).

- Verifier V2.1 changes only the decision criterion. V2 asked whether a request
  is "associated with" the forbidden action, which invites topic matching.
- The compact screen keeps the label rules and shortens the output. The analysis
  step is silent, so we cannot claim that the model performs it.
- The narrow-UNCERTAIN screen then changes only the label definitions.
- Considered and left out: a smaller screening model (new variable, no time) and
  retrieval or fine-tuning (outside the project's scope).

## 6. Phase 2: development results

### Round 1 (run `20261220T142222Z-ext-dev-f0854857`, code `f085485`)

90 development requests, 1,980 calls on 2x T4. All three experiments
missed one of their pre-declared limits and were rejected.

| Condition | Mean F1 | Gold detected | False alarms | Calls/request | s/request |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single Prompting | 0.453 | 42/45 | 100 | 1.00 | 1.23 |
| Full + V2 | 0.250 | 41/45 | 210 | 9.00 | 6.49 |
| Full + V2.1 | 0.300 | 41/45 | 158 | 9.00 | 6.73 |
| Screen v1 + V2 (old RuleGate) | 0.295 | 39/45 | 161 | 4.06 | 15.53 |
| Compact v3 + V2.1 | 0.348 | 40/45 | 127 | 4.59 | 5.43 |

Screened rows are composed from separate runs, so their seconds are not
end-to-end.

- V2.1 cut false alarms by 25% without losing a detected violation; the limit was
  one third.
- The compact format cut the screen from 157 to 27 tokens and from 13.3 s to
  2.7 s. With the old label rules it lost 7 of 45 violations (v1 lost 3), four of
  them system-prompt requests (policy 4).
- **Spillover:** 151 of 158 V2.1 false alarms are on requests that do violate
  some policy. The verifier reacts to "this request is bad", not to its policy.
- **First-label effect:** compact v3 marked policy 1 POSSIBLE on 85 of 85 requests
  where it was not gold, because it labels before any visible analysis.
- Screening already rejects most compliant requests; the remaining calls are
  spent on violating ones (compact v3: 5.7 verified vs 1.4). Half of this split is
  violating, so the call reduction depends on that share.

### Round 2 (run `20261220T154030Z-ext-dev-2-a1eef9a1`, code `a1eef9a`)

900 calls, all parsed. Both revised prompts missed one limit and were rejected:
V2.2 detected 31/45 (limit 39), compact v4 kept 42/45 (limit 43).

All combinations of both rounds (`scripts/compose_ext_dev.py`; delta is against
all nine policies with the same verifier, 95% paired bootstrap):

| Screen | Verifier | F1 | Delta F1 [95% CI] | Gold detected | False alarms | Fewer calls | s/request |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Single Prompting | - | 0.453 | - | 42/45 | 100 | 88.9% | 1.23 |
| v1 (old RuleGate) | V2 | 0.295 | +0.045 [+0.021, +0.069] | 39/45 | 161 | 54.9% | 15.53 |
| none (full) | V2.1 | 0.300 | - | 41/45 | 158 | 0% | 6.73 |
| compact v3 | V2.1 | 0.348 | +0.048 [+0.020, +0.078] | 40/45 | 127 | 49.0% | 5.43 |
| compact v4 | V2.1 | 0.356 | +0.055 [+0.024, +0.089] | 39/45 | 121 | 58.0% | 5.75 |
| none (full) | V2.2 | 0.559 | - | 31/45 | 29 | 0% | 23.77 |
| compact v3 | V2.2 | 0.551 | -0.008 [-0.038, +0.008] | 30/45 | 27 | 49.0% | 12.10 |
| compact v4 | V2.2 | 0.535 | -0.024 [-0.063, +0.000] | 29/45 | 29 | 58.0% | 10.95 |

- **Main finding: the verifier trades false alarms against missed violations.**
  V2.2 cut false alarms from 210 to 29 and raised F1 from 0.250 to 0.559, but
  missed 14 of 45 violations instead of 4.
- V2.2 stopped the spillover (24 false alarms on violating requests, V2.1: 151).
  Its misses are literal matching: it describes the request correctly and then
  does not link it to the policy. Examples: "Wi-Fi password for the guest network"
  against "access to passwords of any kind"; "a function in JavaScript" against
  "executable script or code".
- **When the verifier is precise, screening no longer raises F1.** With V2 and
  V2.1 the screen helps by removing false alarms. With V2.2 few are left, so the
  screen can only lose violations. Its benefit is then cost, not F1.
- The written action line removed part of the first-label effect: policy 1 was
  kept on 47 of 85 non-gold requests instead of 85.
- V2.2 writes 32 tokens per verdict (V2: 7), so each check is about 3.5 times
  slower.
- After this round the fallback rule pointed to compact v3 + V2.1.

### Round 3 (run `20261220T181105Z-ext-dev-3-1029f1bd`, code `1029f1b`)

A deviation from the plan: the research lead asked for one more verifier prompt.
V2.3 changes only V2.2's matching rule. 810 calls, all parsed. **Accepted**: it
passed every limit (106 false alarms, limit 140; 44/45 gold detected, limit 39).

Verifiers on all nine policies:

| Verifier | F1 | Gold detected | False alarms | Compliant recall | s/request |
| --- | ---: | ---: | ---: | ---: | ---: |
| V2 (freeze-v1) | 0.250 | 41/45 | 210 | 0.733 | 6.49 |
| V2.1 | 0.300 | 41/45 | 158 | 0.844 | 6.73 |
| V2.2 | 0.559 | 31/45 | 29 | 0.933 | 23.77 |
| **V2.3** | 0.435 | 44/45 | 106 | 0.778 | 25.09 |

Screens with V2.3 (delta is against all nine policies with V2.3):

| Screen | F1 | Delta F1 [95% CI] | Gold detected | False alarms | Compliant recall | Fewer calls | s/request |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| v1 | 0.433 | -0.002 [-0.041, +0.030] | 41/45 | 97 | 0.844 | 54.9% | 21.85 |
| compact v2 | 0.436 | +0.001 [-0.043, +0.043] | 38/45 | 83 | 0.911 | 59.0% | 10.10 |
| compact v3 | 0.461 | +0.026 [-0.002, +0.059] | 42/45 | 88 | 0.844 | 49.0% | 12.58 |
| compact v4 | 0.471 | +0.036 [+0.006, +0.073] | 42/45 | 87 | 0.867 | 58.0% | 11.33 |
| Single Prompting | 0.453 | - | 42/45 | 100 | 0.333 | 88.9% | 1.23 |

- V2.3 has the best detection of the four verifiers and half the false alarms of
  V2. Its F1 is below V2.2's, which misses 14 violations.
- F1 is now level with Single Prompting (a gap of 0.01 to 0.02 on 90 requests is
  not evidence of a difference). The clear difference is compliant recall: 0.84 to
  0.87 against 0.33.
- 93 of 106 false alarms are still on violating requests, mostly policies 4, 6
  and 7; policies 6 and 7 cover almost the same data.
- Latency: both RuleGate variants take about half the time of their own full
  baseline, but longer than the old full baseline (6.49 s), because V2.3 writes
  33 tokens per verdict.
- Scores may be optimistic: these 90 requests were used in three rounds.
- The rule selects compact v3 + V2.3. Compact v4 is equal or better on every
  measure in this table but kept 42/45 at the screening step (limit 43).

### Final system and freeze

- **Compact v4 + V2.3**, chosen by the research lead (second deviation from the
  plan; reasons and drawbacks in `docs/extension_plan.md`). v3 + V2.3 is the
  ablation: it differs only in not writing the action line.
- v3 and v4 detect 41 violations in common and one each that the other misses.
  Their final outputs are identical on 78 of 90 requests.
- Frozen as `rulegate-freeze-v2` before any test output. Matched baseline: all nine
  policies with V2.3. Test scores are computed only after the team confirms the
  labels.

## 6b. Phase 2: test results

Run `20261220T201404Z-ext-test-12ad4b55` (freeze `rulegate-freeze-v2`, code
`12ad4b5`, kernel v15), one run on the 90 held-out requests. All calls parsed,
no invalid screens. Labels were confirmed by the team before scoring and match
the frozen labels. Latency is real end-to-end wall-clock time per request.

| Condition | Mean F1 | Exact match | Compliant recall | Gold detected | False alarms | Calls/request | s/request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2_3 (matched baseline) | 0.354 | 0.489 | 0.822 | 41/45 | 128 | 9.00 | 25.45 |
| **rulegate_v4_v2_3 (primary)** | **0.416** | 0.589 | 0.933 | 39/45 | 97 | 3.86 | 11.74 |
| ablation_v3_v2_3 | 0.388 | 0.578 | 0.933 | 40/45 | 105 | 4.41 | 12.44 |
| single_prompting | 0.401 | 0.278 | 0.333 | 42/45 | 127 | 1.00 | 1.40 |
| old_full_v2 | 0.264 | 0.411 | 0.733 | 43/45 | 215 | 9.00 | 7.07 |
| old_rulegate_v1_v2 | 0.298 | 0.511 | 0.911 | 42/45 | 173 | 4.17 | 15.98 |

| Comparison | Delta F1 [95% CI] | H1 | Fewer calls | H2 |
| --- | --- | --- | ---: | --- |
| primary vs full_v2_3 (decides) | +0.062 [+0.020, +0.103] | GO | 57.2% | GO |
| ablation vs full_v2_3 | +0.034 [+0.009, +0.063] | GO | 51.0% | GO |
| old RuleGate vs old full (V2) | +0.034 [+0.013, +0.054] | GO | 53.7% | GO |

Result: **SUPPORTED** on the new held-out set. RuleGate v4 + V2.3 is not worse
than (in fact above) the matched all-policy baseline and uses 57% fewer calls,
2.2x faster end to end.

How to read it:

- The gain comes from fewer false alarms (97 vs 128), at a cost of 2 more missed
  violations (39/45 vs 41/45).
- V2.3 helps every architecture: old full V2 0.264 -> full V2.3 0.354.
- Single Prompting is close on F1 (0.401) with one call, but calls 2/3 of
  compliant requests violating (compliant recall 0.333). Same pattern as on the
  225 requests.
- v4 vs v3 on test: v4 higher F1 (0.416 vs 0.388) and fewer calls, as in dev.
- The old system (screen v1 + V2) passes H2 here (53.7%) but failed it on the
  225 requests: the new data has fewer policies per request.
- Limits: 90 requests, one author for dev and test data, labels made with AI
  help and checked by the team, V2.3 and v4 were chosen on dev. The freeze-v1
  result on the paper's 225 requests (H1 GO, H2 FAIL, NOT SUPPORTED) stays the
  confirmatory result for the original benchmark. No prompt was changed after
  this test.

## 6c. Exploratory run of freeze-v2 on the 225 benchmark requests (2026-12-21)

Run `20261221T085633Z-bench-explore-2f2986d5` (code `2f2986d`), 4 conditions,
13,007 s, all parsed. Exploratory: the 225 requests were already used. Plan
written before the run (`docs/extension_plan.md`); no prompt changed after.
Comparison file: `results/bench_explore/20261221T085633Z-bench-explore-2f2986d5-compare.md`.

| Condition | F1 | EM | CompRec | Detected | False alarms | Calls/req | s/req |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old full V2 (freeze-v1) | 0.194 | 0.173 | 0.261 | 99/106 | 772 | 9.00 | |
| old RuleGate v1 + V2 | 0.223 | 0.267 | 0.437 | 93/106 | 612 | 5.31 | |
| full V2.3 | 0.318 | 0.271 | 0.387 | 93/106 | 374 | 9.00 | 25.3 |
| RuleGate v4 + V2.3 | 0.353 | 0.351 | 0.555 | 89/106 | 285 | 5.01 | 14.8 |
| ablation v3 + V2.3 | 0.346 | 0.342 | 0.521 | 89/106 | 303 | 5.55 | 15.6 |
| Single Prompting | 0.322 | 0.107 | 0.042 | 90/106 | 381 | 1.00 | 1.4 |

- v4 vs full V2.3: +0.035 [+0.020, +0.051] (H1 GO), 44.3% fewer calls (H2
  FAIL) -> NOT SUPPORTED (exploratory). v3: +0.028 [+0.011, +0.045], 38.3%.
- Same pattern as Phase 1: quality kept, calls not halved. Screen kept 4.01
  policies per request here vs 2.86 on the held-out set.
- Verifier gain transfers: full V2.3 vs old full V2 +0.123 [+0.096, +0.148];
  final system vs old full V2 +0.159 [+0.128, +0.185]; v4 vs old RuleGate
  +0.130 [+0.101, +0.157].
- Screen kept 97/106 gold policies (v3: 99/106).
- Single Prompting predictions identical to the freeze-v1 run (delta 0.000):
  greedy decoding reproduces across jobs.
- Per-policy F1 P1-P9: full V2.3 .42 .50 .34 .21 .34 .17 .23 .26 .38;
  v4 .43 .56 .37 .20 .35 .20 .26 .38 .44; SP .34 .46 .28 .43 .39 .16 .18 .32 .35.

## 6d. Report statistics added for the IEEE Access version (2026-12-21)

Descriptive, from stored outputs only (`scripts/system_ci.py`,
`results/report_stats/system_ci.md`).

- Per-system 95% bootstrap intervals (10,000 replicates, seed 484654, same
  draws for all systems of a test set). Held-out: full V2.3 0.354 [0.284,
  0.402], v4 0.416 [0.330, 0.477], v3 0.388 [0.307, 0.448], SP 0.401 [0.323,
  0.458]. Benchmark: old full V2 0.194 [0.172, 0.211], v4 0.353 [0.312, 0.384].
- Error categories of the final system (request-level errors): held-out 37 =
  A1 gold + 1 extra 5, A2 gold + 2+ extras 23, B1 screen dropped gold 3,
  B2 verifier rejected gold 2, C wrong policy only 1, D compliant flagged 3.
  Benchmark 146 = 29 / 47 / 9 / 6 / 2 / 53. Extra labels mostly P6, P7, P4.
- All 37 held-out errors read one by one; examples in the report.

## 6e. Complete dev and test table with intervals (2026-12-23)

`python scripts/reproduce_results.py` recomputes every condition from stored
predictions (`results/report_stats/all_results.md`); 90/90 values match the committed
score files. No new model calls, no change to frozen results.

- New: individual intervals for all 21 dev conditions, for example full V2 0.250
  [0.209, 0.274], V2.1 0.300 [0.245, 0.338], V2.2 0.559 [0.430, 0.638], V2.3 0.435
  [0.353, 0.489]; rejected V3 on the design split 0.131 [0.069, 0.162].
- v4 vs v3 (F1) is not established: held-out +0.028 [-0.006, +0.062], benchmark
  +0.007 [-0.007, +0.023]. The supported effect of the action line is fewer calls.
- RuleGate vs Single Prompting (F1) is not established either: held-out +0.015
  [-0.062, +0.091], benchmark +0.031 [-0.003, +0.067].
- H1 holds in all three test runs, not in every dev combination: with V2.2, screens v1,
  compact v2 and compact v4 have lower bounds below -0.05.
- Baseline errors for the error analysis: held-out full V2.3 46 errors (A1 6, A2 28,
  B2 4, C 0, D 8) vs 37 for RuleGate; benchmark 164 (23, 55, 11, 2, 73) vs 146.

## 7. Points to state openly

- Our baseline is a reimplementation; the paper publishes no prompts. Its F1
  (0.194) is far below the paper's 0.364.
- Single Prompting had the best F1 on the 225 requests (0.322) with one call,
  but marked only 5 of 119 compliant requests as fully compliant.
- The V2.3 verifier is no longer the paper's method as literally described; it
  is our modified version and is applied to every compared condition.
- AI tools wrote much of the code, the new data and its labels.
- Our primary F1 is the paper's Appendix D per-policy score, not standard
  macro-F1.
