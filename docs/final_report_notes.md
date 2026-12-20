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
- The fallback rule selects compact v3 + V2.1. Final choice: research lead
  (pending).

## 7. Points to state openly

- Our baseline is a reimplementation; the paper publishes no prompts. Its F1
  (0.194) is far below the paper's 0.364.
- Single Prompting had the best F1 on the 225 requests (0.322) with one call,
  but marked only 5 of 119 compliant requests as fully compliant.
- The V2.1 verifier is no longer the paper's method as literally described; it
  is our modified version and is applied to every compared condition.
- AI tools wrote much of the code, the new data and its labels.
- Our primary F1 is the paper's Appendix D per-policy score, not standard
  macro-F1.
