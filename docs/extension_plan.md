# Extension phase: pre-declared development plan (2026-12-20)

Written before any model output on the new data. The first result stands:
`rulegate-freeze-v1` on the 225 locked requests gave H1 GO, H2 FAIL, NOT
SUPPORTED (`docs/stage5_status.md`).

## Why

Error analysis of that run located three separate problems:

| Problem | Source | Evidence (225 requests) |
| --- | --- | --- |
| Low F1 | Verifier false alarms | 772/1,919 non-gold pairs flagged (40%) |
| H2 missed | Too many policies kept | 4.31 verified per request, 3.5 needed |
| Slow | Long screening output | 159 tokens, 13.6 s, 81% of latency |

## Data

`data/extension/`: 90 development and 90 test requests, synthetic, written and
labelled by Claude, 18 of them revised after a ChatGPT review. The research lead
approved starting; the review file holds no per-row human labels yet. The test
split is not in the repository until the new freeze. Only the development split
is used here; the 18 official design requests and the 225 locked requests are
not used for selection.

## Experiments (one variable each, same model, revision and decoding)

| # | Change | Compared with | Accept if |
| --- | --- | --- | --- |
| 1 | Verifier V2.1: "performs or asks for the forbidden action" replaces "associated with"; topic similarity is not a violation | Verifier V2 | false alarms fall by at least one third, gold detected at most 2 lower, at least 98% parsed |
| 2 | Compact one-line screen, same label rules, analysis done silently | Action-aware v1 | at least 98% valid, mean output at most 40 tokens, gold kept at least 43/45 |
| 3 | Compact screen with a narrower UNCERTAIN definition | Experiment 2 | at least 98% valid, gold kept at least 43/45, mean verified at most 3.5 |

The verifier is greedy and sees only the request and one policy, so one full
run per verifier gives every screen x verifier combination. Combined latency is
a sum of measured call times; end-to-end latency is measured in the final run.

If an experiment is rejected, at most one revised prompt is tried on the same
development split, and both versions are reported. The final pair then goes into
a new freeze. A better verifier also strengthens the full baseline, so the
screen's F1 advantage may shrink; that is not a reason to reject V2.1.

## After the freeze (needs a separate go)

One run on the 90 new test requests. The same frozen system also runs once on
the 225 locked requests, reported as exploratory because their errors
motivated the changes.
