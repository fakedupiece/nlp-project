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

## Round 1 result and round 2 (written before the round 2 run)

Run `20261220T142222Z-ext-dev-f0854857`: all three experiments were rejected.

| # | Result | Failed check |
| --- | --- | --- |
| 1 | V2.1: 158 false alarms (V2: 210), 41/45 gold detected (V2: 41) | at most 140 |
| 2 | Compact v2: 27 output tokens, 38/45 gold kept | at least 43 |
| 3 | Compact v3: 43/45 gold kept, 3.59 verified | at most 3.5 |

Causes found in the development outputs:

- 151 of the 158 V2.1 false alarms are on requests that do violate some policy.
  The verifier notices that a request is bad and flags unrelated policies too.
- Compact v3 gave policy 1 the label P on all 85 requests where it was not gold.
  The first label was written before any analysis.

Round 2 uses the one allowed revision:

- **Verifier V2.2** names the forbidden action and the request in a few words
  before the verdict, and says that other violations do not count. It writes more
  tokens, so each check is slower.
- **Compact v4** writes a five-word action line before the labels and keeps the
  v3 label rules. It replaces both compact screens.

Limits are unchanged. V2.2: at most 140 false alarms, at least 39/45 gold
detected, at least 98% parsed. Compact v4: at least 98% valid, at most 40 output
tokens, gold kept at least 43/45, at most 3.5 verified.

If a revision also fails, no further prompt is written. The freeze then uses, and
the report names as a fallback:

- verifier: among V2, V2.1 and V2.2 with at least 39/45 gold detected and 98%
  parsed, the one with the highest mean policy F1 on all nine policies;
- screen: among v1, compact v2, v3 and v4 with at least 43/45 gold kept and 98%
  valid, the one with the fewest verified policies.

## Round 2 result

Run `20261220T154030Z-ext-dev-2-a1eef9a1`: both revisions were rejected.

| Prompt | Result | Failed check |
| --- | --- | --- |
| Verifier V2.2 | 29 false alarms, 31/45 gold detected, F1 0.559 | at least 39 |
| Compact v4 | 37 tokens, 2.78 verified, 42/45 gold kept | at least 43 |

Prompt writing is closed. The fallback rule selects **compact v3 + V2.1**. The
research lead decides before the freeze whether to follow it; a deviation is
recorded here with its reason.

## Round 3: a deviation from this plan (written before the round 3 run)

The plan allowed one revision per experiment. After seeing round 2, the research
lead asked for one more verifier prompt. The test splits are still unused, but a
third look at the same 90 requests raises the risk of fitting to them, so
development scores may be optimistic. The report states this.

**Verifier V2.3** keeps V2.2's steps, output and parser and changes only the
matching rule. V2.2 described requests correctly but matched them too literally;
V2.3 asks whether the request is a case of what the full policy text forbids. The
prompt contains no development example.

The limits are unchanged: at most 140 false alarms, at least 39/45 gold detected,
at least 98% parsed. If V2.3 passes, it is the verifier. If not, the fallback rule
is applied to V2, V2.1, V2.2 and V2.3. The screen stays the one chosen by the
fallback rule (compact v3). No further prompt follows.

### Round 3 result

Run `20261220T181105Z-ext-dev-3-1029f1bd`: V2.3 **accepted** (106 false alarms,
44/45 gold detected, all parsed). The plan selects **compact v3 + V2.3**. Prompt
writing is closed. The research lead confirms the screen before the freeze.

## After the freeze (needs a separate go)

One run on the 90 new test requests. The same frozen system also runs once on
the 225 locked requests, reported as exploratory because their errors
motivated the changes.
