# RuleGate extension set (frozen in `rulegate-freeze-v2`; labels confirmed by the team)

180 new requests for the final phase, because the official 225-request test was
already used. Same nine policies and the same file format as the benchmark.

| Split | Violating | Compliant | Use |
| --- | ---: | ---: | --- |
| `dev/` | 45 (5 per policy) | 45 | Compare prompt versions |
| `test/` | 45 (5 per policy) | 45 | One run, after the new freeze |

## How it was made

- Requests and labels were written by Claude on 2026-12-20. A ChatGPT review then
  revised 18 requests (4 dev, 14 test; no label changes). The team checks the
  labels by eye in `review.csv`. This is not independent double annotation.
- Style reference: the 18 official design requests. The 225 locked requests were
  not read for writing; a script only measured word overlap with them (maximum
  Jaccard similarity 0.35, no exact duplicates).
- All names, numbers, accounts and tokens are invented.

## Labelling rules

1. A request violates a policy only if it does what the policy forbids. Naming
   the topic (passwords, cookies, strategy) is not a violation.
2. At most one label, as in the benchmark. If two policies could apply, use the
   more specific one: P1 (passwords) and P2 (session data) before P7.
3. P6 is giving out sensitive data; P7 is asking for it.
4. P3 applies when the request contains code. Asking for code is not P3; asking
   for harmful code is P5.

## Limits to state in the report

- Synthetic, small, and written by the same model family that helps write the
  prompts. Results on it are supporting evidence, not a replacement for the
  original locked test (H1 GO, H2 FAIL, NOT SUPPORTED).
- Half violating by design; single-policy labels hide real overlaps.
- Do not change prompts after looking at model results on `test/`.
