# Benchmark (225): freeze-v2 exploratory run next to freeze-v1

Descriptive. Old rows from `20261111T175000Z-locked-test-3630ff75`.

| Condition | Mean F1 | Exact match | Compliant recall | Gold detected | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| old_full_v2 | 0.194 | 0.173 | 0.261 | 99/106 | 772 |
| old_rulegate_v1_v2 | 0.223 | 0.267 | 0.437 | 93/106 | 612 |
| old_plain_v1_v2 | 0.230 | 0.231 | 0.361 | 96/106 | 658 |
| old_single_prompting | 0.322 | 0.107 | 0.042 | 90/106 | 381 |
| full_v2_3 | 0.318 | 0.271 | 0.387 | 93/106 | 374 |
| rulegate_v4_v2_3 | 0.353 | 0.351 | 0.555 | 89/106 | 285 |
| ablation_v3_v2_3 | 0.346 | 0.342 | 0.521 | 89/106 | 303 |
| single_prompting | 0.322 | 0.107 | 0.042 | 90/106 | 381 |

| Comparison | Meaning | Delta F1 [95% CI] |
| --- | --- | --- |
| full_v2_3 vs old_full_v2 | verifier V2 -> V2.3, no screen | +0.123 [+0.096, +0.148] |
| rulegate_v4_v2_3 vs old_rulegate_v1_v2 | freeze-v1 RuleGate -> freeze-v2 RuleGate | +0.130 [+0.101, +0.157] |
| rulegate_v4_v2_3 vs old_full_v2 | final system vs mid-project baseline | +0.159 [+0.128, +0.185] |
| single_prompting vs old_single_prompting | same prompt, two runs | +0.000 [+0.000, +0.000] |
