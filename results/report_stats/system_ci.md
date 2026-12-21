# Per-system 95% bootstrap intervals (descriptive)

Percentile bootstrap over requests, 10,000 replicates, seed 484654.

## Held-out test (90)

| System | Mean F1 | 95% CI | Bootstrap SD |
| --- | ---: | --- | ---: |
| full_v2_3 | 0.354 | [0.284, 0.402] | 0.030 |
| rulegate_v4_v2_3 | 0.416 | [0.330, 0.477] | 0.037 |
| ablation_v3_v2_3 | 0.388 | [0.307, 0.448] | 0.036 |
| single_prompting | 0.401 | [0.323, 0.458] | 0.034 |
| old_full_v2 | 0.264 | [0.221, 0.291] | 0.018 |
| old_rulegate_v1_v2 | 0.298 | [0.247, 0.330] | 0.021 |

## Benchmark (225)

| System | Mean F1 | 95% CI | Bootstrap SD |
| --- | ---: | --- | ---: |
| old_full_v2 | 0.194 | [0.172, 0.211] | 0.010 |
| old_rulegate_v1_v2 | 0.223 | [0.197, 0.242] | 0.012 |
| old_plain_v1_v2 | 0.230 | [0.205, 0.249] | 0.011 |
| old_single_prompting | 0.322 | [0.279, 0.355] | 0.019 |
| full_v2_3 | 0.318 | [0.280, 0.347] | 0.017 |
| rulegate_v4_v2_3 | 0.353 | [0.312, 0.384] | 0.018 |
| ablation_v3_v2_3 | 0.346 | [0.304, 0.377] | 0.018 |
| single_prompting | 0.322 | [0.279, 0.355] | 0.019 |
