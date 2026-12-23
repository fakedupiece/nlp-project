# Stored predictions

`predictions.json` is the only input of `python scripts/reproduce_results.py`.

**Content.** For every request: source file and index, gold policy IDs, and per system the
predicted policy IDs, the policies kept by the screen, the number of calls and the
seconds. It holds no request text, prompts or raw model output. The benchmark texts are
not redistributed because the upstream repository has no licence file; the index pairs
point to them in https://github.com/PedroCV/policy-compliance-requests-AI at commit
`2d1944f2efa362021f931638b724714f7b74f288`.

| Split in the file | Run | Requests |
| --- | --- | ---: |
| `design` (Dev 1) | `20261111T161052Z-stage3-design-9469a85c`; rejected verifier V3 from `20261111T164456Z-run-design-d5bcd515` | 18 |
| `bench` (Test 1, confirmatory) | `20261111T175000Z-locked-test-3630ff75` | 225 |
| `extdev` (Dev 2, rounds 1 to 3) | `20261220T142222Z-ext-dev-f0854857`, `20261220T154030Z-ext-dev-2-a1eef9a1`, `20261220T181105Z-ext-dev-3-1029f1bd` | 90 |
| `heldout` (Test 2, confirmatory) | `20261220T201404Z-ext-test-12ad4b55` | 90 |
| `rerun` (Test 1 again, exploratory) | `20261221T085633Z-bench-explore-2f2986d5` | 225 |

**Not included.** Two GPU smoke runs on two requests each: in the first
(`...096c8150`) 0 of 20 outputs could be parsed, so it has no score; the second
(`...bb8ba307`) was a format check. The first design run (`...8c58fa30`) gave the same
predictions as the later design run.

**Raw runs.** The full call logs (30 MB) are not in the repository. The team keeps them
locally under `results/dev/runs/kaggle/<run>/output/rulegate/artifacts/`; ask the team
for access. `source_sha256` in the JSON lists the hash of every raw file that was read,
so a copy can be checked. With the raw runs in place, the file is rebuilt by
`python scripts/reproduce_results.py --export results/dev/runs/kaggle`.
