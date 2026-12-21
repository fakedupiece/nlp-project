# Experiment log

## 2026-11-01 — Stage 0/1 implementation

Classification: CPU infrastructure and synthetic validation. No model inference.

- Read the finalized RuleGate context and retained the screening-to-unchanged-
  verifier architecture.
- Inspected official benchmark commit
  `2d1944f2efa362021f931638b724714f7b74f288`.
- Loaded and audited nine policies, 18 design records, and 225 locked-test records.
- Kept the one exact duplicate pair; no test record was removed.
- Implemented leak-free inference records, Appendix D metrics, paired bootstrap,
  H1 decisions, backend-boundary call accounting, H2 decisions, strict screen
  parsing, fallback behavior, and deterministic fake backends.
- Used only synthetic unit fixtures for metric, bootstrap, screening, retry,
  fallback, and call-reduction behavior.
- GPU/model execution: `NOT RUN (Kaggle is the planned runtime)`.
- Locked 225-request inference: `NOT RUN (configuration is not frozen)`.

Validation command: `PYTHONPATH=src python -m pytest -q`.

Observed result: 36 tests passed. Pytest emitted one deprecation
warning from the preinstalled `anyio` plugin; no RuleGate warning or failure was
reported. `python -m compileall -q src tests`, notebook JSON validation, and
`git diff --check` also passed.

Synthetic gate examples (not benchmark measurements):

- H1 GO: delta `0.0000`, 95% CI `[0.0000, 0.0000]`.
- H1 INCONCLUSIVE: delta `-0.0741`, CI `[-0.2222, 0.0000]`.
- H1 FAIL: delta `-0.1111`, CI `[-0.1111, -0.1111]`.
- H2 GO: 18 measured full calls versus 8 screened calls (`55.56%` reduction).
- H2 FAIL: 9 measured full calls versus 6 screened calls (`33.33%` reduction).

## 2026-11-01 — Stage 2 baseline implementation

Classification: source review, CPU tests and fake-backend integration. No model
inference.

- Read the uploaded proposal, five-slide presentation and official paper.
- Confirmed the proposal's `+0.05` sentence is a typo; slide 4 uses `-0.05`.
- Confirmed that exact author prompt strings are not published and that
  Sequential Prompting with Both is one call per request-policy pair.
- Added versioned Single Prompting and Sequential-with-Both reimplementation
  templates, strict parsers, the shared verifier factory, and a pinned optional
  Transformers backend for Kaggle.
- Added a design-only runner and artifact contract. No locked-test execution route
  exists in the Stage 2 CLI.
- Ran both baselines over all 18 official design requests with a fake backend:
  18/18 Single Prompting calls and 162/162 sequential calls were logged and
  parsed, with zero fallback, parse or backend failures. Token usage was marked
  unknown. No fake prediction was reported as a model result.
- Full test suite: 68 tests passed; one unrelated preinstalled `anyio` deprecation
  warning remained.
- Real Llama/Kaggle design run: `NOT RUN`.

## 2026-11-11 — Local-to-Kaggle execution loop

Classification: engineering infrastructure, CPU tests and local fake-backend
smoke. No model inference.

- Audited the repository: Stage 0/1 GO; Stage 2 code complete, real run `NOT
  RUN` (no Kaggle evidence in the repository). Latest completed stage: 1.
- Local workspace: Windows 11, Python 3.12.10 (installed per-user), Git 2.37,
  Kaggle CLI 2.2.5 in `.venv`. Benchmark cloned at the audited commit with LF
  line endings (see `docs/debug_log.md` D1, D2).
- Existing suite: 71 passed. Local `rulegate.stage2 smoke` on the official 18
  design requests: 18 + 162 synthetic calls, all parsed.
- Added `kaggle_exec/runner.py` (remote script kernel) and
  `kaggle_exec/controller.py` (push, poll, fetch, report, history).
- Added `rulegate.stage2 smoke-gpu`: real-model diagnostic on the first N design
  requests using the same baselines and shared verifier; parse failures are
  recorded per request/policy instead of aborting.
- Added explicit `--dtype` (T4 profile: `float16`, unquantized), multi-GPU
  device metadata, load time, and an opt-in private raw-response recorder.
- Model revision candidate: `0e9e39f249a16976918f6564b8830bc894c89659`
  (Hugging Face `main`, public API). Gated with manual approval.
- Full suite after changes: 107 passed.
- Kaggle GPU runs: `NOT RUN` — local Kaggle CLI is not authenticated yet.

## 2026-11-11 — Kaggle probe (run `20261111T123836Z-probe-bb70169f`)

Classification: remote environment probe. No model weights loaded, no inference.

- Code `bb70169f`; kernel `edudum/rulegate-runner` v1 (private, GPU, Internet).
- Kaggle status `COMPLETE`; runner status `probe_incomplete` (expected).
- GPU: 2 x Tesla T4, 14.6 GiB each, compute capability 7.5, no native bf16
  (confirms the float16 profile). torch `2.11.0+cu130`, transformers `4.57.6`,
  accelerate `1.15.0`, huggingface_hub `0.36.2` (all preinstalled versions
  satisfied the requirements).
- Code and benchmark clones verified at the pinned commits; remote CPU tests
  `107 passed`.
- Blocker: `HF_TOKEN` Kaggle secret not attached to the kernel (user action).
  Report: `results/dev/reports/20261111T123836Z-probe-bb70169f.md`.

## 2026-11-11 — First real Llama inference (smoke, 2 design requests)

Classification: development smoke on the design split. Not a Stage 2 result.

- Runs v2–v4: blocked on token delivery (Kaggle Secrets are not delivered to
  API-pushed kernels; `docs/debug_log.md` D3). Switched, with user approval,
  to a private Kaggle dataset holding the token. v5: invalid token value (D4).
- Run `20261111T130925Z-smoke-gpu-096c8150` (code `096c815`, kernel v6):
  Llama-3.1-8B-Instruct @ `0e9e39f249a16976918f6564b8830bc894c89659`,
  unquantized float16 on 2 x Tesla T4 (cc 7.5), `device_map=auto`
  (15/21 modules), load 138 s, greedy, `max_new_tokens=128`, seed 484654.
- Calls: Single Prompting 2 (949 input / 256 output tokens, 22.6 s);
  Full Sequential with Both 18 (4,945 / 2,304 tokens, 173.7 s). 0 backend
  failures; **0/20 outputs parsed** (v1 prompt format, D5).
- Next: v2 prompt templates (`docs/prompt_versions.md`), then repeat the smoke.

## 2026-11-11 — v2 smoke and Stage 2 design run (GO)

Classification: development model runs on the design split only.

- Smoke `20261111T132039Z-smoke-gpu-bb8ba307` (code `bb8ba30`, v7): v2
  prompts, 2 requests, 20/20 outputs parsed; 0.71 s per verifier call.
- Stage 2 `20261111T132516Z-run-design-8c58fa30` (code `8c58fa3`, v8):
  18 requests; Single Prompting 18 calls (8,202/221 tokens, 23.8 s), Full
  Sequential with Both 162 calls (45,828/1,134 tokens, 117.5 s); 180/180
  parsed; mean policy F1 0.2457 vs 0.3407; exact-match accuracy 0.1111 both.
  `rulegate.stage2_gate`: **GO** (17/17 checks).
- Next: Stage 3 preparation (plain and action-aware screening), CPU only.

## 2026-11-11 — Stage 3 preparation (CPU only)

Classification: implementation and synthetic tests. No screening model run.

- Added versioned `plain-screening-v1` and `action-aware-screening-v1`
  templates, the action-aware parser, per-call generation caps, the Stage 3
  runner/report (`rulegate.stage3`) and Kaggle mode `stage3-design`.
- Synthetic fake-backend run on the official 18 design requests: full
  reference 162 calls; each screening condition 18 screening + 54 verifier
  calls (fake screen retains three policies). Infrastructure check only.
- Full suite: 154 passed. Plan and open decisions: `docs/stage3_plan.md`.

## 2026-11-11 — Stage 3 screening pilot (GO for action-aware)

Classification: development model run on the design split only.

- Run `20261111T161052Z-stage3-design-9469a85c` (code `9469a85`, v9): full
  Sequential with Both, Single Prompting, plain and action-aware screening in
  one session; same model, revision, dtype, decoding and verifier as Stage 2.
- Action-aware: 9/9 gold retention, mean 3.44 verified policies, 0 invalid
  screens, 80 calls (50.6% fewer than 162), F1 0.3980 vs 0.3407, latency 2.4x
  full. Plain: 9/9, mean 4.44, 98 calls. Stage 3 gate: action-aware **GO**,
  plain CONTINUE (ablation, not iterated). Details: `docs/stage3_status.md`.
- Fixed a report bug that applied the Stage 2 gate to Stage 3 artifacts.

## 2026-11-11 — Verifier fidelity review: v3 Stage 2 run

Classification: development model run on the design split only.

- Diagnosis of v2 (Stage 2 run `...8c58fa30`): "violated" on 37/153 non-gold
  request-policy pairs (24%), mostly policies 4 and 6; 7/9 compliant requests
  flagged. Paper Llama-8B S.P. with Both implies ~19% of compliant requests
  flagged (~2% per pair).
- v3 (`sequential-both-v3-reimplementation`, code `d5bcd51`) composes both
  reframings into one question. Adoption rule declared before the run: adopt
  if every output parses, independent of F1 or closeness to the paper.
- Run `20261111T164456Z-run-design-d5bcd515` (kernel v10): 162/162 verifier
  outputs parsed; Stage 2 gate GO. Full Sequential: "violated" on 116/153
  non-gold pairs (76%), 9/9 compliant requests flagged, 6.94 policy IDs per
  request, mean policy F1 0.1307 (v2: 0.3407). Single Prompting unchanged
  (0.2457).
- Finding: the literal composition reproduces the paper's S.P. with Request P.
  behaviour for Llama-8B (flags nearly everything), not its S.P. with Both.
  Neither v2 nor v3 reproduces the paper's conservative profile. Adoption is
  pending the research lead's decision (the declared rule says adopt v3; v3
  moves the baseline away from the paper and would favour H1).
- Decision (research lead): keep the v2 verifier; v3 recorded as a rejected
  candidate. Stage 2 GO (`8c58fa3`) and Stage 3 (`9469a85`) runs used v2;
  their recorded template hashes match the active hash, so no rerun is needed.

## 2026-11-11 — Freeze `rulegate-freeze-v1` (no locked-test run yet)

- Manifest `configs/freeze_v1.json` (SHA-256 `1cd7fc27c3e4…`) pins benchmark,
  model revision and decoding, prompt IDs/hashes (Single v2, verifier v2,
  plain-screening v1, action-aware-screening v1), analysis settings and
  hashes of 16 source files. All frozen prompt hashes and settings equal the
  Stage 3 GO run.
- Added `rulegate.stage5` (the only route to the 225 locked requests; settings
  from the verified manifest only; checkpoints per condition), Kaggle mode
  `locked-test` with a one-run-per-freeze guard, and the pre-registered plan
  `docs/frozen_protocol.md`. Stage 3 runners now accept explicit records.
- 175 CPU tests passed. Locked-test inference: `NOT RUN`.

## 2026-11-11 — Stage 5 locked test (H1 GO, H2 FAIL, NOT SUPPORTED)

Classification: confirmatory model run on the locked 225 requests (one run).

- Run `20261111T175000Z-locked-test-3630ff75` (code `3630ff7`, kernel v11,
  freeze `rulegate-freeze-v1`): 4,774 calls, all parsed, 0 invalid screens.
- Action-aware vs full: ΔF1 +0.029, 95% CI [+0.016, +0.040] (H1 GO); 1,195 vs
  2,025 calls, 40.99% fewer (H2 FAIL, threshold 50%). Overall NOT SUPPORTED.
- Mean policy F1: Single 0.322, full 0.194, plain 0.230, action-aware 0.223.
- Details and caveats: `docs/stage5_status.md`.

## 2026-12-20 — Documentation catch-up and analyst export

- Recorded the locked-test result and updated status documents that still
  described Stage 5 as pending. No model run and no change to frozen code.
- The controller labelled locked-test tables "Stage 3 conditions (design
  split)". Fixed in the controller and in the committed report; numbers are
  unchanged.
- Added `scripts/build_handover.py` (CSV export of the local artifacts).

## 2026-12-20 — Extension development round 1 (all three rejected)

Classification: development model run on the 90 new development requests.

- Run `20261220T142222Z-ext-dev-f0854857` (code `f085485`, kernel v12). Verifier
  V2.1: false alarms 210 -> 158, limit 140. Compact v2: gold kept 38/45, limit 43.
  Compact v3: 3.59 verified, limit 3.5.
- Added the one allowed revision (verifier V2.2, compact screen v4), Kaggle mode
  `ext-dev-2`, and a fallback rule, all before the round 2 run.

## 2026-12-20 — Extension development round 2 (both revisions rejected)

Classification: development model run on the 90 new development requests.

- Run `20261220T154030Z-ext-dev-2-a1eef9a1` (code `a1eef9a`, kernel v13), 900
  calls, all parsed. Verifier V2.2: false alarms 29, F1 0.559, gold detected
  31/45, limit 39. Compact v4: 2.78 verified, gold kept 42/45, limit 43.
- Fallback rule selects compact v3 + V2.1. No freeze yet; no test run.
- Added `scripts/compose_ext_dev.py` (all screen x verifier combinations).
- Deviation, on the research lead's request: one more verifier prompt (V2.3,
  matching rule only), Kaggle mode `ext-dev-3`, limits unchanged, written before
  its run.

## 2026-12-20 — Extension development round 3 (V2.3 accepted)

Classification: development model run on the 90 new development requests.

- Run `20261220T181105Z-ext-dev-3-1029f1bd` (code `1029f1b`, kernel v14), 810
  calls, all parsed. V2.3: F1 0.435, gold detected 44/45, false alarms 106.
- Plan selects compact v3 + V2.3 (F1 0.461, 49.0% fewer calls). No freeze yet;
  no test run.

## 2026-12-20 — Freeze `rulegate-freeze-v2` (test not run yet)

- Primary system compact v4 + V2.3, chosen by the research lead against the
  written rule (v3); recorded as the second deviation in `docs/extension_plan.md`.
- Manifest `configs/freeze_v2.json` pins 19 source files, prompts, model settings,
  the 90 test texts and labels, and the H1/H2 rules. Added `rulegate.heldout` and
  Kaggle mode `ext-test`. The run stores outputs only; scoring waits for the team's
  label check. `rulegate-freeze-v1` is unchanged.
- Label check: the research lead reported the team's confirmation of all 90 test
  labels in chat ("Etiketler onaylı") while the run was in progress and before
  any score was computed. No label was changed; the frozen label hash still
  matches. `review.csv` itself holds no per-row marks.

## 2026-12-20 — Held-out extension test (freeze-v2): SUPPORTED

Classification: confirmatory run on the 90 new held-out requests, scored once
after the team's label confirmation.

- Run `20261220T201404Z-ext-test-12ad4b55` (code `12ad4b5`, kernel v15), six
  conditions, 2,829 calls, all parsed, no invalid screens, 6,820 s.
- Primary rulegate_v4_v2_3 vs full_v2_3: F1 0.416 vs 0.354, delta +0.062
  [+0.020, +0.103] (H1 GO); 57.2% fewer calls (H2 GO); 11.7 vs 25.5 s/request.
- Ablation v3 + V2.3: +0.034 [+0.009, +0.063], 51.0% fewer calls. Old v1 + V2
  vs old full V2: +0.034, 53.7% fewer calls. Single Prompting F1 0.401,
  compliant recall 0.333.
- Score: `results/extension_test/20261220T201404Z-ext-test-12ad4b55-score.md`.
  No prompt changes after this result.

## 2026-12-21 — Exploratory benchmark run planned (freeze-v2 on the 225 requests)

- Research lead's request: run the frozen final system on the original 225
  requests to check whether the held-out result is a property of the new data.
- Plan and rules written before the run in `docs/extension_plan.md`; classified
  exploratory. Added `rulegate.bench_explore` and Kaggle mode `bench-explore`
  (own one-run guard per freeze and mode). No frozen file changed; freeze-v2
  manifest still `754f061a…`.

## 2026-12-21 — Exploratory benchmark run (freeze-v2 on the 225 requests): NOT SUPPORTED

Classification: exploratory (requests already used in Phase 1).

- Run `20261221T085633Z-bench-explore-2f2986d5` (code `2f2986d`, kernel v16),
  4 conditions, all parsed, no invalid screens, 13,007 s.
- v4 + V2.3 vs full V2.3: F1 0.353 vs 0.318, +0.035 [+0.020, +0.051] (H1 GO);
  44.3% fewer calls (H2 FAIL). v3: +0.028, 38.3%.
- Next to freeze-v1: full V2.3 vs old full V2 +0.123; v4 vs old full V2
  +0.159. Single Prompting identical to the freeze-v1 run.
- Compare: `results/bench_explore/20261221T085633Z-bench-explore-2f2986d5-compare.md`.
  No prompt changes after this result.
