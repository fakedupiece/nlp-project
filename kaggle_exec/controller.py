"""Local controller for RuleGate Kaggle GPU runs.

Submits ``kaggle_exec/runner.py`` as a private script kernel with the installed
Kaggle CLI, waits for the remote session, downloads its outputs and writes a
short report. A run is never considered successful because the upload worked or
because Kaggle reports ``COMPLETE``: the runner's own ``status.json`` (written
inside the remote session) and the downloaded artifacts are authoritative.

Usage (from the repository root, inside the project virtualenv)::

    python kaggle_exec/controller.py doctor
    python kaggle_exec/controller.py run --mode probe
    python kaggle_exec/controller.py run --mode smoke-gpu --limit 2 --model-revision <sha>
    python kaggle_exec/controller.py run --mode run-design --model-revision <sha>
    python kaggle_exec/controller.py status
    python kaggle_exec/controller.py fetch --run-id <id>
    python kaggle_exec/controller.py report --run-id <id>

The code commit must already be on ``origin`` because the remote session clones
it from GitHub. Local run folders live in the git-ignored
``results/dev/runs/kaggle``; reviewed reports go to ``results/dev/reports`` and
one line per run is appended to ``results/dev/kaggle_run_history.jsonl``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_TEMPLATE = Path(__file__).resolve().parent / "runner.py"
RUNS_ROOT = REPO_ROOT / "results" / "dev" / "runs" / "kaggle"
REPORTS_ROOT = REPO_ROOT / "results" / "dev" / "reports"
HISTORY_FILE = REPO_ROOT / "results" / "dev" / "kaggle_run_history.jsonl"

KERNEL_SLUG = "rulegate-runner"
# Kaggle Secrets are not delivered to API-pushed kernels (kaggle-api issue #582),
# so the Hugging Face token comes from a private dataset holding only this file.
TOKEN_DATASET_SLUG = "rulegate-hf-token"
TOKEN_FILE = "hf_token.txt"
KERNEL_TITLE = "RuleGate Runner"
CODE_FILE = "rulegate_runner.py"
DEFAULT_ACCELERATOR = "NvidiaTeslaT4"
# Kaggle T4 (compute capability 7.5) has no native bfloat16; float16 across the
# two T4s holds the unquantized 8B model (~16 GB of weights in ~30 GB of VRAM).
DEFAULT_DTYPE = "float16"
DEFAULT_REPO_URL = "https://github.com/fakedupiece/nlp-project.git"
BENCHMARK_URL = "https://github.com/PedroCV/policy-compliance-requests-AI.git"
TERMINAL_STATES = {"COMPLETE", "ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"}
ACTIVE_STATES = {"QUEUED", "RUNNING", "NEW_SCRIPT"}
SENTINEL = '"""__RULEGATE_RUN_CONFIG__"""'
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_TIMEOUTS = {
    "probe": 1800,
    "smoke-gpu": 3600,
    "run-design": 7200,
    "stage3-design": 7200,
    "ext-dev": 10800,
    "ext-dev-2": 10800,
    "ext-dev-3": 10800,
    "ext-test": 14400,
    "bench-explore": 21600,
    "locked-test": 21600,
}
LOCKED_REPORTS_ROOT = REPO_ROOT / "results" / "locked_test"
FREEZE_MANIFEST = "configs/freeze_v1.json"
FREEZE_MANIFESTS = {"locked-test": FREEZE_MANIFEST, "ext-test": "configs/freeze_v2.json",
                    "bench-explore": "configs/freeze_v2.json"}
EXTENSION_REPORTS_ROOT = REPO_ROOT / "results" / "extension_test"
BENCH_EXPLORE_REPORTS_ROOT = REPO_ROOT / "results" / "bench_explore"
COMPLETED_STATES = {"ok", "completed_with_parse_failures"}


class ControllerError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Small process helpers


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def kaggle_executable() -> str:
    scripts = Path(sys.executable).parent
    for name in ("kaggle.exe", "kaggle"):
        candidate = scripts / name
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("kaggle")
    if not found:
        raise ControllerError("Kaggle CLI not found; pip install kaggle in the venv")
    return found


def run_process(
    command: Sequence[str],
    *,
    cwd: Path = REPO_ROOT,
    check: bool = False,
    timeout: float | None = 600,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    result = subprocess.run(
        list(command),
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=timeout,
        check=False,
    )
    if check and result.returncode != 0:
        raise ControllerError(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"{result.stdout}\n{result.stderr}"
        )
    return result


def kaggle(*args: str, timeout: float | None = 600) -> subprocess.CompletedProcess[str]:
    return run_process([kaggle_executable(), *args], timeout=timeout)


def git(*args: str, check: bool = True) -> str:
    return run_process(["git", *args], check=check).stdout.strip()


# --------------------------------------------------------------------------
# Kaggle account, kernel and commit checks


def kaggle_username() -> str:
    """Return the authenticated Kaggle username (never prints credentials)."""

    code = (
        "import sys\n"
        "from kaggle.api.kaggle_api_extended import KaggleApi\n"
        "api = KaggleApi()\n"
        "try:\n"
        "    api.authenticate()\n"
        "except SystemExit:\n"
        "    sys.exit(3)\n"
        "print('KAGGLE_USER=' + str(api.config_values.get('username', '')))\n"
    )
    result = run_process([sys.executable, "-c", code], timeout=120)
    match = re.search(r"KAGGLE_USER=(\S+)", result.stdout)
    if result.returncode != 0 or not match:
        raise ControllerError(
            "Kaggle CLI is not authenticated. Run `kaggle auth login` (browser "
            "OAuth) or save an API token to ~/.kaggle/access_token, then retry."
        )
    return match.group(1)


def dataset_privacy(ref: str) -> bool | None:
    """Return True/False for an existing dataset's privacy, None if not found."""

    owner, _, slug = ref.partition("/")
    code = (
        "import sys\n"
        "from kaggle.api.kaggle_api_extended import KaggleApi\n"
        "from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest\n"
        "api = KaggleApi()\n"
        "api.authenticate()\n"
        "request = ApiGetDatasetRequest()\n"
        f"request.owner_slug = {owner!r}\n"
        f"request.dataset_slug = {slug!r}\n"
        "try:\n"
        "    with api.build_kaggle_client() as client:\n"
        "        dataset = client.datasets.dataset_api_client.get_dataset(request)\n"
        "except Exception as exc:\n"
        "    print('DATASET_MISSING ' + type(exc).__name__)\n"
        "    sys.exit(0)\n"
        "print('DATASET_PRIVATE=' + str(bool(dataset.is_private)))\n"
    )
    result = run_process([sys.executable, "-c", code], timeout=120)
    match = re.search(r"DATASET_PRIVATE=(True|False)", result.stdout)
    return None if not match else match.group(1) == "True"


def require_private_token_dataset(ref: str) -> None:
    private = dataset_privacy(ref)
    if private is None:
        raise ControllerError(
            f"token dataset {ref} was not found. Create it (private) with "
            "`kaggle datasets create -p <folder>`; see docs/kaggle_execution.md."
        )
    if not private:
        raise ControllerError(
            f"token dataset {ref} is PUBLIC. Make it private or delete it and "
            "revoke that Hugging Face token immediately."
        )


def locked_test_history(freeze_sha: str, mode: str | None = None) -> list[dict[str, Any]]:
    """Earlier frozen-test runs of the same freeze (and mode), from the committed history."""

    if not HISTORY_FILE.is_file():
        return []
    entries = [json.loads(line) for line in HISTORY_FILE.read_text(encoding="utf-8").splitlines() if line]
    return [
        entry
        for entry in entries
        if entry.get("mode") in FREEZE_MANIFESTS
        and entry.get("freeze_manifest_sha256") == freeze_sha
        and (mode is None or entry.get("mode") == mode)
    ]


def check_locked_test_allowed(
    freeze_sha: str, *, confirmed: bool, rerun_reason: str | None, mode: str | None = None
) -> None:
    """One confirmatory run per freeze; reruns only after a documented failure."""

    if not confirmed:
        raise ControllerError(
            "a frozen test runs once per freeze; pass --confirm-locked-test"
        )
    previous = locked_test_history(freeze_sha, mode)
    completed = [e for e in previous if e.get("runner_final_status") in COMPLETED_STATES]
    if completed:
        raise ControllerError(
            f"freeze {freeze_sha[:12]} already has a completed locked-test run "
            f"({completed[0]['run_id']}); a new confirmatory run needs a new freeze"
        )
    if previous and not rerun_reason:
        raise ControllerError(
            f"{len(previous)} earlier locked-test attempt(s) for this freeze did not complete; "
            "pass --rerun-reason describing the infrastructure failure"
        )


def require_clean_tree() -> None:
    if git("status", "--porcelain", check=False):
        raise ControllerError("a frozen test requires a clean, committed working tree")


def parse_status(output: str) -> tuple[str | None, str | None]:
    """Parse ``kaggle kernels status`` output into (STATE, failure message)."""

    match = re.search(r'has status "([^"]+)"', output)
    if not match:
        return None, None
    state = match.group(1).split(".")[-1].strip().upper()
    failure = re.search(r'Failure message: "(.*)"', output)
    return state, failure.group(1) if failure else None


def kernel_status(ref: str) -> tuple[str | None, str | None, str]:
    result = kaggle("kernels", "status", ref, timeout=120)
    text = (result.stdout or "") + (result.stderr or "")
    state, failure = parse_status(text)
    return state, failure, text.strip()


def parse_push_output(output: str) -> tuple[int | None, str | None]:
    if "Kernel push error" in output:
        raise ControllerError(output.strip())
    match = re.search(r"Kernel version (\d+) successfully pushed", output)
    url = re.search(r"(https://www\.kaggle\.com/\S+)", output)
    if not match:
        raise ControllerError(f"push did not report a pushed version:\n{output.strip()}")
    return int(match.group(1)), url.group(1) if url else None


def resolve_commit(ref: str) -> str:
    sha = git("rev-parse", "--verify", f"{ref}^{{commit}}").lower()
    if not COMMIT_RE.fullmatch(sha):
        raise ControllerError(f"could not resolve {ref} to a commit")
    return sha


def ensure_commit_on_origin(sha: str) -> list[str]:
    run_process(["git", "fetch", "--quiet", "origin"], timeout=300)
    branches = [
        line.strip()
        for line in git("branch", "-r", "--contains", sha, check=False).splitlines()
        if line.strip()
    ]
    if not branches:
        raise ControllerError(
            f"commit {sha} is not on origin; the Kaggle session clones from GitHub. "
            "Push it (e.g. git push origin HEAD) and retry."
        )
    return branches


# --------------------------------------------------------------------------
# Kernel bundle


def build_run_config(args: argparse.Namespace, code_commit: str, run_id: str) -> dict[str, Any]:
    from rulegate.stage2 import BENCHMARK_COMMIT, DEFAULT_MODEL_ID, DEFAULT_SEED

    revision = args.model_revision
    if args.mode in {
        "run-design", "stage3-design", "ext-dev", "ext-dev-2", "ext-dev-3", *FREEZE_MANIFESTS
    } and not COMMIT_RE.fullmatch(revision or ""):
        raise ControllerError(f"{args.mode} requires --model-revision <40-char HF commit>")
    if revision not in (None, "resolve") and not COMMIT_RE.fullmatch(revision):
        raise ControllerError("--model-revision must be a 40-char commit or 'resolve'")
    config: dict[str, Any] = {
        "run_id": run_id,
        "mode": args.mode,
        "repo_url": args.repo_url,
        "code_commit": code_commit,
        "benchmark_url": BENCHMARK_URL,
        "benchmark_commit": BENCHMARK_COMMIT,
        "model_id": DEFAULT_MODEL_ID,
        "model_revision": revision or "resolve",
        "quantization": args.quantization,
        "dtype": args.dtype,
        "max_new_tokens": args.max_new_tokens,
        "max_attempts": args.max_attempts,
        "seed": DEFAULT_SEED,
        "hf_secret_name": "HF_TOKEN",
        "hf_token_dataset": getattr(args, "hf_token_dataset_ref", None),
        "hf_token_file": TOKEN_FILE,
    }
    if args.mode in FREEZE_MANIFESTS:
        config["confirm_locked_test"] = True
        config["manifest"] = FREEZE_MANIFESTS[args.mode]
        config["freeze_manifest_sha256"] = getattr(args, "freeze_manifest_sha256", None)
        config["rerun_reason"] = getattr(args, "rerun_reason", None)
    if args.mode == "stage3-design":
        conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
        if not conditions or not set(conditions) <= {"plain", "action-aware"}:
            raise ControllerError("--conditions must list plain and/or action-aware")
        config["conditions"] = conditions
        config["limit"] = 18 if args.limit is None else args.limit
        if not 1 <= config["limit"] <= 18:
            raise ControllerError("--limit must be between 1 and 18 design requests")
    if args.mode == "smoke-gpu":
        args.limit = 2 if args.limit is None else args.limit
        if not 1 <= args.limit <= 18:
            raise ControllerError("--limit must be between 1 and 18 design requests")
        config["limit"] = args.limit
    return config


def render_runner(config: dict[str, Any]) -> str:
    template = RUNNER_TEMPLATE.read_text(encoding="utf-8")
    if template.count(SENTINEL) != 1:
        raise ControllerError("runner template must contain the config sentinel once")
    payload = json.dumps(config, sort_keys=True)
    if '"""' in payload or payload.endswith("\\"):
        raise ControllerError("run config cannot be embedded safely")
    # The template line is ``RUN_CONFIG_JSON = r"""<sentinel>"""``; the raw-string
    # prefix stays in place and only the quoted sentinel is replaced.
    return template.replace(SENTINEL, '"""' + payload + '"""', 1)


def kernel_metadata(
    owner: str, accelerator: str, dataset_sources: Sequence[str] = ()
) -> dict[str, Any]:
    """Kernel settings; ``accelerator='none'`` gives a CPU session (probe only)."""

    metadata: dict[str, Any] = {
        "id": f"{owner}/{KERNEL_SLUG}",
        "title": KERNEL_TITLE,
        "code_file": CODE_FILE,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": accelerator != "none",
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": list(dataset_sources),
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    if accelerator != "none":
        metadata["machine_shape"] = accelerator
    return metadata


def write_kernel_bundle(run_dir: Path, config: dict[str, Any], owner: str, accelerator: str) -> Path:
    kernel_dir = run_dir / "kernel"
    kernel_dir.mkdir(parents=True, exist_ok=False)
    rendered = render_runner(config)
    (kernel_dir / CODE_FILE).write_text(rendered, encoding="utf-8", newline="\n")
    sources = [config["hf_token_dataset"]] if config.get("hf_token_dataset") else []
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(kernel_metadata(owner, accelerator, sources), indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    compile(rendered, CODE_FILE, "exec")
    return kernel_dir


# --------------------------------------------------------------------------
# Run records


def run_dir_for(run_id: str) -> Path:
    return RUNS_ROOT / run_id


def load_record(run_id: str) -> dict[str, Any]:
    path = run_dir_for(run_id) / "run_record.json"
    if not path.is_file():
        raise ControllerError(f"no local run record for {run_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_record(record: dict[str, Any]) -> None:
    path = run_dir_for(record["run_id"]) / "run_record.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def latest_run_id() -> str:
    if not RUNS_ROOT.is_dir():
        raise ControllerError("no local Kaggle runs yet")
    runs = sorted(p.name for p in RUNS_ROOT.iterdir() if (p / "run_record.json").is_file())
    if not runs:
        raise ControllerError("no local Kaggle runs yet")
    return runs[-1]


# --------------------------------------------------------------------------
# Wait, fetch, report


def wait_for_completion(record: dict[str, Any], *, interval: float, max_wait: float) -> str:
    ref = record["kernel_ref"]
    started = time.monotonic()
    last_state = None
    while True:
        state, failure, text = kernel_status(ref)
        if state != last_state:
            print(f"[{_utc_now()}] {ref}: {state or text}", flush=True)
            record.setdefault("status_history", []).append(
                {"at": _utc_now(), "state": state, "failure": failure}
            )
            save_record(record)
            last_state = state
        if state in TERMINAL_STATES:
            record["kaggle_status"] = state
            record["kaggle_failure_message"] = failure
            save_record(record)
            return state
        if time.monotonic() - started > max_wait:
            record["kaggle_status"] = f"WAIT_TIMEOUT_{state}"
            save_record(record)
            return record["kaggle_status"]
        time.sleep(interval)


def fetch_outputs(record: dict[str, Any]) -> Path:
    output_dir = run_dir_for(record["run_id"]) / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    ref = record["kernel_ref"]
    if record.get("kernel_version"):
        ref = f"{ref}/{record['kernel_version']}"
    result = kaggle("kernels", "output", ref, "-p", str(output_dir), "-o", "-q", timeout=1800)
    if result.returncode != 0:
        # Older versions may not accept the version suffix; fall back to latest.
        result = kaggle(
            "kernels", "output", record["kernel_ref"], "-p", str(output_dir), "-o", "-q",
            timeout=1800,
        )
    record["fetch_exit_code"] = result.returncode
    record["fetch_message"] = (result.stdout + result.stderr).strip()[-2000:]
    logs = kaggle("kernels", "logs", ref, timeout=600)
    if logs.returncode == 0 and logs.stdout.strip():
        (output_dir / "kernel_logs.txt").write_text(logs.stdout, encoding="utf-8")
    save_record(record)
    return output_dir


def _find(output_dir: Path, name: str) -> Path | None:
    matches = sorted(output_dir.rglob(name))
    return matches[0] if matches else None


def _load_json(path: Path | None) -> Any:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _gib(value: Any) -> str:
    return f"{int(value) / 1024**3:.1f} GiB" if isinstance(value, (int, float)) else "n/a"


def _method_rows(artifacts: Path) -> list[dict[str, Any]]:
    rows = []
    for label, filename in (
        ("Single Prompting", "single_calls.jsonl"),
        ("Full Sequential with Both", "full_sequential_calls.jsonl"),
    ):
        calls = _load_jsonl(artifacts / filename)
        if not calls:
            continue
        requests = {call["request_id"] for call in calls}
        known = [c for c in calls if c.get("input_tokens") is not None]
        elapsed = sum(float(c.get("elapsed_seconds") or 0.0) for c in calls)
        rows.append(
            {
                "method": label,
                "requests": len(requests),
                "calls": len(calls),
                "calls_per_request": len(calls) / len(requests),
                "input_tokens": sum(int(c["input_tokens"]) for c in known),
                "output_tokens": sum(int(c["output_tokens"] or 0) for c in known),
                "latency_seconds": elapsed,
                "mean_latency_seconds": elapsed / len(calls),
                "failed_calls": sum(1 for c in calls if not c.get("success")),
                "parse_status": dict(sorted(Counter(c["parse_status"] for c in calls).items())),
            }
        )
    return rows


def _metric_lines(summary: dict[str, Any]) -> list[str]:
    lines = []
    for key, label in (
        ("single_prompting_metrics", "Single Prompting"),
        ("full_sequential_both_metrics", "Full Sequential with Both"),
        ("single_prompting_subset_metrics", "Single Prompting (subset only)"),
        ("full_sequential_both_subset_metrics", "Full Sequential with Both (subset only)"),
    ):
        metrics = summary.get(key)
        if not metrics:
            continue
        policy = metrics["policy"]
        requests = metrics["requests"]
        per_policy = ", ".join(
            f"{p['policy_id']}:{p['f1']:.2f}" for p in policy["policies"]
        )
        lines.append(
            f"| {label} | {policy['mean_f1']:.4f} | {requests['exact_match_accuracy']:.4f} "
            f"| {requests['compliant_recall']:.4f} "
            f"| {requests['violating_request_detection_recall']:.4f} | {per_policy} |"
        )
    return lines


def _stage3_lines(summary: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    """Report rows for a ``rulegate.stage3`` summary (IDs and counts only)."""

    title = (
        "Stage 5 conditions (locked 225-request test)"
        if summary.get("stage") == 5
        else "Stage 3 conditions (design split; development evidence only)"
    )
    lines = [
        "",
        f"## {title}",
        "",
        "| Condition | Calls | Calls/request | Input tok | Output tok | Latency s "
        "| Mean policy F1 | Exact-match acc | Parse status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    compact: dict[str, Any] = {}
    for name, entry in summary.get("conditions", {}).items():
        calls = entry["calls"]
        metrics = entry.get("metrics") or {}
        f1 = metrics.get("policy", {}).get("mean_f1")
        acc = metrics.get("requests", {}).get("exact_match_accuracy")
        lines.append(
            f"| {name} | {calls['total_calls']} | {calls['mean_calls_per_request']:.2f} "
            f"| {calls['input_tokens']} | {calls['output_tokens']} "
            f"| {calls['elapsed_seconds']:.1f} | {'n/a' if f1 is None else f'{f1:.4f}'} "
            f"| {'n/a' if acc is None else f'{acc:.4f}'} | {entry['parse_status']} |"
        )
        compact[name] = {"calls": calls["total_calls"], "mean_f1": f1}
    for name, entry in summary.get("conditions", {}).items():
        screening = entry.get("screening")
        if not screening:
            continue
        retention = screening["gold_policy_retention"]
        misses = screening["screening_induced_misses"]
        lines += [
            "",
            f"### {name}",
            "",
            f"- Screens valid {screening['valid_screens']}/{screening['requests']}; "
            f"invalid -> full fallback {screening['invalid_screens_full_fallback']}; "
            f"valid zero-candidate {screening['valid_zero_candidate_screens']}",
            f"- Verified policies per request: mean {screening['mean_verified_policies']:.2f}; "
            f"distribution {screening['candidate_count_distribution']}; labels "
            f"{screening['label_counts']}",
            f"- Mean verified policies: compliant requests "
            f"{screening.get('mean_verified_policies_compliant')}, violating requests "
            f"{screening.get('mean_verified_policies_violating')}; requests with >= 7 verified "
            f"{screening.get('requests_with_at_least_7_verified')}",
            f"- Gold-policy retention (screening recall): {retention['retained']}/"
            f"{retention['violating_requests']}",
            f"- Screening-induced false negatives (proposal definition: full exactly right, "
            f"gold excluded): {misses.get('false_negatives_proposal_definition')}; gold excluded "
            f"although full predicted it {misses['gold_excluded_but_full_detected']}; "
            f"full-verifier positives excluded {misses['full_positives_excluded']}; verdict "
            f"mismatches on retained policies "
            f"{screening['verdict_mismatches_vs_full_on_retained']}",
        ]
        comparison = entry.get("vs_full_sequential_both")
        if comparison:
            delta = comparison["h1_delta_f1"]
            lines += [
                f"- vs Full Sequential with Both ({comparison['note']}): call reduction "
                f"{comparison['h2_call_reduction']:.2%} (H2 rule: {comparison['h2_status']}); "
                f"input-token ratio {comparison['token_ratio_input']:.2f}, latency ratio "
                f"{comparison['latency_ratio']:.2f}",
                f"- Delta mean policy F1 {delta['point_estimate']:+.4f}, 95% paired bootstrap "
                f"CI [{delta['confidence_low']:+.4f}, {delta['confidence_high']:+.4f}] "
                f"(H1 rule: {comparison['h1_status']})",
            ]
            compact[name].update(
                call_reduction=comparison["h2_call_reduction"],
                delta_f1=delta["point_estimate"],
                ci_low=delta["confidence_low"],
                gold_retention=retention["retained"],
            )
    gates = summary.get("stage3_gate") or {}
    if gates:
        lines += ["", "## Stage 3 gate (stage-gate plan, provisional engineering gate)", ""]
        for name, gate in gates.items():
            lines.append(f"- **{name}** ({gate['role']}): **{gate['decision']}**")
            lines += [
                f"  - {'PASS' if check['passed'] else 'FAIL'} `{check['name']}`: {check['detail']}"
                for check in gate["checks"]
            ]
            if name in compact:
                compact[name]["stage3_gate"] = gate["decision"]
    return lines, compact


def build_report(record: dict[str, Any], output_dir: Path) -> tuple[str, dict[str, Any]]:
    """Return (markdown report, compact history entry). No raw model text."""

    status = _load_json(_find(output_dir, "status.json")) or {}
    environment = _load_json(_find(output_dir, "environment.json")) or {}
    artifacts_summary_path = _find(output_dir, "summary.json")
    artifacts = artifacts_summary_path.parent if artifacts_summary_path else None
    summary = _load_json(artifacts_summary_path) or {}
    metadata = _load_json(artifacts / "run_metadata.json") if artifacts else None
    model = (metadata or {}).get("model") or {}
    facts = status.get("facts", {})

    if status and status.get("run_id") != record["run_id"]:
        runner_state = "MISMATCHED_OUTPUT"
    else:
        runner_state = status.get("final_status", "missing_status_json")
    lines = [
        f"# Kaggle run `{record['run_id']}`",
        "",
        f"- Mode: `{record['mode']}`; classification: "
        f"`{summary.get('classification', 'n/a')}`; locked test used: "
        f"`{summary.get('locked_test_used', False)}`",
        f"- Code commit: `{record['code_commit']}`",
        f"- Kernel: `{record['kernel_ref']}` version `{record.get('kernel_version')}`; "
        f"accelerator requested `{record['accelerator']}`",
        f"- Kaggle status: `{record.get('kaggle_status')}`"
        + (
            f" (failure message: {record['kaggle_failure_message']})"
            if record.get("kaggle_failure_message")
            else ""
        ),
        f"- Runner final status: **`{runner_state}`**",
    ]
    if status.get("blocker"):
        lines.append(f"- Blocker: {status['blocker']}")
    lines += ["", "## Stages", "", "| Stage | Status | Seconds | Detail |", "| --- | --- | ---: | --- |"]
    for stage in status.get("stages", []):
        detail = (stage.get("detail") or "").replace("|", "/").replace("\n", " ")[:300]
        lines.append(f"| {stage['name']} | {stage['status']} | {stage['seconds']:.1f} | {detail} |")

    torch_facts = environment.get("torch") or {}
    packages = facts.get("packages_after_install") or environment.get("packages_preinstalled") or {}
    lines += ["", "## Runtime", ""]
    for device in torch_facts.get("devices") or []:
        lines.append(
            f"- GPU {device['index']}: {device['name']}, {_gib(device['total_memory_bytes'])}, "
            f"compute capability {device['compute_capability']}"
        )
    if not torch_facts.get("devices"):
        lines.append(f"- CUDA available: `{torch_facts.get('cuda_available')}`")
    lines.append(
        f"- torch `{torch_facts.get('torch_version')}` (CUDA build "
        f"`{torch_facts.get('torch_cuda_build')}`); native bf16: `{torch_facts.get('bf16_native')}`"
    )
    lines.append(
        "- Packages: "
        + ", ".join(f"{k} `{v}`" for k, v in sorted(packages.items()) if v is not None)
    )
    if facts.get("cpu_tests"):
        lines.append(f"- Remote CPU tests: `{facts['cpu_tests']}`")
    lines.append(f"- HF secret available: `{facts.get('hf_secret_available')}`")
    if facts.get("hf_secret_error"):
        lines.append(f"- HF secret lookup error: `{facts['hf_secret_error']}`")
    if facts.get("kaggle_session"):
        lines.append(f"- Kaggle session: `{json.dumps(facts['kaggle_session'])}`")
    if "hf_token_source" in facts:
        lines.append(f"- HF token source: `{facts.get('hf_token_source')}`")
    access = facts.get("model_access") or {}
    if access:
        lines.append(
            f"- Model access: `{access.get('model_id')}` resolved revision "
            f"`{access.get('resolved_revision')}` (checkpoint dtype "
            f"`{access.get('config_torch_dtype')}`)"
        )

    if model:
        device_counts = Counter(device for _, device in model.get("device_map") or [])
        lines += [
            "",
            "## Model configuration",
            "",
            f"- `{model.get('model_id')}` @ `{model.get('resolved_revision')}`",
            f"- quantization `{model.get('quantization')}`, requested dtype "
            f"`{model.get('requested_dtype')}`, loaded dtype `{model.get('dtype')}`",
            f"- greedy decoding (`do_sample={model.get('do_sample')}`, temperature "
            f"{model.get('temperature')}), max_new_tokens {model.get('max_new_tokens')}, "
            f"seed {model.get('seed')}",
            f"- load time {model.get('load_seconds') or 0:.1f}s; device map modules per device "
            f"{dict(device_counts)}; memory after load "
            + ", ".join(_gib(v) for v in model.get("memory_allocated_bytes_after_load") or []),
            f"- transformers `{model.get('transformers_version')}`, accelerate "
            f"`{model.get('accelerate_version')}`, torch `{model.get('torch_version')}`, "
            f"CUDA `{model.get('cuda_version')}`",
        ]

    rows = _method_rows(artifacts) if artifacts else []
    history_calls: dict[str, Any] = {}
    if rows:
        lines += [
            "",
            "## Measured calls",
            "",
            "| Method | Requests | Calls | Calls/request | Input tok | Output tok "
            "| Latency s | s/call | Failed calls | Parse status |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for row in rows:
            lines.append(
                f"| {row['method']} | {row['requests']} | {row['calls']} "
                f"| {row['calls_per_request']:.2f} | {row['input_tokens']} "
                f"| {row['output_tokens']} | {row['latency_seconds']:.1f} "
                f"| {row['mean_latency_seconds']:.2f} | {row['failed_calls']} "
                f"| {row['parse_status']} |"
            )
            history_calls[row["method"]] = {
                k: row[k] for k in ("requests", "calls", "input_tokens", "output_tokens",
                                    "latency_seconds", "failed_calls")
            }
    if summary.get("stage") == "ext-dev":
        lines += summary["report_lines"]
        history_calls = {
            name: {k: c[k] for k in ("mean_policy_f1", "gold_detected", "false_alarms",
                                     "calls_per_request")}
            for name, c in summary["conditions"].items()
        }
    if summary.get("stage") == "ext-test":  # costs only; quality is scored later
        lines += summary["report_lines"]
        history_calls = summary["costs"]
    if summary.get("stage") == "bench-explore":
        lines += summary["report_lines"]
        history_calls = {
            name: {k: c[k] for k in ("mean_policy_f1", "gold_detected", "false_alarms",
                                     "calls_per_request", "mean_wall_seconds")}
            for name, c in summary["conditions"].items()
        }
    if summary.get("stage") in (3, 5):
        stage3_lines, history_calls = _stage3_lines(summary)
        lines += stage3_lines
        lines += ["", f"All verifier outputs parsed: `{summary.get('all_verdicts_parsed')}`"]
    confirmatory = summary.get("confirmatory")
    if confirmatory:
        lines += ["", "## Confirmatory decision (pre-registered, docs/frozen_protocol.md)", ""]
        if "h1" in confirmatory:
            delta = confirmatory["h1_delta_f1"]
            lines += [
                f"- Condition: `{confirmatory['condition']}` vs `full_sequential_both`",
                f"- H1: **{confirmatory['h1']}** (delta F1 {delta['point_estimate']:+.4f}, "
                f"95% CI [{delta['confidence_low']:+.4f}, {delta['confidence_high']:+.4f}], "
                "margin -0.05)",
                f"- H2: **{confirmatory['h2']}** (call reduction "
                f"{confirmatory['h2_call_reduction']:.2%}, threshold 50%)",
                f"- Overall: **{confirmatory['overall']}**",
            ]
        else:
            lines.append(f"- {confirmatory['status']}: {confirmatory.get('reason')}")
    if summary.get("freeze"):
        lines.append(f"- Freeze: `{summary['freeze']['freeze_id']}` "
                     f"(`{summary['freeze']['manifest_sha256']}`)")
    metric_lines = _metric_lines(summary)
    if metric_lines:
        lines += [
            "",
            "## Quality (Appendix D policy F1; design split)",
            "",
            "| Method | Mean policy F1 | Exact-match acc | Compliant recall "
            "| Violating detection recall | Per-policy F1 |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
            *metric_lines,
        ]
        if summary.get("subset_metrics_note"):
            lines += ["", f"Note: {summary['subset_metrics_note']}."]
    if "all_outputs_parsed" in summary:
        lines += ["", f"All outputs parsed: `{summary['all_outputs_parsed']}`"]
    gate_decision = None
    if (
        artifacts
        and summary.get("classification") == "development_model"
        and summary.get("stage") not in (3, 5)
    ):
        from rulegate.stage2_gate import evaluate_stage2_gate

        requested = (record.get("config") or {}).get("model_revision")
        gate = evaluate_stage2_gate(
            artifacts,
            expected_model_revision=requested if requested not in (None, "resolve") else None,
        )
        gate_decision = gate.decision
        lines += ["", f"## Stage 2 gate: **{gate.decision}**", ""]
        lines += [
            f"- {'PASS' if check.passed else 'FAIL'} `{check.name}`: {check.detail}"
            for check in gate.checks
        ]

    history = {
        "run_id": record["run_id"],
        "created_at_utc": record["created_at_utc"],
        "mode": record["mode"],
        "code_commit": record["code_commit"],
        "kernel_version": record.get("kernel_version"),
        "kaggle_status": record.get("kaggle_status"),
        "runner_final_status": runner_state,
        "blocker": status.get("blocker"),
        "gpus": [d.get("name") for d in torch_facts.get("devices") or []],
        "model_revision": model.get("resolved_revision") or access.get("resolved_revision"),
        "dtype": model.get("dtype"),
        "quantization": model.get("quantization"),
        "calls": history_calls,
        "all_outputs_parsed": summary.get("all_outputs_parsed"),
        "stage2_gate": gate_decision,
        "freeze_manifest_sha256": (record.get("config") or {}).get("freeze_manifest_sha256"),
        "confirmatory": summary.get("confirmatory"),
    }
    return "\n".join(lines) + "\n", history


def write_local_diagnosis(output_dir: Path, run_dir: Path) -> Path | None:
    """Write raw-response excerpts for parse failures to the git-ignored run dir."""

    raw = _load_jsonl(_find(output_dir, "raw_responses.jsonl"))
    summary_path = _find(output_dir, "summary.json")
    if not raw or summary_path is None:
        return None
    calls = []
    for filename in ("single_calls.jsonl", "full_sequential_calls.jsonl"):
        calls += _load_jsonl(summary_path.parent / filename)
    bad = {
        (c["request_id"], c["method"], c["policy_id"], c["attempt"], c["prompt_hash"])
        for c in calls
        if c["parse_status"] not in {"valid_single_response", "valid_verdict"}
    }
    lines = ["# Local diagnosis (contains raw model text; do not commit)", ""]
    for entry in raw:
        key = (entry["request_id"], entry["method"], entry["policy_id"], entry["attempt"],
               entry["prompt_hash"])
        if key in bad:
            lines.append(
                f"- `{entry['method']}` request `{entry['request_id']}` policy "
                f"`{entry['policy_id']}`: {json.dumps((entry.get('text') or '')[:400])}"
            )
    distinct = Counter((entry.get("text") or "").strip()[:60] for entry in raw)
    lines += ["", "## Most common response prefixes", ""]
    lines += [f"- {count} x {json.dumps(prefix)}" for prefix, count in distinct.most_common(10)]
    path = run_dir / "diagnosis.local.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def finalize(record: dict[str, Any]) -> dict[str, Any]:
    run_dir = run_dir_for(record["run_id"])
    output_dir = fetch_outputs(record)
    report, history = build_report(record, output_dir)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    reports_root = {"locked-test": LOCKED_REPORTS_ROOT, "ext-test": EXTENSION_REPORTS_ROOT,
                    "bench-explore": BENCH_EXPLORE_REPORTS_ROOT}.get(
        record["mode"], REPORTS_ROOT)
    reports_root.mkdir(parents=True, exist_ok=True)
    (reports_root / f"{record['run_id']}.md").write_text(report, encoding="utf-8")
    diagnosis = write_local_diagnosis(output_dir, run_dir)
    record["runner_final_status"] = history["runner_final_status"]
    record["report"] = str((reports_root / f"{record['run_id']}.md").relative_to(REPO_ROOT))
    save_record(record)
    if not record.get("history_written"):
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with HISTORY_FILE.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(history, sort_keys=True) + "\n")
        record["history_written"] = True
        save_record(record)
    print(report)
    if diagnosis:
        print(f"Local raw-response diagnosis: {diagnosis}")
    return history


# --------------------------------------------------------------------------
# Commands


def cmd_doctor(_: argparse.Namespace) -> int:
    print(f"python: {sys.version.split()[0]} ({sys.executable})")
    print("git:", git("--version"))
    print("kaggle:", kaggle("--version").stdout.strip())
    try:
        user = kaggle_username()
    except ControllerError as exc:
        print(f"kaggle auth: NOT AUTHENTICATED - {exc}")
        return 2
    print(f"kaggle auth: OK as {user}")
    state, failure, text = kernel_status(f"{user}/{KERNEL_SLUG}")
    print(f"kernel {user}/{KERNEL_SLUG}: {state or 'not created yet'}")
    if failure:
        print(f"  failure message: {failure}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    code_commit = resolve_commit(args.commit)
    branches = ensure_commit_on_origin(code_commit)
    owner = kaggle_username()
    ref = f"{owner}/{KERNEL_SLUG}"
    state, _, _ = kernel_status(ref)
    if state in ACTIVE_STATES:
        raise ControllerError(f"{ref} is {state}; wait for it or cancel it first")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}-{args.mode}-{code_commit[:8]}"
    run_dir = run_dir_for(run_id)
    if args.accelerator == "none" and args.mode != "probe":
        raise ControllerError("--accelerator none is only allowed for --mode probe")
    if args.mode in FREEZE_MANIFESTS:
        from rulegate import freeze, heldout

        require_clean_tree()
        verify = freeze.verify_manifest if args.mode == "locked-test" else heldout.verify_manifest
        manifest = verify(REPO_ROOT / FREEZE_MANIFESTS[args.mode])
        args.freeze_manifest_sha256 = freeze.manifest_sha256(manifest)
        check_locked_test_allowed(
            args.freeze_manifest_sha256,
            confirmed=args.confirm_locked_test,
            rerun_reason=args.rerun_reason,
            mode=args.mode,
        )
        if args.model_revision not in (None, manifest["model"]["revision"]):
            raise ControllerError("--model-revision differs from the frozen manifest")
        args.model_revision = manifest["model"]["revision"]
        args.dtype = manifest["model"]["dtype"]
        args.quantization = manifest["model"]["quantization"]
    args.hf_token_dataset_ref = None
    if args.hf_token_dataset != "none":
        args.hf_token_dataset_ref = args.hf_token_dataset or f"{owner}/{TOKEN_DATASET_SLUG}"
        require_private_token_dataset(args.hf_token_dataset_ref)
    config = build_run_config(args, code_commit, run_id)
    write_kernel_bundle(run_dir, config, owner, args.accelerator)
    record: dict[str, Any] = {
        "run_id": run_id,
        "created_at_utc": _utc_now(),
        "mode": args.mode,
        "code_commit": code_commit,
        "code_commit_remote_branches": branches,
        "kernel_ref": ref,
        "accelerator": args.accelerator,
        "timeout_seconds": args.timeout,
        "config": config,
    }
    save_record(record)
    print(f"run {run_id}: pushing {ref} (commit {code_commit}, accelerator {args.accelerator})")
    push_args = ["kernels", "push", "-p", str(run_dir / "kernel"), "-t", str(args.timeout)]
    if args.accelerator != "none":
        push_args += ["--accelerator", args.accelerator]
    result = kaggle(*push_args, timeout=600)
    push_text = (result.stdout + result.stderr).strip()
    record["push_output"] = push_text[-2000:]
    save_record(record)
    if result.returncode != 0:
        raise ControllerError(f"kaggle kernels push failed:\n{push_text}")
    version, url = parse_push_output(push_text)
    record.update(kernel_version=version, kernel_url=url, pushed_at_utc=_utc_now())
    save_record(record)
    print(f"pushed version {version}: {url}")
    if args.no_wait:
        return 0
    final_state = wait_for_completion(
        record, interval=args.poll_seconds, max_wait=args.timeout + args.queue_grace
    )
    if final_state not in TERMINAL_STATES:
        print(f"stopped waiting: {final_state}; rerun `fetch --run-id {run_id}` later")
        return 4
    history = finalize(record)
    return 0 if history["runner_final_status"] == "ok" else 1


def cmd_status(args: argparse.Namespace) -> int:
    run_id = args.run_id or latest_run_id()
    record = load_record(run_id)
    state, failure, text = kernel_status(record["kernel_ref"])
    print(f"run {run_id} ({record['mode']}, version {record.get('kernel_version')}): {state or text}")
    if failure:
        print(f"failure message: {failure}")
    return 0


def cmd_wait(args: argparse.Namespace) -> int:
    record = load_record(args.run_id or latest_run_id())
    state = wait_for_completion(record, interval=args.poll_seconds, max_wait=args.max_wait)
    if state in TERMINAL_STATES:
        finalize(record)
        return 0
    return 4


def cmd_fetch(args: argparse.Namespace) -> int:
    record = load_record(args.run_id or latest_run_id())
    state, failure, _ = kernel_status(record["kernel_ref"])
    record["kaggle_status"] = state
    record["kaggle_failure_message"] = failure
    history = finalize(record)
    return 0 if history["runner_final_status"] == "ok" else 1


def cmd_report(args: argparse.Namespace) -> int:
    record = load_record(args.run_id or latest_run_id())
    report, _ = build_report(record, run_dir_for(record["run_id"]) / "output")
    print(report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="check local tools and Kaggle authentication")

    run = sub.add_parser("run", help="push a run, wait, download outputs and report")
    run.add_argument("--mode",
                     choices=("probe", "smoke-gpu", "run-design", "stage3-design", "ext-dev",
                              "ext-dev-2", "ext-dev-3", "ext-test", "bench-explore",
                              "locked-test"),
                     required=True)
    run.add_argument("--confirm-locked-test", action="store_true",
                     help="required for the one run of a frozen test (locked-test, ext-test, "
                          "bench-explore)")
    run.add_argument("--rerun-reason", default=None,
                     help="locked test only: documented reason after a failed attempt")
    run.add_argument("--commit", default="HEAD", help="RuleGate commit (must be on origin)")
    run.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    run.add_argument("--model-revision", default=None,
                     help="40-char Hugging Face commit; smoke/probe may use 'resolve'")
    run.add_argument("--quantization", choices=("none", "4bit"), default="none")
    run.add_argument("--dtype", choices=("auto", "float16", "bfloat16"), default=DEFAULT_DTYPE)
    run.add_argument("--max-new-tokens", type=int, default=128)
    run.add_argument("--max-attempts", type=int, default=1)
    run.add_argument("--limit", type=int, default=None,
                     help="design subset size (smoke-gpu default 2; stage3-design default 18)")
    run.add_argument("--conditions", default="plain,action-aware",
                     help="stage3-design screening conditions")
    run.add_argument("--accelerator", default=DEFAULT_ACCELERATOR,
                     help="Kaggle machine shape, or 'none' for a CPU-only probe")
    run.add_argument("--hf-token-dataset", default=None,
                     help="private dataset holding hf_token.txt (default "
                          f"<user>/{TOKEN_DATASET_SLUG}; 'none' disables)")
    run.add_argument("--timeout", type=int, default=None, help="kernel run limit (s)")
    run.add_argument("--poll-seconds", type=float, default=30.0)
    run.add_argument("--queue-grace", type=float, default=1800.0)
    run.add_argument("--no-wait", action="store_true")

    for name, help_text in (
        ("status", "show Kaggle status for a run (default: latest)"),
        ("wait", "wait for a pushed run, then fetch and report"),
        ("fetch", "download outputs and write the report"),
        ("report", "rebuild the report from downloaded outputs"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--run-id", default=None)
        if name == "wait":
            command.add_argument("--poll-seconds", type=float, default=30.0)
            command.add_argument("--max-wait", type=float, default=7200.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "timeout", None) is None and args.command == "run":
        args.timeout = DEFAULT_TIMEOUTS[args.mode]
    handlers = {
        "doctor": cmd_doctor,
        "run": cmd_run,
        "status": cmd_status,
        "wait": cmd_wait,
        "fetch": cmd_fetch,
        "report": cmd_report,
    }
    try:
        return handlers[args.command](args)
    except ControllerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
