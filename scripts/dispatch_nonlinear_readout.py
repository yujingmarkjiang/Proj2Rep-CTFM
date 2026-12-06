"""Wait for the completed twelve-seed study and reviewed next-stage code, then run it."""

import fcntl
import hashlib
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs/v12"
STATE = ROOT / "results/queue/nonlinear_readout_dispatch.json"
READY = ROOT / "experiments/nonlinear_readout/READY.json"
LAUNCHER = ROOT / "experiments/nonlinear_readout/run_all.sh"
COMPLETE = ROOT / "results/nonlinear_readout_v1/evaluation_complete.json"
SESSION = "copd_nonlinear"


def now():
    return datetime.now(UTC).isoformat()


def note(message):
    print(f"{now()} {message}", flush=True)


def write_state(phase, attempts, dependencies, **extra):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    value = {
        "updated_utc": now(), "phase": phase, "attempts": attempts,
        "poll_seconds": 20, "gpu_indices": list(range(8)),
        "command": "bash experiments/nonlinear_readout/run_all.sh",
        "ready_marker": str(READY.relative_to(ROOT)),
        "dependencies": dependencies, "completion": str(COMPLETE.relative_to(ROOT)), **extra,
    }
    temporary = STATE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(STATE)


def gpu_study_complete():
    reference = {
        p.stem for p in (ROOT / "results/raw_encoder_v12_stress/patients").glob("*.npz")
        if not p.name.endswith(".tmp.npz") and p.stat().st_size
    }
    if len(reference) != 197:
        return False
    for seed in range(1, 13):
        for route in ("raw", "plain"):
            model = f"{route}_encoder_v12" + (f"_seed{seed}" if seed > 1 else "")
            if not all((ROOT / f"checkpoints/{model}/fold{fold}.pt").is_file()
                       and (ROOT / f"results/{model}/fold{fold}.npz").is_file() for fold in range(5)):
                return False
            actual = {
                p.stem for p in (ROOT / f"results/{model}_stress/patients").glob("*.npz")
                if not p.name.endswith(".tmp.npz") and p.stat().st_size
            }
            if actual != reference:
                return False
    return True


def reviewed_code():
    if not READY.is_file():
        return False, "READY.json pending"
    try:
        ready = json.loads(READY.read_text())
        files = ready.get("files", {})
        if ready.get("status") != "ready" or not files:
            return False, "READY requires status ready and nonempty files SHA256 mapping"
        required = {"experiments/nonlinear_readout/run_all.sh", "experiments/nonlinear_readout/protocol.md"}
        if not required <= files.keys():
            return False, "READY must hash the launcher and frozen protocol"
        for name, expected in files.items():
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file():
                return False, f"READY path missing or outside workspace: {name}"
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                return False, f"READY digest mismatch: {name}"
        return True, "reviewed code and protocol hashes match"
    except (OSError, ValueError, TypeError) as error:
        return False, f"READY validation failed: {error}"


def session_running():
    return subprocess.run(["tmux", "has-session", "-t", SESSION], capture_output=True).returncode == 0


def gpu_processes_clear():
    query = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True)
    return query.returncode == 0 and not any(line.strip().isdigit() for line in query.stdout.splitlines())


def main():
    os.chdir(ROOT)
    LOGS.mkdir(parents=True, exist_ok=True)
    guard = (LOGS / "nonlinear_dispatch.lock").open("a")
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        note("another dispatcher owns the lock")
        return
    attempts = 0
    if STATE.is_file():
        attempts = int(json.loads(STATE.read_text()).get("attempts", 0))
    last_note = None
    while True:
        ready, reason = reviewed_code()
        dependencies = {
            "all_twelve_seed_gpu_outputs_complete": gpu_study_complete(),
            "current_finalizer_success": (LOGS / "finalize_series.complete").is_file(),
            "reviewed_next_stage_ready": ready,
        }
        if COMPLETE.is_file():
            write_state("complete", attempts, dependencies)
            note("bounded nonlinear readout study evaluation complete")
            return
        if session_running():
            write_state("running", attempts, dependencies)
        elif all(dependencies.values()) and gpu_processes_clear():
            if attempts >= 3:
                write_state("failed", attempts, dependencies, error="three bounded launch attempts exhausted")
                (LOGS / "nonlinear_dispatch.failed").write_text(now() + " three attempts exhausted\n")
                return
            attempts += 1
            write_state("launching", attempts, dependencies)
            subprocess.run(["tmux", "new-session", "-d", "-s", SESSION, "-c", str(ROOT),
                            "exec bash experiments/nonlinear_readout/run_all.sh >> logs/v12/nonlinear_readout.log 2>&1"], check=True)
            note(f"launched reviewed eight-GPU nonlinear study, attempt {attempts}/3")
        else:
            write_state("waiting", attempts, dependencies, ready_status=reason)
            message = json.dumps(dependencies, sort_keys=True) + "; " + reason
            if message != last_note:
                note("waiting: " + message)
                last_note = message
        time.sleep(20)


if __name__ == "__main__":
    main()
