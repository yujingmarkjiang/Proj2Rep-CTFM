'Version 8 (dose- and view-robust raw-CT encoder), all folds, as a GPU job queue.'

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/bin/python")
LOGS = ROOT / "logs/v8"
GPU_FILE = LOGS / "gpus.txt"


MODEL, DENOISER, TAG = "raw_encoder_v10", "sinogram_denoiser_v3", "dn3_"


RECIPE = "--no-thin L:SIEMENS --bank-max-dose-level 1"
BANK_CONDITIONS = "full:1 low:1 full:2 low:2 full:4 low:4 full:8 low:8"
FOLDS = [0, -1, 1, 2, 3, 4]  
BANK_PARTS, STRESS_PARTS = 12, 8
PLAIN = "--plain" in sys.argv  
if PLAIN:
    MODEL, TAG, FOLDS = "plain_encoder_v10", "pl_", [0, 1, 2, 3, 4]
    LOGS = ROOT / "logs/plain"
    GPU_FILE = LOGS / "gpus.txt"


def jobs():
    """(name, priority, dependencies, command with {dev}) for every step."""
    out = []
    for i, f in enumerate(FOLDS):
        out.append((f"denoiser{f}", (0, i), [],
                    f"scripts/train_sinogram_denoiser.py train --fold {f} --body CL --name {DENOISER} --robust --steps 8000"))
        banks = []
        for p in range(BANK_PARTS):
            banks.append(f"bank{f}_{p}")
            
            deps = [f"denoiser{f}"] + ([f"bank{FOLDS[0]}_{p}"] if PLAIN and f != FOLDS[0] else [])
            out.append((banks[-1], (3, i, p), deps,
                        f"scripts/train_sinogram_denoiser.py bank --fold {f} --body CL --name {DENOISER} --tag {TAG} --part {p} --parts {BANK_PARTS}"
                        f" --conditions {BANK_CONDITIONS} --no-thin L:SIEMENS" + (" --plain" if PLAIN else "")))
        out.append((f"encoder{f}", (1, i), banks,
                    f"scripts/train_raw_encoder_v2.py --fold {f} --name {MODEL} --body CL --bank {TAG} --steps 8000 {RECIPE}"
                    + (" --apparent" if f < 0 else "")))
        if f >= 0:
            for p in range(STRESS_PARTS):
                out.append((f"stress{f}_{p}", (2, i, p), [f"encoder{f}"],
                            f"scripts/raw_encoder_stress.py run --model {MODEL} --denoiser {DENOISER} --folds {f} --part {p} --parts {STRESS_PARTS}"
                            + (" --plain-input" if PLAIN else "")))
    return out


def gpus(default):
    try:
        return [int(x) for x in GPU_FILE.read_text().split()] or default
    except (OSError, ValueError):
        return default


def log(msg):
    print(time.strftime("%m-%d %H:%M:%S"), msg, flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    a.add_argument("--retries", type=int, default=1)
    a.add_argument("--plain", action="store_true", help="run the image-route comparator (see PLAIN above)")
    a.add_argument("--skip", nargs="+", default=[], help="treat these jobs as done (e.g. encoders already running elsewhere)")
    a.add_argument("--banks-only", action="store_true", help="only denoisers and banks (they do not depend on the encoder recipe)")
    a = a.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    todo = {n: (pr, deps, cmd) for n, pr, deps, cmd in jobs()}
    done, failed, tries, running = set(), set(), {}, {}  
    for f in FOLDS:  
        if (ROOT / f"checkpoints/{DENOISER}/fold{f}.pt").exists():
            del todo[f"denoiser{f}"]
            done.add(f"denoiser{f}")
    if a.banks_only:
        todo = {n: v for n, v in todo.items() if n.startswith(("denoiser", "bank"))}
    for n in a.skip:
        todo.pop(n, None)
        done.add(n)
    log(f"{len(todo)} jobs on GPUs {gpus(a.gpus)}")
    while todo or running:
        for slot, (n, proc, t0) in list(running.items()):
            g = slot[0]
            if proc.poll() is None:
                continue
            del running[slot]
            if proc.returncode == 0:
                done.add(n)
                log(f"done   {n} on GPU {g} in {(time.time() - t0) / 60:.0f} min")
            elif tries[n] <= a.retries:
                todo[n] = jobs_by_name[n]
                log(f"retry  {n} (exit {proc.returncode})")
            else:
                failed.add(n)
                log(f"FAILED {n} (exit {proc.returncode}); see logs/v8/{n}.log")
        for n in [n for n, (_, deps, _) in todo.items() if any(d in failed for d in deps)]:
            failed.add(n)
            del todo[n]
            log(f"skip   {n} (a dependency failed)")
        
        listed = gpus(a.gpus)  
        slots = [(g, k) for k in range(max(map(listed.count, listed))) for g in dict.fromkeys(listed) if listed.count(g) > k]
        free = [sl for sl in slots if sl not in running]
        ready = sorted((pr, n) for n, (pr, deps, _) in todo.items() if all(d in done for d in deps))
        for (g, k), (_, n) in zip(free, ready):
            _, _, cmd = todo.pop(n)
            tries[n] = tries.get(n, 0) + 1
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            with open(LOGS / f"{n}.log", "a") as fh:
                proc = subprocess.Popen([PY, *cmd.split(), "--device", "cuda:0"], stdout=fh, stderr=subprocess.STDOUT, env=env)
            running[g, k] = (n, proc, time.time())
            log(f"start  {n} on GPU {g}")
        if not running and todo:
            log(f"stuck: {len(todo)} jobs cannot start")
            break
        time.sleep(20)
    log(f"jobs finished: {len(done)} done, {len(failed)} failed")
    if a.banks_only:
        return
    if failed:
        sys.exit(1)
    for name, cmd in [("stress_summary", f"scripts/raw_encoder_stress.py summarise --model {MODEL}"),
                      ("evaluate", f"scripts/evaluate_raw_encoder.py {MODEL} CL"),
                      ("by_group", f"scripts/raw_encoder_by_group.py {MODEL} CL"),
                      ("clinical", f"scripts/raw_encoder_clinical.py {MODEL}")]:
        cwd = ROOT / "scripts" if name != "stress_summary" else ROOT
        script = cmd.split()[0] if name == "stress_summary" else cmd.split()[0].removeprefix("scripts/")
        with open(LOGS / f"{name}.log", "w") as fh:
            r = subprocess.run([PY, script, *cmd.split()[1:]], cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, check=False)
        log(f"{name}: exit {r.returncode}")
    log("finished v8")


jobs_by_name = {n: (pr, deps, cmd) for n, pr, deps, cmd in jobs()}

if __name__ == "__main__":
    main()
