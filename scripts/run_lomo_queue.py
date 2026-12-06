'Leave one manufacturer out: the version 10 recipe trained on one manufacturer and tested on the other, as a GPU job queue.'

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_v8_queue as v8  # noqa: E402  (recipe constants only)

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/bin/python")
LOGS = ROOT / "logs/lomo"
GPU_FILE = LOGS / "gpus.txt"
assert v8.MODEL == "raw_encoder_v10", "run_v8_queue.py no longer holds the version 10 recipe"
RECIPE, BANK_CONDITIONS = v8.RECIPE, v8.BANK_CONDITIONS
FOLDS = [10, 11]
DENOISER, MODEL, PLAIN_MODEL, TAG, PLAIN_TAG = "sinogram_denoiser_lomo", "raw_encoder_lomo", "plain_encoder_lomo", "lomo_", "pl_"
TEST_CONDITIONS = "full:1 low:1"
BANK_PARTS, STRESS_PARTS = 12, 8
LIMIT_MB, RESERVE_MB = 120_000, 30_000


def jobs():
    """(name, priority, dependencies, command, file that marks the job as finished or None) for every step."""
    out = []
    bank = (f"--body CL --name {DENOISER} --conditions {BANK_CONDITIONS} --no-thin L:SIEMENS --test-conditions {TEST_CONDITIONS}")
    for i, f in enumerate(FOLDS):
        out.append((f"denoiser{f}", (0, i), [],
                    f"scripts/train_sinogram_denoiser.py train --fold {f} --body CL --name {DENOISER} --robust --steps 8000",
                    f"checkpoints/{DENOISER}/fold{f}.pt"))  # fmt: skip
        banks = [f"bank{f}_{p}" for p in range(BANK_PARTS)]
        for p, n in enumerate(banks):
            out.append((n, (3, i, p), [f"denoiser{f}"],
                        f"scripts/train_sinogram_denoiser.py bank --fold {f} {bank} --tag {TAG} --part {p} --parts {BANK_PARTS}", None))  # fmt: skip
        out.append((f"plink{f}", (0, i), [], f"scripts/train_sinogram_denoiser.py bank --fold {f} {bank} --tag {PLAIN_TAG} --plain", None))
        for kind, model, tag, deps, extra in (("", MODEL, TAG, banks, ""), ("p", PLAIN_MODEL, PLAIN_TAG, [f"plink{f}"], " --plain-input")):
            out.append((f"{kind}encoder{f}", (1, i), deps,
                        f"scripts/train_raw_encoder_v2.py --fold {f} --name {model} --body CL --bank {tag} --steps 8000 {RECIPE}",
                        f"results/{model}/fold{f}.npz"))  # fmt: skip
            for p in range(STRESS_PARTS):
                out.append((f"{kind}stress{f}_{p}", (2, i, p), [f"{kind}encoder{f}"],
                            f"scripts/raw_encoder_stress.py run --model {model} --denoiser {DENOISER} --folds {f} --part {p}"
                            f" --parts {STRESS_PARTS}{extra}", None))  # fmt: skip
    return out


def gpus(default):
    try:
        return [int(x) for x in GPU_FILE.read_text().split()] or default
    except (OSError, ValueError):
        return default


def used_mb():
    """Memory in use per GPU index (every user's processes), or None if nvidia-smi fails."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=60, check=True)  # fmt: skip
        return {int(a): int(b) for a, b in (line.split(",") for line in r.stdout.strip().splitlines())}
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def log(msg):
    print(time.strftime("%m-%d %H:%M:%S"), msg, flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--gpus", type=int, nargs="+", default=[*range(8), *range(8)], help="used when logs/lomo/gpus.txt is absent")
    a.add_argument("--retries", type=int, default=2)
    a.add_argument("--skip", nargs="+", default=[], help="treat these jobs as done")
    a.add_argument("--list", action="store_true", help="print the jobs and exit")
    a = a.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    every = {n: (pr, deps, cmd) for n, pr, deps, cmd, _ in jobs()}
    marker = {n: ROOT / m for n, _, _, _, m in jobs() if m}
    if a.list:
        for n, (_, deps, cmd) in every.items():
            print(n, "<-", ",".join(deps) or "-", "|", cmd)
        return
    todo = dict(every)
    done, failed, tries, running = set(), set(), {}, {}  
    for n in list(todo):  
        if n in a.skip or (n in marker and marker[n].exists()):
            del todo[n]
            done.add(n)
    log(f"{len(todo)} jobs to run ({len(done)} already done) on GPUs {gpus(a.gpus)}")
    waiting = 0
    while todo or running:
        for slot, (n, proc, t0) in list(running.items()):
            if proc.poll() is None:
                
                
                if n not in done and n.startswith("denoiser") and marker[n].exists() and time.time() - marker[n].stat().st_mtime > 30:
                    done.add(n)
                    log(f"ready  {n}: checkpoint written after {(time.time() - t0) / 60:.0f} min (held-out report still running)")
                continue
            del running[slot]
            if proc.returncode == 0:
                done.add(n)
                log(f"done   {n} on GPU {slot[0]} in {(time.time() - t0) / 60:.0f} min")
            elif n in marker and marker[n].exists():  
                done.add(n)
                log(f"done   {n} (exit {proc.returncode} after its model was written; see logs/lomo/{n}.log)")
            elif tries[n] <= a.retries:
                todo[n] = every[n]
                log(f"retry  {n} (exit {proc.returncode})")
            else:
                failed.add(n)
                log(f"FAILED {n} (exit {proc.returncode}); see logs/lomo/{n}.log")
        for n in [n for n, (_, deps, _) in todo.items() if any(d in failed for d in deps)]:
            failed.add(n)
            del todo[n]
            log(f"skip   {n} (a dependency failed)")
        listed = gpus(a.gpus)  
        slots = [(g, k) for k in range(max(map(listed.count, listed))) for g in dict.fromkeys(listed) if listed.count(g) > k]
        free = [sl for sl in slots if sl not in running]
        ready = [n for _, n in sorted((pr, n) for n, (pr, deps, _) in todo.items() if all(d in done for d in deps))]
        used = used_mb() if free and ready else None
        if used is not None:
            for (g, _), (_, _, t0) in running.items():  
                if time.time() - t0 < 300:
                    used[g] = used.get(g, 0) + RESERVE_MB
            for g, k in free:
                if not ready:
                    break
                if used.get(g, LIMIT_MB) + RESERVE_MB > LIMIT_MB:
                    continue
                n = ready.pop(0)
                _, _, cmd = todo.pop(n)
                tries[n] = tries.get(n, 0) + 1
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
                with open(LOGS / f"{n}.log", "a") as fh:
                    proc = subprocess.Popen([PY, *cmd.split(), "--device", "cuda:0"], stdout=fh, stderr=subprocess.STDOUT, env=env)
                running[g, k] = (n, proc, time.time())
                used[g] += RESERVE_MB
                log(f"start  {n} on GPU {g}")
        if not running and todo:
            if not ready:
                log(f"stuck: {len(todo)} jobs cannot start")
                break
            waiting += 1
            if waiting % 30 == 1:
                log(f"waiting: {len(ready)} jobs ready, no GPU with {RESERVE_MB} MiB under the {LIMIT_MB} MiB limit")
        time.sleep(20)
    log(f"jobs finished: {len(done)} done, {len(failed)} failed")
    if failed or todo:
        sys.exit(1)
    for name, cmd in [("stress_summary", f"scripts/raw_encoder_stress.py summarise --model {MODEL}"),
                      ("pstress_summary", f"scripts/raw_encoder_stress.py summarise --model {PLAIN_MODEL}"),
                      ("lomo_summary", "scripts/lomo_summary.py")]:  # fmt: skip
        with open(LOGS / f"{name}.log", "w") as fh:
            r = subprocess.run([PY, *cmd.split()], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, check=False)
        log(f"{name}: exit {r.returncode}")
    log("finished leave-one-manufacturer-out")


if __name__ == "__main__":
    main()
