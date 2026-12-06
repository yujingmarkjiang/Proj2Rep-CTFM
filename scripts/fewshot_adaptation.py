'Few-shot adaptation to an unseen manufacturer: how many examinations recover the leave-one-manufacturer-out loss?'

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lomo_queue as lomo  # noqa: E402  (recipe and model names only)
import train_raw_vs_image as base  # noqa: E402

ROOT = base.ROOT
PY = str(ROOT / ".venv/bin/python")
OUT, CKPT, LOGS = ROOT / "results/fewshot", ROOT / "checkpoints/fewshot", ROOT / "logs/fewshot"
SUMMARY = ROOT / "results/fewshot_summary.csv"
GPU_FILE = LOGS / "gpus.txt"
FOLDS = [10, 11]
DRAWS = {1: 3, 3: 3, 5: 3, 10: 2, 20: 1}  
POOL, SEED = 20, 20261127
STEPS, BATCH, LR, WARM = 1000, 16, 3e-5, 50
MAX_NOISE, ZOOM, MOVE, STATS = 1.3, (0.8, 1.2), 0.2, 800  

ROUTES = {"measurement": ("raw", lomo.MODEL, lomo.TAG, "raw_encoder_v10"), "image": ("plain", lomo.PLAIN_MODEL, lomo.PLAIN_TAG, "plain_encoder_v10")}
REGIONS = (("chest", "C"), ("abdomen", "L"))
STRESS_N = 10
STRESS_PARTS = {10: 6, 11: 10}  
STRESS_CONDITIONS = ["dose_1", "dose_0.25", "dose_0.1", "dose_0.05", "dose_0.025", "views_2", "views_4", "views_8"]
LIMIT_MB, RESERVE_MB = 120_000, 30_000
BOOT = 2000



VERSION, RECIPE, SNAP, LOMO_MODEL = 10, lomo.RECIPE, 0.0, lomo.MODEL
DRAWS_FILE = ROOT / "results/fewshot/draws.json"


def set_version(v):
    global VERSION, RECIPE, SNAP, LOMO_MODEL, OUT, CKPT, LOGS, SUMMARY, GPU_FILE, ROUTES
    if v == 10:
        return
    assert v in (11, 12), v  
    VERSION, RECIPE, SNAP, LOMO_MODEL = v, "--bank-max-dose-level 1", 0.5, f"raw_encoder_lomo{v}"
    OUT, CKPT, LOGS = ROOT / f"results/fewshot_v{v}", ROOT / f"checkpoints/fewshot_v{v}", ROOT / f"logs/v{v}"
    SUMMARY, GPU_FILE = ROOT / f"results/fewshot_summary_v{v}.csv", LOGS / "gpus.txt"
    ROUTES = {"measurement": ("raw", f"raw_encoder_lomo{v}", lomo.TAG, f"raw_encoder_v{v}"),
              "image": ("plain", f"plain_encoder_lomo{v}", lomo.PLAIN_TAG, f"plain_encoder_v{v}")}  # fmt: skip


def run_name(route, fold, n, d):
    return f"{ROUTES[route][0]}_{fold}_n{n}_d{d}"


def all_runs():
    return [(f, r, n, d) for f in FOLDS for n, k in DRAWS.items() for d in range(k) for r in ROUTES]


def frame_all():
    return pd.concat([base.patients(body=b)[0] for b in "CL"], ignore_index=True)


def design(write=False):
    """{fold: {"test": [...], "pool": {letter: [...]}, "common": {letter: [...]}, "adapt": {"N_d": [...]}}}, deterministic."""
    frame, out = frame_all(), {}
    for f in FOLDS:
        s = base.split(frame, f)
        test = sorted(s.patient[s.fold == f])
        d = {"test": test, "pool": {}, "common": {}, "adapt": {f"{n}_{k}": [] for n in DRAWS for k in range(DRAWS[n])}}
        for _, letter in REGIONS:
            ids = [p for p in test if p[0] == letter]
            rng = np.random.default_rng([SEED, f, ord(letter)])
            pool = sorted(rng.choice(ids, POOL, replace=False).tolist())
            d["pool"][letter], d["common"][letter] = pool, [p for p in ids if p not in pool]
            for k in range(max(DRAWS.values())):
                perm = rng.permutation(pool).tolist()
                for n in DRAWS:
                    if k < DRAWS[n]:
                        d["adapt"][f"{n}_{k}"] += sorted(perm[:n])
        common = set(d["common"]["C"]) | set(d["common"]["L"])
        for key, ad in d["adapt"].items():
            n = int(key.split("_")[0])
            assert len(ad) == 2 * n == len(set(ad)) and set(ad) <= set(test) and not set(ad) & common, (f, key)
        assert len(common) == len(test) - 2 * POOL
        out[str(f)] = d
    path = DRAWS_FILE  
    if path.exists():
        assert json.loads(path.read_text()) == out, "results/fewshot/draws.json differs from the recomputed draws"
    elif write:
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1) + "\n")
    return out


def recipe(v2):
    """Apply the version 10 recipe options (the same string the leave-one-out queue passes to train_raw_encoder_v2.py)."""
    p = argparse.ArgumentParser()
    p.add_argument("--no-thin", nargs="+", default=[])
    p.add_argument("--bank-max-dose-level", type=float, default=None)
    r = p.parse_args(RECIPE.split())  
    v2.NO_THIN = {tuple(g.split(":")) for g in r.no_thin}
    if r.bank_max_dose_level is not None:
        v2.BANK_MAX_U = r.bank_max_dose_level
    assert v2.BANK_MAX_U <= 1, "adaptation patients have no volumes below the supplied low dose"


def evaluate(v2, model_name, fold, tag, patients, device, workers):
    """train_raw_encoder_v2.run's held-out evaluation of checkpoints/<model_name>/fold<fold>.pt on exactly `patients`."""
    assert (ROOT / "checkpoints" / model_name / f"fold{fold}.pt").exists()
    target = ROOT / "results" / model_name / f"fold{fold}.npz"
    assert not target.exists(), f"{target} exists; not overwritten"
    patients, original = set(patients), base.split

    def only(frame, f):  
        s = original(frame, f)
        s = s[(s.fold != f) | s.patient.isin(patients)].reset_index(drop=True)
        assert set(s.patient[s.fold == f]) == patients
        return s

    a = SimpleNamespace(name=model_name, fold=fold, body="CL", source="raw", matched=False, limit=0, limit_save=False, teacher="ctfm",
                        device=device, cond=False, denoised=False, denoised_tag="dn", denoised_full=False, bank=tag, test_body=None,
                        apparent=False, workers=workers, init="")  # fmt: skip
    base.split = only
    try:
        v2.run(a)
    finally:
        base.split = original
    got = set(np.load(target)["patient"].tolist())
    assert got == patients, "evaluated patients differ from the evaluation list"
    return target


def adapt(a):
    import torch
    import torch.nn.functional as F
    import train_raw_encoder as v1
    import train_raw_encoder_v2 as v2
    from ct_pilot import load_model
    from torch import nn
    from torch.utils.data import DataLoader

    short, init_model, tag, _ = ROUTES[a.route]
    run = ("smoke_" if a.smoke else "") + run_name(a.route, a.fold, a.n, a.draw)
    model_name, steps = f"{OUT.name}/{run}", a.steps
    assert a.smoke or steps == STEPS, "only --smoke runs may change the number of steps"
    out, ckpt = OUT / run, CKPT / run
    name = f"fold{a.fold}"
    if (out / f"{name}.npz").exists():
        print("finished already:", out / f"{name}.npz")
        return
    out.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)
    recipe(v2)
    d = design(write=True)[str(a.fold)]
    frame = base.split(frame_all(), a.fold)
    train, test = frame[frame.fold != a.fold], frame[frame.fold == a.fold]
    adapt_ids = set(d["adapt"][f"{a.n}_{a.draw}"])
    eval_ids = set(test.patient) - adapt_ids
    common = set(d["common"]["C"]) | set(d["common"]["L"])
    ad = test[test.patient.isin(adapt_ids)]
    assert len(ad) == 2 * a.n and not adapt_ids & eval_ids and common <= eval_ids and not adapt_ids & set(train.patient)
    assert not set(train.patient) & set(test.patient)
    print(f"{run}: adaptation patients {sorted(adapt_ids)}; evaluation patients {len(eval_ids)} (common set {len(common)})", flush=True)
    weights, dev = ckpt / f"{name}.pt", a.device
    if not weights.exists():
        teacher = load_model(dev).requires_grad_(False).eval()
        model = v2.Encoder(dev, 1).to(memory_format=torch.channels_last_3d)
        init = ROOT / "checkpoints" / init_model / f"{name}.pt"
        model.load_state_dict(torch.load(init, map_location=dev, weights_only=True))
        seed = [SEED, a.fold, a.n, a.draw]  
        torch.manual_seed(int(np.random.default_rng(seed).integers(2**31)))
        rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(int(np.random.default_rng(seed).integers(2**31)))
        both = pd.concat([train, ad], ignore_index=True)
        images = {p: base.Scan(p, "image", "full") for p in both.patient}
        student = {p: v2.Bank(p, f"{tag}{a.fold}", True) for p in both.patient}
        for p in adapt_ids:  
            student[p].no_thin = True
        
        t = v1.draw(images, train, STATS, np.random.default_rng(abs(a.fold)))
        s, r = [], []
        for image, _ in DataLoader(v1.ImagesOnly(images, t), 16, num_workers=a.workers):
            u, w = v2.TEACH(teacher, image.to(dev))
            s.append(u)
            r.append(w.flatten(0, 1))
        s, r = torch.cat(s), torch.cat(r)
        sm, ss, rm, rs = s.mean(0), s.std(0).clamp_min(1e-4), r.mean(0), r.std(0).clamp_min(1e-4)
        half = BATCH // 2
        table = pd.concat([v2.draw(images, train, steps * half, rng, MAX_NOISE, snap=SNAP).assign(step=np.repeat(np.arange(steps), half), adapt=0),
                           v2.draw(images, ad, steps * half, rng, MAX_NOISE, snap=SNAP).assign(step=np.repeat(np.arange(steps), half), adapt=1)])  # fmt: skip
        table = table.sort_values(["step", "adapt"], kind="stable").reset_index(drop=True)
        is_adapt, who = table.adapt.to_numpy(), table.patient.to_numpy()
        assert not set(who) & eval_ids, "an evaluation patient is in the training table"
        assert set(who[is_adapt == 1]) <= adapt_ids and set(who[is_adapt == 0]) <= set(train.patient)
        opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / WARM))
        start, losses, curve, first, seen = time.time(), [], [], 0, set()
        resume = ckpt / f"{name}.resume.pt"
        if resume.exists():
            st = torch.load(resume, map_location=dev, weights_only=False)
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            gen.set_state(st["gen"].cpu())
            first, curve, seen = st["step"], st["curve"], set(st["seen"])
            print("resumed", resume, "at step", first, flush=True)
        loader = DataLoader(v2.Pairs(images, student, table.iloc[first * BATCH :]), BATCH, num_workers=a.workers, drop_last=True,
                            persistent_workers=True, prefetch_factor=4)  # fmt: skip
        model.train()
        for step, (x, image, i, c) in enumerate(loader, start=first):
            rows = i.numpy() + first * BATCH
            assert is_adapt[rows].sum() == half and (table.step.to_numpy()[rows] == step).all(), "batch is not half and half"
            assert not set(who[rows]) & eval_ids, "an evaluation patient reached a training batch"
            seen |= set(who[rows])
            x, image = v2.field_of_view(x.to(dev), image.to(dev), gen, ZOOM, MOVE)
            ts, tr = v2.TEACH(teacher, image)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ps, pr = model(x, c.to(dev))
            ls, lr = F.mse_loss((ps - sm) / ss, (ts - sm) / ss), F.mse_loss((pr - rm) / rs, (tr - rm) / rs)
            loss = ls + lr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            losses.append((ls.item(), lr.item()))
            if step % 50 == 49:
                m = np.mean(losses[-50:], 0)
                curve.append([step + 1, float(m[0]), float(m[1])])
                print(run, step + 1, round(float(m[0]), 4), round(float(m[1]), 4), round(time.time() - start), flush=True)
            if (step + 1) % 250 == 0 and step + 1 < steps:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": gen.get_state(),
                            "step": step + 1, "curve": curve, "seen": sorted(seen)}, resume.with_suffix(".tmp"))  # fmt: skip
                resume.with_suffix(".tmp").replace(resume)
        assert not seen & eval_ids
        torch.save(model.state_dict(), weights.with_suffix(".tmp"))
        weights.with_suffix(".tmp").replace(weights)
        resume.unlink(missing_ok=True)
        (out / f"{name}.json").write_text(json.dumps({
            "run": run, "route": a.route, "fold": a.fold, "n_per_region": a.n, "draw": a.draw, "init": str(init.relative_to(ROOT)),
            "bank": f"{tag}{a.fold}", "recipe": RECIPE, "snap_z": SNAP, "steps": steps, "batch": BATCH, "lr": LR, "warmup": WARM, "seconds": time.time() - start,
            "curve": curve, "adaptation_patients": sorted(adapt_ids), "evaluation_patients": sorted(eval_ids),
            "patients_seen_in_batches": sorted(seen), "evaluation_patients_seen_in_batches": sorted(seen & eval_ids)}, indent=1) + "\n")  # fmt: skip
        del model, teacher, loader
        torch.cuda.empty_cache()
    evaluate(v2, model_name, a.fold, tag, eval_ids, dev, a.workers)


def n0check(a):
    """The unadapted leave-one-out encoder, evaluated through evaluate() on the common evaluation set."""
    import train_raw_encoder_v2 as v2

    short, init_model, tag, _ = ROUTES[a.route]
    run = f"n0check_{short}_{a.fold}"
    if (OUT / run / f"fold{a.fold}.npz").exists():
        return
    recipe(v2)
    d = design(write=True)[str(a.fold)]
    (CKPT / run).mkdir(parents=True, exist_ok=True)
    link = CKPT / run / f"fold{a.fold}.pt"
    if not link.exists():
        link.symlink_to(ROOT / "checkpoints" / init_model / f"fold{a.fold}.pt")
    evaluate(v2, f"{OUT.name}/{run}", a.fold, tag, d["common"]["C"] + d["common"]["L"], a.device, a.workers)


def stress(a):
    """Stress conditions on the common evaluation set for the N = 0 and N = STRESS_N encoders of both routes (one pass per patient)."""
    import raw_backproject as bp
    import raw_encoder_stress as st
    import torch
    import torch.nn.functional as F
    import train_raw_encoder_v2 as v2
    import train_sinogram_denoiser as sd

    dev, fold = a.device, a.fold
    d = design()[str(fold)]
    patients = sorted(d["common"]["C"] + d["common"]["L"])[a.part :: a.parts]
    assert not any(v2.acquisition_vendor(p).startswith(base.LOMO[fold]) for p in patients)
    out = OUT / "stress" / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    if a.limit:
        patients = patients[: a.limit]
    todo = [p for p in patients if not (out / f"{p}.npz").exists()]
    if not todo:
        return
    encoders = {}  
    for route, (short, lomo_model, _, _) in ROUTES.items():
        paths = {f"{short}_{fold}_n0": ROOT / "checkpoints" / lomo_model / f"fold{fold}.pt"}
        paths |= {run_name(route, fold, STRESS_N, k): CKPT / run_name(route, fold, STRESS_N, k) / f"fold{fold}.pt" for k in range(DRAWS[STRESS_N])}
        for label, path in paths.items():
            enc = v2.Encoder(dev, cond=False).to(dev).to(memory_format=torch.channels_last_3d)
            enc.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
            encoders[label] = (route, enc.eval())
    sd.CKPT = ROOT / "checkpoints" / lomo.DENOISER
    dn = sd.load(fold, dev)
    ref = np.load(ROOT / "results" / LOMO_MODEL / f"fold{fold}.npz")
    ref = {k: ref[k] for k in ("patient", "z0", "image_full")}
    with torch.inference_mode():
        for p in todo:
            m = ref["patient"] == p
            z0s, res = ref["z0"][m], {"z0": ref["z0"][m], "image_full": ref["image_full"][m]}
            geo = bp.Geometry(p)
            z = geo.image_z[bp.valid_slices(geo)]
            full = np.load(bp.PAIR / p / "full_dose_projections.npy").astype(np.float32)
            low = np.load(bp.PAIR / p / "low_dose_projections.npy").astype(np.float32)
            for kind, value in st.CONDITIONS:
                if kind == "dose":
                    s = 0.0 if value == 1 else st.noise_scale(p, value)
                    g, data = geo, full + s * (low - full) if s else full
                else:
                    g, data = st.sparse(geo, value), np.ascontiguousarray(full[::value])
                vols = {"image": st.volume(g, data, z, dev)}  
                vols["measurement"] = st.volume(g, sd.denoise_scan(dn, data, dev), z, dev)
                slabs = {r: [st.slab(v, z, z0) for z0 in z0s] for r, v in vols.items()}
                for label, (route, enc) in encoders.items():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        res[f"{label}__{st.label(kind, value)}"] = np.stack([enc(x, None)[0].float().cpu().numpy()[0] for x in slabs[route]])
                del vols, slabs
            np.savez_compressed(out / f"{p}.tmp.npz", **res)
            (out / f"{p}.tmp.npz").replace(out / f"{p}.npz")
            print(fold, p, geo.vendor, len(z0s), flush=True)
    assert STRESS_CONDITIONS == [st.label(k, v) for k, v in st.CONDITIONS]





def jobs():
    """(name, priority, dependencies, command, marker file or None)"""
    out = []
    for f in FOLDS:
        for r, (short, *_) in ROUTES.items():
            out.append((f"n0check_{short}_{f}", (0, f), [], f"n0check --fold {f} --route {r}", OUT / f"n0check_{short}_{f}" / f"fold{f}.npz"))
    for f, r, n, d in all_runs():
        name = run_name(r, f, n, d)
        out.append((name, (0 if n == STRESS_N else 2, n, d, f), [], f"run --fold {f} --route {r} --n {n} --draw {d}", OUT / name / f"fold{f}.npz"))
    for f in FOLDS:
        deps = [run_name(r, f, STRESS_N, d) for r in ROUTES for d in range(DRAWS[STRESS_N])]
        for p in range(STRESS_PARTS[f]):
            out.append((f"stress{f}_{p}", (1, -f, p), deps, f"stress --fold {f} --part {p} --parts {STRESS_PARTS[f]}", None))
    return out


def log(msg):
    print(time.strftime("%m-%d %H:%M:%S"), msg, flush=True)


def queue(a):
    LOGS.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    design(write=True)
    every = {n: (pr, deps, cmd) for n, pr, deps, cmd, _ in jobs()}
    marker = {n: m for n, _, _, _, m in jobs() if m}
    if a.list:
        for n, (_, deps, cmd) in every.items():
            print(n, "<-", ",".join(deps) or "-", "|", cmd)
        return
    todo, done, failed, tries, running = dict(every), set(), set(), {}, {}
    for n in list(todo):
        if n in marker and marker[n].exists():
            del todo[n]
            done.add(n)
    default = [*range(8), *range(8)]

    def gpus():
        try:
            return [int(x) for x in GPU_FILE.read_text().split()] or default
        except (OSError, ValueError):
            return default

    log(f"{len(todo)} jobs to run ({len(done)} already done) on GPUs {gpus()}")
    waiting = 0
    while todo or running:
        for slot, (n, proc, t0) in list(running.items()):
            if proc.poll() is None:
                continue
            del running[slot]
            if proc.returncode == 0 and (n not in marker or marker[n].exists()):
                done.add(n)
                log(f"done   {n} on GPU {slot[0]} in {(time.time() - t0) / 60:.0f} min")
            elif tries[n] <= a.retries:
                todo[n] = every[n]
                log(f"retry  {n} (exit {proc.returncode})")
            else:
                failed.add(n)
                log(f"FAILED {n} (exit {proc.returncode}); see logs/fewshot/{n}.log")
        for n in [n for n, (_, deps, _) in todo.items() if any(x in failed for x in deps)]:
            failed.add(n)
            del todo[n]
            log(f"skip   {n} (a dependency failed)")
        listed = gpus()
        slots = [(g, k) for k in range(max(map(listed.count, listed))) for g in dict.fromkeys(listed) if listed.count(g) > k]
        free = [sl for sl in slots if sl not in running]
        ready = [n for _, n in sorted((pr, n) for n, (pr, deps, _) in todo.items() if all(x in done for x in deps))]
        used = lomo.used_mb() if free and ready else None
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
                    proc = subprocess.Popen([PY, "scripts/fewshot_adaptation.py", *cmd.split(), "--version", str(VERSION), "--device", "cuda:0"], stdout=fh,
                                            stderr=subprocess.STDOUT, env=env)  # fmt: skip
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
    with open(LOGS / "summarise.log", "w") as fh:
        r = subprocess.run([PY, "scripts/fewshot_adaptation.py", "summarise", "--version", str(VERSION)], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, check=False)
    log(f"summarise: exit {r.returncode}")
    log("finished few-shot adaptation")





def sums(x, t):
    """Per-patient sums from which R² of any weighted set of patients follows: squared error, target, target², slabs."""
    x, t = x.astype(np.float64), t.astype(np.float64)
    return ((x - t) ** 2).sum(0), t.sum(0), (t**2).sum(0), np.full(1, len(t), np.float64)


def r2s(S, w):
    '(mean over features of the per-feature R², as `r2` in manuscript/make_figures.py; variance-pooled R² = 1 - total'
    sse, st, st2, n = (np.stack([s[i] for s in S]) for i in range(4))
    w = np.atleast_2d(w).astype(np.float64)
    e, v = w @ sse, w @ st2 - (w @ st) ** 2 / (w @ n)
    return np.stack([np.mean(1 - e / v, 1), 1 - e.sum(1) / v.sum(1)])


class Store:
    """Per-patient embeddings of every model and condition, read once."""

    def __init__(self, fold_of):
        self.files, self.ref, self.fold_of = {}, {}, fold_of  

    def held_out(self, paths):
        key = tuple(map(str, paths))
        if key not in self.files:
            got = {}
            for path in paths:
                z = np.load(path)
                z = {k: z[k] for k in ("patient", "z0", "image_full", "raw_full", "raw_low")}
                for p in dict.fromkeys(z["patient"].tolist()):
                    m = z["patient"] == p
                    got[p] = {"z0": z["z0"][m], "image_full": z["image_full"][m], "routine": z["raw_full"][m], "supplied_low": z["raw_low"][m]}
            self.files[key] = got
        return self.files[key]

    def patient_file(self, path):
        if path not in self.files:
            self.files[path] = dict(np.load(path))
        return self.files[path]

    def get(self, fold, route, n, draw, cond, p):
        """(embedding, target) of patient p; n: 0 (unadapted), "cv" (cross-validation) or examinations per region."""
        short, lomo_model, _, cv_model = ROUTES[route]
        if cond in ("routine", "supplied_low"):
            if n == 0:
                r = self.held_out([ROOT / "results" / lomo_model / f"fold{fold}.npz"])[p]
            elif n == "cv":
                r = self.held_out([ROOT / "results" / cv_model / f"fold{k}.npz" for k in range(5)])[p]
            else:
                r = self.held_out([OUT / run_name(route, fold, n, draw) / f"fold{fold}.npz"])[p]
            x = r[cond]
        elif n == 0:
            r = self.patient_file(ROOT / "results" / f"{lomo_model}_stress" / "patients" / f"{p}.npz")
            x = r[f"raw_{cond}"]
        elif n == "cv":
            r = self.patient_file(ROOT / "results" / f"{cv_model}_stress" / "patients" / f"{p}.npz")
            x = r[f"raw_{cond}"]
        else:
            r = self.patient_file(OUT / "stress" / f"fold{fold}" / f"{p}.npz")
            x = r[f"{run_name(route, fold, n, draw)}__{cond}"]
        ref = self.ref.setdefault(p, self.held_out([ROOT / "results" / LOMO_MODEL / f"fold{self.fold_of[p]}.npz"])[p])
        assert np.allclose(r["z0"], ref["z0"]), (p, route, n, draw, cond)
        dev = float(np.abs(r["image_full"].astype(np.float32) - ref["image_full"]).max())
        assert dev < 0.5, (p, route, n, draw, cond, dev)  
        assert not np.isnan(x).any(), (p, route, n, draw, cond)
        return x, r["image_full"]

    def sums(self, fold, route, n, draw, cond, ids):
        return [sums(*self.get(fold, route, n, draw, cond, p)) for p in ids]


def summarise(partial=False):
    D = design()
    store, rows, missing = Store({p: f for f in FOLDS for p in D[str(f)]["test"]}), [], []
    runs_done = {(f, r, n, d) for f, r, n, d in all_runs() if (OUT / run_name(r, f, n, d) / f"fold{f}.npz").exists()}
    missing += [run_name(r, f, n, d) for f, r, n, d in all_runs() if (f, r, n, d) not in runs_done]
    q = lambda v: np.quantile(v, [0.025, 0.975])  # noqa: E731

    def block(fold, region, eval_set, ids, cond, models, rng):
        """Rows for one evaluation set and condition. models: [(n, draw)] to report (both routes must exist)."""
        w = np.vstack([np.ones(len(ids)), rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), BOOT)])  
        val = {(r, n, d): r2s(store.sums(fold, r, n, d, cond, ids), w) for r in ROUTES for n, d in [(0, 0), ("cv", 0), *models]}
        for n in dict.fromkeys(n for n, _ in models):
            ds = [d for m, d in models if m == n]
            for r in ROUTES:
                val[r, n, "mean"] = np.mean([val[r, n, d] for d in ds], 0)
        for key in [k for k in val if k[0] == "measurement"]:
            val[("difference", *key[1:])] = val[key] - val[("image", *key[1:])]
        trained = base.LOMO[fold]
        for (r, n, d), v in val.items():
            row = {"direction": fold, "train_manufacturer": trained, "test_manufacturer": "GE" if trained == "SIEMENS" else "SIEMENS",
                   "region": region, "eval_set": eval_set, "patients": len(ids), "N": n, "draw": d, "route": r, "condition": cond,
                   "r2": v[0, 0], "r2_low": q(v[0, 1:])[0], "r2_high": q(v[0, 1:])[1], "r2_min": np.nan, "r2_max": np.nan,
                   "r2_pooled": v[1, 0], "r2_pooled_low": q(v[1, 1:])[0], "r2_pooled_high": q(v[1, 1:])[1],
                   "r2_pooled_min": np.nan, "r2_pooled_max": np.nan}  # fmt: skip
            if d == "mean":
                each = np.array([val[r, n, k][:, 0] for m, k in models if m == n])
                row |= {"draws": len(each), "r2_min": each[:, 0].min(), "r2_max": each[:, 0].max(),
                        "r2_pooled_min": each[:, 1].min(), "r2_pooled_max": each[:, 1].max()}  # fmt: skip
            else:
                row["draws"] = 1
            v0, vc = val[r, 0, 0], val[r, "cv", 0]
            row |= {"r2_n0": v0[0, 0], "r2_cv": vc[0, 0], "r2_pooled_n0": v0[1, 0], "r2_pooled_cv": vc[1, 0]}
            if r != "difference" and n not in (0, "cv"):
                rec = (v - v0) / (vc - v0)
                row |= {"recovery": rec[0, 0], "recovery_low": q(rec[0, 1:])[0], "recovery_high": q(rec[0, 1:])[1],
                        "recovery_pooled": rec[1, 0], "recovery_pooled_low": q(rec[1, 1:])[0], "recovery_pooled_high": q(rec[1, 1:])[1]}  # fmt: skip
            rows.append(row)

    for fold in FOLDS:
        d = D[str(fold)]
        have = [(n, k) for n in DRAWS for k in range(DRAWS[n]) if all((fold, r, n, k) in runs_done for r in ROUTES)]
        for region, letter in REGIONS:
            ids = d["common"][letter]
            for cond in ("routine", "supplied_low"):
                block(fold, region, "common", ids, cond, have, np.random.default_rng([SEED, fold, ord(letter)]))
            stress_have = [(STRESS_N, k) for k in range(DRAWS[STRESS_N]) if (STRESS_N, k) in have]
            done = [p for p in ids if (OUT / "stress" / f"fold{fold}" / f"{p}.npz").exists()]
            if len(done) < len(ids) or len(stress_have) < DRAWS[STRESS_N]:
                missing.append(f"stress fold {fold} {region}: {len(done)} of {len(ids)} patients")
            if len(done) >= 2 and stress_have:
                for cond in STRESS_CONDITIONS:
                    block(fold, region, "common" if len(done) == len(ids) else "common_partial", done, cond, stress_have,
                          np.random.default_rng([SEED, fold, ord(letter)]))  # fmt: skip
            
            for n, k in have:
                own = [p for p in d["test"] if p[0] == letter and p not in d["adapt"][f"{n}_{k}"]]
                for cond in ("routine", "supplied_low"):
                    block(fold, region, f"remaining_n{n}_d{k}", own, cond, [(n, k)], np.random.default_rng([SEED, fold, ord(letter), n, k]))
    out = pd.DataFrame(rows)
    out = out[~(out.eval_set.str.startswith("remaining") & (out.draw.astype(str) == "mean"))]
    if missing and not partial:
        sys.exit("unfinished: " + "; ".join(missing) + " (use --partial for an interim table)")
    out.to_csv(SUMMARY, index=False)

    
    rep = {"held_out": [], "stress": []}
    r2 = lambda x, t: float(np.mean(1 - ((x - t) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)))  # noqa: E731
    for fold in FOLDS:
        d = D[str(fold)]
        for route, (short, lomo_model, _, _) in ROUTES.items():
            path = OUT / f"n0check_{short}_{fold}" / f"fold{fold}.npz"
            for region, letter in REGIONS:
                ids = d["common"][letter]
                if path.exists():
                    new, old = store.held_out([path]), store.held_out([ROOT / "results" / lomo_model / f"fold{fold}.npz"])
                    for cond in ("routine", "supplied_low"):
                        cat = lambda s, k: np.concatenate([s[p][k] for p in ids])  # noqa: E731
                        rep["held_out"].append({"direction": fold, "route": route, "region": region, "patients": len(ids), "condition": cond,
                                                "r2_stored": r2(cat(old, cond), cat(old, "image_full")), "r2_this_path": r2(cat(new, cond), cat(new, "image_full")),
                                                "max_abs_embedding_difference": float(np.abs(cat(new, cond) - cat(old, cond)).max()),
                                                "embedding_sd": float(cat(old, "image_full").std(0).mean())})  # fmt: skip
                done = [p for p in ids if (OUT / "stress" / f"fold{fold}" / f"{p}.npz").exists()]
                for cond in STRESS_CONDITIONS if done else []:
                    new = [store.patient_file(OUT / "stress" / f"fold{fold}" / f"{p}.npz") for p in done]
                    old = [store.patient_file(ROOT / "results" / f"{lomo_model}_stress" / "patients" / f"{p}.npz") for p in done]
                    xn = np.concatenate([s[f"{short}_{fold}_n0__{cond}"] for s in new])
                    xo, t = np.concatenate([s[f"raw_{cond}"] for s in old]), np.concatenate([s["image_full"] for s in old])
                    rep["stress"].append({"direction": fold, "route": route, "region": region, "patients": len(done), "condition": cond,
                                          "r2_stored": r2(xo, t), "r2_this_path": r2(xn, t), "max_abs_embedding_difference": float(np.abs(xn - xo).max())})  # fmt: skip
    (OUT / "n0_reproduction.json").write_text(json.dumps(rep, indent=1) + "\n")
    for k, v in rep.items():
        if v:
            f = pd.DataFrame(v)
            print(f"\nN = 0 reproduction, {k}: largest |R² stored - R² this path| = {(f.r2_stored - f.r2_this_path).abs().max():.5f} over {len(f)} cells")
    show = out[(out.eval_set == "common") & (out.condition == "supplied_low") & (out.draw.astype(str).isin(["mean"]) | out.N.isin([0, "cv"]))]
    pd.set_option("display.width", 250)
    for (fold, region), g in show.groupby(["direction", "region"], sort=False):
        print(f"\ndirection {fold} (train {g.train_manufacturer.iloc[0]} -> {g.test_manufacturer.iloc[0]}), {region}, "
              f"{g.patients.iloc[0]} common evaluation patients, supplied low dose")  # fmt: skip
        print(g[["N", "route", "draws", "r2", "r2_low", "r2_high", "r2_min", "r2_max", "r2_pooled", "recovery", "recovery_low", "recovery_high"]].round(3).to_string(index=False))
    if missing:
        print("\nINCOMPLETE:", "; ".join(missing))
    print("\nwritten", SUMMARY)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["draws", "run", "n0check", "stress", "queue", "summarise"])
    p.add_argument("--fold", type=int, choices=FOLDS)
    p.add_argument("--route", choices=list(ROUTES))
    p.add_argument("--n", type=int, choices=list(DRAWS))
    p.add_argument("--draw", type=int, default=0)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--smoke", action="store_true", help="run: throw-away name smoke_<run>, --steps may be changed")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="stress: only this many patients")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--list", action="store_true", help="queue: print the jobs and exit")
    p.add_argument("--partial", action="store_true", help="summarise: interim table from what is finished")
    p.add_argument("--version", type=int, choices=[10, 11, 12], default=10, help="11: version 11 leave-one-out models, results/fewshot_v11")
    a = p.parse_args()
    set_version(a.version)
    if a.mode == "draws":
        for f, d in design(write=True).items():
            print(f, {k: len(v) for k, v in d["common"].items()}, json.dumps(d["adapt"]))
    elif a.mode == "run":
        assert a.draw < DRAWS[a.n]
        adapt(a)
    elif a.mode == "n0check":
        n0check(a)
    elif a.mode == "stress":
        stress(a)
    elif a.mode == "queue":
        queue(a)
    else:
        summarise(a.partial)
