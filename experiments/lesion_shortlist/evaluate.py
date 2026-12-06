"""Evaluate fold-isolated, fixed-budget regional shortlists against the source annotations."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "release/proj2rep"))
from proj2rep.lesion import local_scores

FOLDS = ROOT / "results/raw_encoder_v12_grid8"
WEIGHTS = ROOT / "results/fine_grid_probe_v12"
OUT = ROOT / "results/lesion_shortlist_v1"
BUDGETS = (1, 2, 5)
TASKS = {
    "nodule": ("Chest_v12*.xlsx", "Lesion_ID", "lesions.csv"),
    "liver": ("Abdomen*.xlsx", "Lesion ID", "lesions_abdomen.csv"),
}
DRAWS = 2000


def annotations(cohort):
    inventory = []
    for task, (pattern, lesion_id, prepared_name) in TASKS.items():
        (sheet,) = (ROOT / "data/raw/public/ctpd_full/clinical").rglob(pattern)
        data = pd.read_excel(sheet, header=1)
        prepared = pd.read_csv(
            ROOT / "data/processed/ctpd_pairs_v1" / prepared_name
        ).set_index(["patient", "lesion"], verify_integrity=True)
        for _, row in data.iterrows():
            patient, lesion = row["Case"], int(row[lesion_id])
            tokens = row["Location_(Pixel Coordinates)"].split()
            x, y, instance = float(tokens[3]), float(tokens[4]), int(float(tokens[5]))
            if not (tokens[2].upper() == "C" and 0 <= x < 512 and 0 <= y < 512):
                raise ValueError(f"{patient}: unexpected in-plane coordinates")
            z = np.nan
            if patient not in cohort:
                status = "outside_benchmark_cohort"
            else:
                meta = json.loads(
                    (
                        ROOT
                        / "data/processed/ctpd_full_v1"
                        / patient
                        / "full_dose_images.json"
                    ).read_text()
                )
                if row["SeriesUID"] != meta["series"]:
                    status = "series_uid_mismatch"
                elif instance not in meta["instance"]:
                    status = "missing_instance"
                else:
                    status = "registered"
                    assert meta["shape"][1:] == [512, 512]
                    assert len(set(meta["instance"])) == len(meta["instance"])
                    z = meta["z_mm"][meta["instance"].index(instance)]
                    rec = prepared.loc[(patient, lesion)]
                    np.testing.assert_allclose(
                        [x, y, instance, z],
                        rec[["column", "row", "instance", "z_mm"]].to_numpy(float),
                        rtol=0,
                        atol=1e-6,
                    )
            if (
                status in {"series_uid_mismatch", "missing_instance"}
                and (patient, lesion) in prepared.index
            ):
                raise ValueError(
                    "An unregistered annotation is present in the training reference"
                )
            inventory.append(
                {
                    "task": task,
                    "patient": patient,
                    "lesion": lesion,
                    "column": x,
                    "row": y,
                    "cell": int(y // 64) * 8 + int(x // 64),
                    "source_series_uid": row["SeriesUID"],
                    "instance": instance,
                    "z_mm": z,
                    "status": status,
                }
            )
    out = pd.DataFrame(inventory)
    if (
        out.duplicated(["patient", "lesion"]).any()
        or out.duplicated(
            ["patient", "source_series_uid", "instance", "row", "column"]
        ).any()
    ):
        raise ValueError(
            "Repeated lesion identifiers or duplicate reference centres require adjudication"
        )
    return out


def shortlist(scores, z, k):
    scores = np.asarray(scores)
    z = np.asarray(z)
    if (
        scores.shape != (len(z), 64)
        or not np.isfinite(scores).all()
        or not np.isfinite(z).all()
        or len(set(z)) != len(z)
    ):
        raise ValueError(
            "Every scored slab needs 64 finite region scores and a unique physical centre"
        )
    slab, cell = np.indices(scores.shape).reshape(2, -1)
    ordered = np.lexsort((cell, z[slab], -scores.ravel()))
    chosen = []
    for idx in ordered:
        if any(
            cell[idx] == cell[j] and abs(z[slab[idx]] - z[slab[j]]) <= 24
            for j in chosen
        ):
            continue
        chosen.append(idx)
        if len(chosen) == k:
            break
    return pd.DataFrame(
        {
            "rank": np.arange(1, len(chosen) + 1),
            "cell": cell[chosen],
            "z_mm": z[slab[chosen]],
            "score": scores.ravel()[chosen],
        }
    )


def matches(marks, ref):
    pairs = (marks.cell.to_numpy()[:, None] == ref.cell.to_numpy()[None, :]) & (
        np.abs(marks.z_mm.to_numpy()[:, None] - ref.z_mm.to_numpy()[None, :]) <= 12
    )
    rows, cols = linear_sum_assignment(pairs.astype(int), maximize=True)
    return int(np.count_nonzero(pairs.any(axis=0))), int(np.sum(pairs[rows, cols]))


def score_fold(fold, refs, candidate):
    observations, marks, grids = [], [], []
    with np.load(FOLDS / f"fold{fold}.npz") as archive:
        patients, centres, fractions = (
            archive["patient"],
            archive["z0"],
            archive["fraction"],
        )
        sources = {s: archive[f"{s}_regions"] for s in ("raw_low", "image_full")}
        for task in TASKS:
            pids = [
                p
                for p in np.unique(patients)
                if p.startswith("C" if task == "nodule" else "L")
            ]
            with np.load(WEIGHTS / f"{task}_fold{fold}.npz") as weights:
                for p in pids:
                    ref = refs[refs.patient.eq(p)]
                    use = patients == p
                    z, frac = centres[use], fractions[use]
                    if not np.all(np.diff(z) > 0) or not np.all(np.diff(frac) > 0):
                        raise ValueError(
                            f"{p}: nonincreasing or duplicate scan coordinates"
                        )
                    near = np.abs(z[:, None] - ref.z_mm.to_numpy()[None, :])
                    reachable = near.min(axis=0) <= 12
                    unregistered = int(ref.z_mm.isna().sum())
                    grids.append(
                        {
                            "task": task,
                            "fold": fold,
                            "patient": p,
                            "slabs": len(z),
                            "cells": len(z) * 64,
                            "annotations": len(ref),
                            "registered": len(ref) - unregistered,
                            "reachable_annotations": int(reachable.sum()),
                            "first_z": z[0],
                            "last_z": z[-1],
                        }
                    )
                    scan_scores = {
                        s: local_scores(x[use], weights).reshape(len(z), 64)
                        for s, x in sources.items()
                    }
                    if candidate is not None:
                        key = (task, p, fold)
                        if key not in candidate.groups:
                            raise ValueError(f"Missing candidate scores for {key}")
                        block = candidate.get_group(key).sort_values(
                            ["fraction", "cell"]
                        )
                        if len(block) != len(z) * 64 or not np.array_equal(
                            block.cell, np.tile(np.arange(64), len(z))
                        ):
                            raise ValueError(f"{key}: incomplete candidate grid")
                        np.testing.assert_allclose(
                            block.fraction.to_numpy().reshape(-1, 64),
                            np.broadcast_to(frac[:, None], (len(z), 64)),
                            rtol=0,
                            atol=1e-7,
                        )
                        scan_scores["candidate_raw_low"] = (
                            block.score.to_numpy().reshape(len(z), 64)
                        )
                    for source, scores in scan_scores.items():
                        choices = shortlist(scores, z, max(BUDGETS))
                        marks.append(
                            choices.assign(
                                task=task, patient=p, fold=fold, source=source
                            )
                        )
                        for k in BUDGETS:
                            prefix = choices.iloc[:k]
                            covered, matched = matches(prefix, ref)
                            observations.append(
                                {
                                    "task": task,
                                    "source": source,
                                    "patient": p,
                                    "fold": fold,
                                    "k": k,
                                    "marks": len(prefix),
                                    "annotations": len(ref),
                                    "reachable_annotations": int(reachable.sum()),
                                    "unregistered_annotations": unregistered,
                                    "covered_annotations": covered,
                                    "matched_annotations": matched,
                                    "unmatched_marks": len(prefix) - matched,
                                }
                            )
    return pd.DataFrame(observations), pd.concat(marks), pd.DataFrame(grids)


def sampling_weights(folds):
    rng = np.random.default_rng(20261202)
    weights = np.zeros((DRAWS + 1, len(folds)), dtype=int)
    weights[0] = 1
    for fold in np.unique(folds):
        idx = np.flatnonzero(folds == fold)
        weights[1:, idx] = rng.multinomial(
            len(idx), np.full(len(idx), 1 / len(idx)), size=DRAWS
        )
    return weights


def summarize(observations):
    estimates, differences = [], []
    measures = {
        "coverage": ("covered_annotations", "annotations"),
        "one_to_one_sensitivity": ("matched_annotations", "annotations"),
        "unmatched_marks_per_scan": ("unmatched_marks", None),
    }
    for (task, k), block in observations.groupby(["task", "k"]):
        paired = {}
        patients = sorted(block.patient.unique())
        folds = (
            block.drop_duplicates("patient")
            .set_index("patient")
            .loc[patients, "fold"]
            .to_numpy()
        )
        weights = sampling_weights(folds)
        for source, d in block.groupby("source"):
            d = d.set_index("patient").loc[patients]
            rec = {
                "task": task,
                "source": source,
                "k": k,
                "patients": len(d),
                "lesion_free_patients": int((d.annotations == 0).sum()),
            }
            for field in (
                "annotations",
                "reachable_annotations",
                "unregistered_annotations",
                "marks",
                "covered_annotations",
                "matched_annotations",
                "unmatched_marks",
            ):
                rec[field] = int(d[field].sum())
            paired[source] = {}
            for metric, (num, den) in measures.items():
                sample = (weights @ d[num].to_numpy()) / (
                    weights @ d[den].to_numpy() if den else len(d)
                )
                paired[source][metric] = sample
                rec[metric] = sample[0]
                rec[metric + "_ci_low"], rec[metric + "_ci_high"] = np.quantile(
                    sample[1:], [0.025, 0.975]
                )
            estimates.append(rec)
        comparisons = [("raw_low", "image_full")]
        if "candidate_raw_low" in paired:
            comparisons.append(("candidate_raw_low", "raw_low"))
        for source, ref in comparisons:
            for metric in measures:
                diff = paired[source][metric] - paired[ref][metric]
                low, high = np.quantile(diff[1:], [0.025, 0.975])
                differences.append(
                    {
                        "task": task,
                        "k": k,
                        "source": source,
                        "reference": ref,
                        "metric": metric,
                        "patients": len(patients),
                        "difference": diff[0],
                        "ci_low": low,
                        "ci_high": high,
                    }
                )
    return pd.DataFrame(estimates), pd.DataFrame(differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        type=Path,
        help="OOF candidate scores for all cells on supplied low dose",
    )
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cohort = {}
    for f in range(5):
        with np.load(FOLDS / f"fold{f}.npz") as d:
            for patient in np.unique(d["patient"]):
                if patient in cohort:
                    raise ValueError(f"{patient} appears in multiple held-out folds")
                cohort[patient] = f
    if len(cohort) != 197:
        raise ValueError(
            "Expected the archived 197 patients in nonoverlapping held-out folds"
        )
    refs = annotations(set(cohort))
    candidate = None
    if args.candidate is not None:
        frame = pd.read_csv(args.candidate)
        if "source" in frame and not frame.source.eq("raw_low").all():
            raise ValueError(
                "Expected candidate scores from supplied low-dose measurements"
            )
        candidate = frame.groupby(["task", "patient", "fold"])
        expected = {
            ("nodule" if p.startswith("C") else "liver", p, f)
            for p, f in cohort.items()
        }
        if set(candidate.groups) != expected:
            raise ValueError(
                "Candidate and baseline have different held-out task, patient or fold assignments"
            )
    with threadpool_limits(limits=2), ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(score_fold, range(5), [refs] * 5, [candidate] * 5))
    obs, marks, grids = [
        pd.concat(r, ignore_index=True) for r in zip(*results, strict=True)
    ]
    estimates, diffs = summarize(obs)
    sensitivity, _ = summarize(obs[obs.unregistered_annotations.eq(0)])
    for name, data in {
        "summary": estimates,
        "paired_difference": diffs,
        "patient_results": obs,
        "selected_marks": marks,
        "scan_inventory": grids,
        "reference_inventory": refs,
        "registered_exam_sensitivity": sensitivity,
    }.items():
        data.to_csv(args.output / f"{name}.csv", index=False)
    print(
        estimates[
            [
                "task",
                "source",
                "k",
                "patients",
                "annotations",
                "covered_annotations",
                "coverage",
                "unmatched_marks_per_scan",
            ]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
