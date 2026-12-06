"""Score serialized readouts and comparators on the common patient cohort."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from predict import predict
from threadpoolctl import threadpool_limits
from train import GROUPS, OUT, REGIONS, fs

CONDITIONS = ["supplied_low", "routine", *fs.STRESS_CONDITIONS]


def group_scores(fold, letter, design):
    fs.set_version(12)
    ids = sorted(design["common"][letter])
    manufacturer, region = GROUPS[fold], REGIONS[letter]
    store = fs.Store(dict.fromkeys(design["test"], fold))
    rng = np.random.default_rng([20261202, fold, ord(letter)])
    weights = np.vstack(
        [
            np.ones(len(ids)),
            rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 2000),
        ]
    )

    def inputs(p, condition, n=0, draw=0):
        return store.get(fold, "measurement", n, draw, condition, p)

    def scores(pairs):
        return fs.r2s([fs.sums(x, y) for x, y in pairs], weights)[0]

    methods = ["baseline", "offset", "matched_offset", "fine_tuned", "adapter"]
    by_condition = {}
    heads, offsets = [], []
    for draw in range(2):
        support = sorted(
            p for p in design["adapt"][f"10_{draw}"] if p.startswith(letter)
        )
        with np.load(OUT / "heads" / f"{manufacturer}_{region}_draw{draw}.npz") as f:
            heads.append(dict(f))
        meta = json.loads(str(heads[-1]["metadata"]))
        if meta["support"] != support or set(support) & set(ids):
            raise ValueError("unexpected training patients")
        offset = []
        for p in support:
            x, y = inputs(p, "routine")
            offset.append((y.astype(np.float64) - x).mean(0))
        offsets.append(np.mean(offset, axis=0))
    for cond in CONDITIONS:
        pairs = [inputs(p, cond) for p in ids]
        stride = int(cond.split("_")[1]) if cond.startswith("views_") else 1
        results = {m: [] for m in methods}
        results["baseline"].append(scores(pairs))
        for draw, head in enumerate(heads):
            preds = [inputs(p, cond, 10, draw)[0] for p in ids]
            results["fine_tuned"].append(
                scores([(x, y) for x, (_, y) in zip(preds, pairs, strict=True)])
            )
            results["offset"].append(scores([(x + offsets[draw], y) for x, y in pairs]))
            bias = head["bias"][head["view_strides"].tolist().index(stride)]
            results["matched_offset"].append(scores([(x + bias, y) for x, y in pairs]))
            results["adapter"].append(
                scores([(predict(head, x, stride), y) for x, y in pairs])
            )
        metrics = {m: np.mean(vals, axis=0) for m, vals in results.items()}
        for comparator, name in [
            ("fine_tuned", "vs_fine_tuning"),
            ("matched_offset", "vs_matched_offset"),
            ("baseline", "vs_baseline"),
            ("offset", "vs_offset"),
        ]:
            metrics[name] = metrics["adapter"] - metrics[comparator]
        by_condition[cond] = metrics
    return manufacturer, region, len(ids), by_condition


def summarize(conditions, manufacturer, region, n):
    for cond, metrics in conditions.items():
        row = {
            "manufacturer": manufacturer,
            "region": region,
            "condition": cond,
            "n_evaluation": n,
        }
        for metric, scores in metrics.items():
            row[metric] = scores[0]
            row[metric + "_low"], row[metric + "_high"] = np.quantile(
                scores[1:], [0.025, 0.975]
            )
        yield row


def main():
    fs.set_version(12)
    design = fs.design()
    with threadpool_limits(limits=3), ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [
            pool.submit(group_scores, fold, letter, design[str(fold)])
            for fold in GROUPS
            for letter in REGIONS
        ]
        groups = [job.result() for job in jobs]
    rows = [row for m, r, n, scores in groups for row in summarize(scores, m, r, n)]
    pooled = {
        c: {k: np.mean([g[3][c][k] for g in groups], axis=0) for k in groups[0][3][c]}
        for c in CONDITIONS
    }
    overall = list(
        summarize(pooled, "equal-weight mean", "all", sum(g[2] for g in groups))
    )
    for name, records in [("agreement", rows), ("overall", overall)]:
        path = OUT / f"{name}.csv"
        pd.DataFrame(records).to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
    print(
        pd.DataFrame(overall)[
            [
                "condition",
                "baseline",
                "offset",
                "matched_offset",
                "fine_tuned",
                "adapter",
                "vs_fine_tuning",
                "vs_fine_tuning_low",
                "vs_fine_tuning_high",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
