"""Measure frozen waveform transfer to examiner-reported baseline volumes and ratio."""

import json

import joblib
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from embed_spiro import EMBED, SHAPE
from prepare_nhanes_copd import CYCLES
from prepare_spiro_pretraining import ROOT
from spiro_transfer_model import embedded_table
from train_spiro_encoder import CHECKPOINT, RESULT

TARGETS = ["fev1_l", "fvc_l", "pre_ratio"]


def targets(cycle):
    p = (
        ROOT
        / "data/raw/public/nhanes_spiro"
        / cycle["cycle"]
        / f"SPX_{cycle['suffix']}.xpt"
    )
    df = pd.read_sas(p, format="xport", encoding="ascii").set_index(
        "SEQN", verify_integrity=True
    )
    f = df.loc[
        (df.SPXNSTAT == 1)
        & df.SPXNQFVC.isin(["A", "B"])
        & df.SPXNQFV1.isin(["A", "B"])
        & (df.SPXNFEV1 > 0)
        & (df.SPXNFEV1 <= df.SPXNFVC)
    ]
    return pd.DataFrame(
        {
            "fev1_l": f.SPXNFEV1 / 1000,
            "fvc_l": f.SPXNFVC / 1000,
            "pre_ratio": f.SPXNFEV1 / f.SPXNFVC,
        }
    )


def main():
    result = {}
    models = {}
    for cycle in CYCLES:
        s = cycle["suffix"]
        tables = {"learned": embedded_table(s), "random": embedded_table(s, True)}
        t = targets(cycle)
        t = t.loc[
            t.index.intersection(tables["learned"].index).intersection(
                tables["random"].index
            )
        ]
        data = {
            "learned": tables["learned"].loc[t.index, EMBED],
            "random": tables["random"].loc[t.index, EMBED],
            "shape": tables["learned"].loc[t.index, SHAPE],
        }
        if s == "E":
            for name, x in data.items():
                models[name] = make_pipeline(
                    StandardScaler(),
                    RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0], alpha_per_target=True),
                ).fit(x, t)
            joblib.dump(models["learned"], CHECKPOINT / "volume_probe.joblib")
            result["E_fit_patients"] = len(t)
            continue
        out = {}
        for name, x in data.items():
            pred = models[name].predict(x)
            out[name] = {
                k: {
                    "mae": float(mean_absolute_error(t[k], pred[:, j])),
                    "r2": float(r2_score(t[k], pred[:, j])),
                }
                for j, k in enumerate(TARGETS)
            }
        result[s] = {"patients": len(t), "metrics": out}
    (RESULT / "volume_probes.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
