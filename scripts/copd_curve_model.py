"""Research predictor of measured post-bronchodilator obstruction in NHANES."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare_copd_curves import CURVE_COLUMNS
from prepare_nhanes_copd import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints/copd_curves_v1"
RESULT = ROOT / "results/copd_curves_v1"
REVISION = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
WEIGHTS = {
    "classifier": "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
    "regressor": "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a",
}
ARMS = (
    "clinical_classifier",
    "clinical_regressor",
    "curve_classifier",
    "curve_regressor",
    "clinical_logistic",
    "clinical_ridge",
    "curve_ridge",
)
SMOKE = ["never", "former", "current", "unknown"]
CLINICAL = (
    [key for key in FEATURE_COLUMNS if key != "smoking_status"]
    + [f"smoking_{status}" for status in SMOKE]
    + ["peak_per_fvc", "midflow_per_fvc"]
)
COLUMNS = [*CLINICAL, *CURVE_COLUMNS]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weights_path(kind):
    path = ROOT / "models/tabicl" / f"tabicl-{kind}-v2-20260212.ckpt"
    if not path.is_file() or digest(path) != WEIGHTS[kind]:
        raise ValueError(f"Missing or corrupt TabICL {kind} weights")
    return path


def design(records, bank):
    df = pd.DataFrame(
        [r["features"] for r in records],
        columns=FEATURE_COLUMNS,
        index=[r["patient_id"] for r in records],
    )
    if not df.index.is_unique or not bank.index.is_unique:
        raise ValueError("Patient identifiers must be unique")
    smoke = df.pop("smoking_status")
    if not smoke.isin(SMOKE).all():
        raise ValueError("Unknown smoking status")
    for status in SMOKE:
        df[f"smoking_{status}"] = (smoke == status).astype(float)
    df = df.astype(float)
    ratio = df.pre_fev1_fvc
    if not (
        ratio.gt(0) & ratio.le(1) & df.pre_fvc_ml.gt(0) & df.pre_fev1_ml.gt(0)
    ).all():
        raise ValueError(
            "Requires measured positive pre-BD volumes and a ratio in (0, 1]"
        )
    if not np.allclose(df.pre_fev1_ml / df.pre_fvc_ml, ratio, atol=0.002, rtol=0):
        raise ValueError("Inconsistent pre-BD ratio and volumes")
    df["peak_per_fvc"] = df.pre_pef_ml_s / df.pre_fvc_ml
    df["midflow_per_fvc"] = df.pre_fef257_ml_s / df.pre_fvc_ml
    df = df.join(bank[CURVE_COLUMNS]).loc[:, COLUMNS]
    if np.isinf(df.to_numpy()).any():
        raise ValueError("Nonfinite predictor")
    return df


def predict_arm(arm, train, post, query, device="cpu", threads=1):
    columns = COLUMNS if arm.startswith("curve_") else CLINICAL
    tr, q = train[columns], query[columns]
    delta = post - train.pre_fev1_fvc.to_numpy()
    threshold = 0.70 - query.pre_fev1_fvc.to_numpy()
    kind = arm.split("_")[1]
    if kind == "logistic":
        fit = make_pipeline(
            SimpleImputer(), StandardScaler(), LogisticRegression(C=1.0, max_iter=500)
        )
        return fit.fit(tr, post < 0.70).predict_proba(q)[:, 1]
    if kind == "ridge":
        transform = make_pipeline(SimpleImputer(), StandardScaler())
        x = transform.fit_transform(tr)
        model = BayesianRidge().fit(x, delta)
        center, std = model.predict(transform.transform(q), return_std=True)
        return t.cdf(
            (threshold - center) / np.maximum(std, 1e-6) / np.sqrt(3 / 5), df=5
        )

    from tabicl import TabICLClassifier, TabICLRegressor

    cls = TabICLRegressor if kind == "regressor" else TabICLClassifier
    model = cls(
        model_path=weights_path(kind),
        allow_auto_download=False,
        n_estimators=16,
        batch_size=8,
        n_jobs=threads,
        device=device,
        random_state=937,
        use_fa3=False,
        use_amp=False,
    )
    if kind == "classifier":
        return model.fit(tr.to_numpy(), post < 0.70).predict_proba(q.to_numpy())[:, 1]
    model.fit(tr.to_numpy(), delta)
    levels = np.arange(1, 200) / 200.0
    quantiles = model.predict(
        q.to_numpy(), output_type="quantiles", alphas=levels.tolist()
    )
    return np.array(
        [
            np.interp(cut, np.sort(values), levels)
            for cut, values in zip(threshold, quantiles, strict=True)
        ]
    )


def save_json(path, doc):
    path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")


def load_checkpoint():
    cfg = json.loads((CKPT / "selection.json").read_text())
    path = CKPT / "context.csv"
    if (
        cfg["context_sha256"] != digest(path)
        or cfg["columns"] != COLUMNS
        or cfg["arms"] != list(ARMS)
    ):
        raise ValueError("Incompatible COPD curve checkpoint")
    context = pd.read_csv(path, index_col="patient_id", float_precision="round_trip")
    return cfg, context[COLUMNS], context["post_ratio"].to_numpy()


def blend(predictions, weights, query):
    available = query[CURVE_COLUMNS].notna().all(axis=1).to_numpy()
    return np.where(
        available, predictions @ weights["curve"], predictions @ weights["clinical"]
    )
