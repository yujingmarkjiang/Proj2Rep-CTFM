"""Target-free inputs for new clinical-only COMET patients and existing tasks."""

from __future__ import annotations

import numpy as np

from lungct.clinical_fusion import NUMERIC_NAMES, numeric_vector
from lungct.shared_llm import prepare_record_inputs


def is_comet(record):
    return (
        record.get("source") == "GEO_GSE132607"
        or record.get("cohort") == "COMET_IPF_US"
    )


def is_tcga(record):
    return record.get("source") == "TCGA_PFT"


def tcga_prompt(record):
    """Recorded lung-cancer cohort physiology, using pre-BD predictors only."""
    f = record["features"]

    def released(key):
        value = f.get(key)
        return "missing" if value is None else str(value)

    sex = (
        "missing"
        if f.get("female") is None
        else "Female"
        if f["female"] == 1
        else "Male"
    )
    return (
        "Task: estimate recorded post-bronchodilator airflow obstruction in a lung-cancer pulmonary-function cohort. "
        "Endpoint: measured post-bronchodilator FEV1/FVC below0.70. "
        f"Available clinical data: age {released('age_years')} years; sex {sex}; "
        f"smoking {released('smoking_status')}; pack-years {released('pack_years')}. "
        f"Pre-bronchodilator FEV1/FVC: {released('pre_fev1_fvc')}. "
        f"Pre-bronchodilator FEV1 percent predicted: {released('pre_fev1_percent_predicted')}. "
        "Absolute FEV1 and FVC volumes are not released and are missing. "
        "No CT image or spirometry quality grade is available to this model. "
        "Use the COPD output head."
    )


def comet_prompt(record):
    """Only clinical baseline observations; no invented CT date or outcome flags."""
    smoking = (
        "never smoked"
        if record["baseline_ever_smoker"] == 0
        else "ever smoked; current versus former smoking is not released"
    )
    return (
        "Task: fibrosis lung-function monitoring from a clinical study baseline. "
        "No CT image is available and the visit clock is not relative to a CT scan. "
        f"Age: {record['baseline_age']:g} years. Sex: {record['baseline_sex']}. "
        f"Smoking history: {smoking}. "
        f"Baseline FVC: {record['baseline_fvc_ml']:g} mL. "
        f"Baseline FVC percent predicted: {record['baseline_percent']:.2f}. "
        "Clinical assessment is the baseline visit, week zero. "
        "Estimate annual FVC change using the fibrosis output head."
    )


def expanded_numeric_vector(record, state):
    if not is_comet(record):
        return numeric_vector(record, state)
    if record["task"] != "fibrosis" or record["baseline_ever_smoker"] not in (0, 1):
        raise ValueError(
            "COMET records require fibrosis task and released ever-smoking indicator"
        )
    if state["feature_names"] != list(NUMERIC_NAMES):
        raise ValueError("Numeric feature order mismatch")
    
    
    ever = record["baseline_ever_smoker"]
    raw = np.full(15, np.nan)
    values = {
        "age_years": record["baseline_age"],
        "female": float(record["baseline_sex"] == "Female"),
        "smoking_never": float(ever == 0),
        "smoking_former": 0.0 if ever == 0 else np.nan,
        "smoking_current": 0.0 if ever == 0 else np.nan,
        "fvc_ml": record["baseline_fvc_ml"],
        "fvc_percent_predicted": record["baseline_percent"],
        "baseline_week": record["baseline_week"],
        "landmark_week": record["landmark_week"],
    }
    for key, value in values.items():
        raw[NUMERIC_NAMES.index(key)] = float(value)
    if np.isinf(raw).any():
        raise ValueError("Nonfinite COMET clinical input")
    fitted = state["tasks"]["fibrosis"]
    missing = np.isnan(raw)
    x = (np.where(missing, fitted["median"], raw) - fitted["mean"]) / fitted["scale"]
    vector = np.r_[x, missing.astype(float), 1.0, 0.0].astype(np.float32)
    if not np.isfinite(vector).all():
        raise ValueError("Invalid expanded clinical numeric features")
    return vector


def prepare_expanded_record(record, tokenizer, max_tokens=256, root=None, model=None):
    if model is None:
        raise ValueError("Saved numeric state and clinical priors are required")
    if is_comet(record):
        safe = {**record, "prompt": comet_prompt(record)}
    elif is_tcga(record):
        safe = {**record, "prompt": tcga_prompt(record)}
    else:
        safe = record
    
    
    prepared = prepare_record_inputs(
        safe, tokenizer, max_tokens, root, model.clinical_prior_config
    )
    return {
        **prepared,
        "numeric_features": expanded_numeric_vector(record, model.numeric_state),
    }
