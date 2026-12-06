"""Isolation of baseline waveform inputs and the patient-level feature join."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from copd_curve_model import design
from predict_copd_curves import curve_bank
from prepare_copd_curves import CURVE_COLUMNS, shape_features


def maneuver():
    sample = np.r_[np.zeros(20), np.arange(60), np.linspace(60, 0, 320)].astype(int)
    return {
        "SPATTYPE": "Pre",
        "SPAACC": "Y",
        "SPXRAW": ",".join(sample.astype(str)),
        "SPXPTS": len(sample),
        "SPAFACT": 1.1,
    }


def test_curve_scaling_and_shape():
    row = maneuver()
    a = shape_features(row["SPXRAW"], row["SPXPTS"], 1.0)
    b = shape_features(row["SPXRAW"], row["SPXPTS"], 1.1)
    np.testing.assert_allclose(b[:2], a[:2] * 1.1)
    np.testing.assert_allclose(b[2:], a[2:])
    with pytest.raises(ValueError, match="sample count"):
        shape_features(row["SPXRAW"], row["SPXPTS"] - 1, 1.1)


def test_maneuver_filter_and_patient_identity():
    row = maneuver()
    raw = {"patient_id": "one", "maneuvers": [row]}
    baseline = curve_bank(raw, "one", None)
    assert baseline.shape == (1, len(CURVE_COLUMNS))
    raw["maneuvers"].append({**row, "SPAACC": "N", "SPXRAW": "ignored"})
    pd.testing.assert_frame_equal(baseline, curve_bank(raw, "one", None))
    with pytest.raises(ValueError, match="different patients"):
        curve_bank(raw, "two", None)
    raw["maneuvers"].append({**row, "SPATTYPE": "Bron"})
    with pytest.raises(ValueError, match="Only pre"):
        curve_bank(raw, "one", None)


def test_no_future_or_cross_patient_features():
    f = {
        "smoking_status": "never",
        "pre_fev1_ml": 2000.0,
        "pre_fvc_ml": 3000.0,
        "pre_fev1_fvc": 2 / 3,
        "pre_pef_ml_s": 5200.0,
        "pre_fef257_ml_s": 1600.0,
    }
    row = {"patient_id": "two", "features": f, "target": {"post_fev1_fvc": 0.7}}
    bank = curve_bank({"patient_id": "one", "maneuvers": [maneuver()]}, "one", None)
    base = design([row], bank)
    assert base[CURVE_COLUMNS].isna().all(axis=None)
    row["target"]["post_fev1_fvc"] = 0.2
    f["post_fev1_ml"] = 2100
    pd.testing.assert_frame_equal(base, design([row], bank))
