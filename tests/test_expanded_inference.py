"""New cohort intake preserves missingness and discards outcome fields."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from predict_lung_expanded import allowed_expanded_input


def test_comet_intake_keeps_unknown_current_former_and_clinical_clock():
    record = {
        "patient_id": "comet",
        "source": "GEO_GSE132607",
        "baseline_age": 70,
        "baseline_sex": "Male",
        "baseline_fvc_ml": 3000,
        "baseline_percent": 80,
        "baseline_ever_smoker": 1,
        "baseline_week": 999,
        "landmark_week": 999,
        "prompt": "future FVC123",
        "targets": [{"fvc_ml": 123}],
        "label": 1,
    }
    safe, flags = allowed_expanded_input(record)
    assert safe["baseline_smoking_status"] == "Unknown ever-smoker"
    assert safe["baseline_week"] == safe["landmark_week"] == 0
    assert safe["features_path"] is None and flags
    assert not any(k in safe for k in ["prompt", "targets", "label"])


def test_tcga_intake_keeps_measured_pre_ratio_and_released_absence():
    record = {
        "patient_id": "tcga",
        "source": "TCGA_PFT",
        "features": {
            "age_years": 60,
            "female": 0,
            "smoking_status": "former",
            "pack_years": 30,
            "pre_fev1_fvc": 0.65,
            "pre_fev1_percent_predicted": 78,
            "pre_fev1_ml": 999999,
            "pre_fvc_ml": 999999,
        },
        "target": {"post_fev1_fvc": 0.60},
        "raw_pft": {"post": 60},
        "label": 1,
    }
    safe, flags = allowed_expanded_input(record)
    assert safe["features"]["pre_fev1_fvc"] == 0.65
    assert safe["features"]["pre_fev1_percent_predicted"] == 78
    assert safe["features"]["pre_fev1_ml"] is safe["features"]["pre_fvc_ml"] is None
    assert flags and not any(k in safe for k in ["target", "raw_pft", "label"])
    record["features"]["pre_fev1_fvc"] = float("nan")
    with pytest.raises(ValueError):
        allowed_expanded_input(record)
