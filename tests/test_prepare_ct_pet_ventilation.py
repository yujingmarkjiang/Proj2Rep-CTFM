"""Do not infer missing physiological endpoints from the small TCIA sheet."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_ct_pet_ventilation as module


def fixture_sheet():
    frame = pd.DataFrame([[None] * 4 for _ in range(30)])
    frame.iloc[8, 2] = "FEV1% pred."
    frame.iloc[8, 3] = "Volume (L)"
    for index in range(10, 30):
        frame.iloc[index, 1] = index - 9
    frame.iloc[10, 2] = 90
    frame.iloc[10, 3] = 2.04
    return frame


def test_only_explicit_fev1_percent_target_is_named(monkeypatch):
    monkeypatch.setattr(pd, "read_excel", lambda *args, **kwargs: fixture_sheet())
    rows = module.pft_records()
    assert len(rows) == 20
    assert rows[0]["fev1_percent_predicted"] == 90
    assert rows[0]["reported_volume_l"] == 2.04
    assert rows[0]["fvc_ml"] is None
    assert rows[0]["fev1_fvc"] is None
    assert rows[0]["copd_diagnosis_label"] is None
    assert rows[1]["fev1_percent_predicted"] is None


def test_changed_source_headers_require_review(monkeypatch):
    frame = fixture_sheet()
    frame.iloc[8, 2] = "FVC"
    monkeypatch.setattr(pd, "read_excel", lambda *args, **kwargs: frame)
    with pytest.raises(ValueError, match="layout"):
        module.pft_records()
