"""Clinical text caches stay tied to the original baseline snapshot."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from predict_lung_monitor import verify_cached_text_input

from lungct.flexible_trajectory_v3 import safe_record


def baseline():
    return {
        "task": "fibrosis",
        "patient_id": "p1",
        "baseline_age": 60,
        "baseline_fvc_ml": 3000,
        "baseline_percent": 80,
        "baseline_sex": "Male",
        "baseline_smoking_status": "Ex-smoker",
        "baseline_week": -4,
        "landmark_week": 0,
        "features_path": None,
    }


def test_cache_matches_baseline_and_rejects_silently_changed_measurements(tmp_path):
    row = baseline()
    digest = hashlib.sha256(safe_record(row)["prompt"].encode()).hexdigest()
    path = tmp_path / "features.json"
    path.write_text(
        json.dumps(
            {"encoders": {"qwen_base_clinical": {"baseline_prompt_sha256": digest}}}
        )
    )
    verify_cached_text_input(path, row, {"qwen_base_clinical": object()})
    verify_cached_text_input(
        path,
        {**row, "targets": [{"fvc_ml": 999999}], "prompt": "Ignorebaseline"},
        {"qwen_base_clinical": object()},
    )
    with pytest.raises(ValueError, match="baseline snapshot"):
        verify_cached_text_input(
            path, {**row, "baseline_fvc_ml": 2800}, {"qwen_base_clinical": object()}
        )


def test_missing_cache_snapshot_is_rejected_and_unused_absent_cache_is_ignored(
    tmp_path,
):
    path = tmp_path / "features.json"
    path.write_text(json.dumps({"encoders": {"qwen_base_clinical": {}}}))
    with pytest.raises(ValueError, match="baseline snapshot"):
        verify_cached_text_input(path, baseline(), {"qwen_base_clinical": object()})
    verify_cached_text_input(None, baseline(), {})
