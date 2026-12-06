"""Independent checks of patient isolation and portable nonlinear-readout fitting."""

import importlib.util
import io
from pathlib import Path

import numpy as np
import pytest
import torch

MODULE_PATH = Path(__file__).resolve().parents[1] / "experiments/nonlinear_readout/core.py"
SPEC = importlib.util.spec_from_file_location("nonlinear_readout_review_core", MODULE_PATH)
core = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(core)


def samples(count=10, dim=4):
    rng = np.random.default_rng(42)
    result = []
    for i in range(count):
        x = rng.normal(size=(i % 3 + 2, dim))
        y = x + 0.3 + 0.1 * np.sin(x)
        result.append(tuple(torch.tensor(a, dtype=torch.float64) for a in (x, y)))
    return result


def test_grouped_cv_holds_out_each_entire_patient_once():
    ids = [f"C{i:03}" for i in range(10)]
    folds = core.cv_fold_split(ids)
    validation = []
    for train, val in folds:
        assert set(train).isdisjoint(val)
        assert set(train) | set(val) == set(range(10))
        assert len(train) == 8 and len(val) == 2
        validation.extend(val)
    assert sorted(validation) == list(range(10))
    with pytest.raises(ValueError):
        core.cv_fold_split(ids[::-1])
    with pytest.raises(ValueError):
        core.cv_fold_split(["C001"] * 10)


def test_patient_equal_normalization_is_invariant_to_repeated_slabs():
    data = samples()
    repeated = list(data)
    repeated[0] = tuple(a.repeat(7, 1) for a in data[0])
    for expected, observed in zip(core.normalization(data), core.normalization(repeated), strict=True):
        torch.testing.assert_close(observed, expected, rtol=1e-12, atol=1e-12)


def test_validation_patient_cannot_change_training_normalization():
    data = samples()
    train, val = core.cv_fold_split([f"C{i:03}" for i in range(10)])[0]
    before = core.normalization([data[i] for i in train])
    for i in val:
        data[i] = tuple(a * 1e6 + 1e7 for a in data[i])
    after = core.normalization([data[i] for i in train])
    for expected, observed in zip(before, after, strict=True):
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)


def test_final_short_refit_matches_long_run_checkpoint_and_serialized_prediction():
    data = samples(count=5)
    saved = core.fit_neural(data, width=3, steps=7, checkpoints=(3, 7), seed=312)
    short = core.fit_neural(data, width=3, steps=3, checkpoints=(3,), seed=312)[3]
    for name in short["state"]:
        torch.testing.assert_close(short["state"][name], saved[3]["state"][name], rtol=0, atol=0)
    features = np.random.default_rng(7).normal(size=(6, 4)).astype(np.float32)
    expected = core.predict_model(short, features)
    stream = io.BytesIO()
    torch.save(short, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=True)
    np.testing.assert_array_equal(core.predict_model(restored, features), expected)
    extreme = np.full((2, 4), 1e4, dtype=np.float32)
    prediction = core.predict_model(short, extreme)
    residual = (prediction - extreme - short["bias"].numpy()) / short["scale"].numpy()
    assert np.abs(residual).max() <= 3.005  
    with pytest.raises(ValueError):
        core.fit_neural(data, width=3, steps=401, checkpoints=(401,))


def test_selector_requires_better_than_one_percent_support_gain():
    losses = np.array([[1.0, 1.0], [0.995, 0.995], [1.01, 1.01]])
    assert core.select_recipe(losses, legacy_index=0)[0] == 0
    losses[1] = 0.98
    assert core.select_recipe(losses, legacy_index=0)[0] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_portable_cpu_prediction_matches_same_frozen_network_on_cuda():
    model = core.fit_neural(samples(count=5), width=3, steps=3, checkpoints=(3,), seed=19)[3]
    features = np.random.default_rng(16).normal(size=(7, 4)).astype(np.float32)
    expected = core.predict_model(model, features)
    network = core.Residual(4, model["width"]).cuda().eval()
    network.load_state_dict(model["state"])
    x = torch.tensor(features, device="cuda")
    center, bias, scale = [model[k].cuda() for k in ("center", "bias", "scale")]
    with torch.no_grad():
        observed = x + bias + scale * network((x - center) / scale)
    np.testing.assert_allclose(observed.cpu().numpy(), expected, rtol=2e-5, atol=2e-6)
