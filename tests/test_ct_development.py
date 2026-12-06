"""CPU checks for fixed normalization, data boundaries and DDP loss scaling."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.nn.functional import all_gather
from torch.nn.parallel import DistributedDataParallel

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
sys.path.insert(0, str(PROJECT / "src"))

import ct_development

from lungct.adaptation import StableCTEncoder, stability_loss


class ToyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Conv3d(1, 2, 1), nn.BatchNorm3d(2), nn.ReLU()),
            nn.Sequential(nn.Conv3d(2, 3, 1), nn.BatchNorm3d(3), nn.ReLU()),
        ])

    def forward(self, x):
        output = []
        for layer in self.layers:
            x = layer(x)
            output.append(x)
        return output


def test_fixed_bn_survives_train_calls_and_final_stage_learns():
    torch.manual_seed(7)
    model = StableCTEncoder(ToyEncoder())
    parameters_before = {n: p.detach().clone() for n, p in model.encoder.named_parameters()}
    buffers_before = {n: b.detach().clone() for n, b in model.encoder.named_buffers()}
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    for _ in range(3):
        model.eval()
        model.train()
        assert model.training
        assert all(not m.training for m in model.encoder.modules())
        optimizer.zero_grad(set_to_none=True)
        output = model(torch.randn(4, 1, 4, 4, 4))
        assert output.shape == (4, 3)
        loss = (output - 0.5).square().mean()
        loss.backward()
        for name, parameter in model.encoder.named_parameters():
            if name.startswith("layers.1."):
                assert parameter.requires_grad
                assert parameter.grad is not None
                assert torch.isfinite(parameter.grad).all()
            else:
                assert not parameter.requires_grad
                assert parameter.grad is None
        optimizer.step()
    changed = []
    for name, parameter in model.encoder.named_parameters():
        if name.startswith("layers.1."):
            changed.append(not torch.equal(parameter, parameters_before[name]))
        else:
            assert torch.equal(parameter, parameters_before[name])
    assert any(changed)
    
    assert not torch.equal(model.encoder.layers[-1][1].bias, parameters_before["layers.1.1.bias"])
    for name, value in model.encoder.named_buffers():
        assert torch.equal(value, buffers_before[name]), name


@pytest.fixture
def development_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(ct_development, "ROOT", tmp_path)
    records = []
    partitions = {}
    for i, split in enumerate(("train", "train", "validation", "validation")):
        patient = f"patient-{i}"
        path = tmp_path / f"data/processed/ct_pilot/{patient}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, a=np.full((64, 64, 64), 0.1 * i, dtype=np.float16),
                            b=np.full((64, 64, 64), 0.1 * i + 0.05, dtype=np.float16))
        records.append({"patient_id": patient, "split": split, "cache": str(path.relative_to(tmp_path)),
                        "series_a": f"series-{i}-a", "series_b": f"series-{i}-b",
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        partitions[patient] = split
    
    
    records.append({"patient_id": "reserved-test", "split": "test",
                    "cache": "unavailable_test_input_do_not_open.npz",
                    "series_a": "reserved-test-a", "series_b": "reserved-test-b", "sha256": "invalid"})
    partitions["reserved-test"] = "test"
    manifest = tmp_path / "manifest.json"
    content = {"records": records, "patient_split": partitions}
    manifest.write_text(json.dumps(content))
    return manifest, content


def test_loader_never_opens_test_arrays(development_manifest, monkeypatch):
    path, _content = development_manifest
    opened = []
    original = np.load

    def tracked_load(target, *args, **kwargs):
        opened.append(Path(target).name)
        assert "test" not in Path(target).name
        return original(target, *args, **kwargs)

    monkeypatch.setattr(np, "load", tracked_load)
    records, arrays, counts = ct_development.load_development_inputs(path)
    assert len(records) == len(opened) == 4
    assert arrays.shape == (4, 2, 64, 64, 64)
    assert counts == {"train": 2, "validation": 2}
    assert all(record["split"] != "test" for record in records)


def test_loader_rejects_partition_mismatch_before_loading(development_manifest, monkeypatch):
    path, content = development_manifest
    content["records"][0]["split"] = "validation"
    path.write_text(json.dumps(content))

    def forbidden_load(*args, **kwargs):
        pytest.fail("Partition mismatch must be rejected before any array is opened")

    monkeypatch.setattr(np, "load", forbidden_load)
    with pytest.raises(ValueError, match="disagrees with patient partition"):
        ct_development.load_development_inputs(path)


def test_loader_rejects_changed_cache_hash(development_manifest):
    path, content = development_manifest
    content["records"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="Cache hash mismatch"):
        ct_development.load_development_inputs(path)


def test_loader_rejects_cross_patient_series_ownership(development_manifest):
    path, content = development_manifest
    content["records"][1]["series_a"] = content["records"][0]["series_a"]
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="Series belongs to multiple"):
        ct_development.load_development_inputs(path)


def test_stability_loss_rejects_an_incomplete_reconstruction_pair():
    
    with pytest.raises(ValueError, match="complete adjacent reconstruction pairs"):
        stability_loss(torch.ones(3, 4), torch.ones(3, 4), torch.ones(4))


def _global_loss_gradient_worker(rank, init_path):
    torch.set_num_threads(1)
    x = torch.tensor([[1., 2.], [2., -1.], [-2., 3.], [3., 4.],
                      [0.5, 1.], [1., -0.5], [-1., 1.5], [1.5, 2.]], dtype=torch.float64)
    teacher = torch.tensor([[.2, .4, .7], [.3, .1, .8], [.4, .2, .9], [.2, .1, .7],
                            [.7, .2, .4], [.5, .3, .7], [.4, .7, .2], [.2, .8, .3]], dtype=torch.float64)
    weight = torch.tensor([[.2, -.4], [.1, .3], [-.2, .1]], dtype=torch.float64)
    reference_std = torch.full((3,), 5., dtype=torch.float64)
    baseline = nn.Linear(2, 3, bias=False, dtype=torch.float64)
    with torch.no_grad():
        baseline.weight.copy_(weight)
    loss, _ = stability_loss(baseline(x), teacher, reference_std)
    loss.backward()
    expected = baseline.weight.grad.clone()
    dist.init_process_group("gloo", init_method=f"file://{init_path}", rank=rank,
                            world_size=2, timeout=timedelta(seconds=45))
    try:
        model = nn.Linear(2, 3, bias=False, dtype=torch.float64)
        with torch.no_grad():
            model.weight.copy_(weight)
        distributed = DistributedDataParallel(model)
        features = distributed(x[rank * 4:(rank + 1) * 4])
        global_features = torch.cat(all_gather(features), dim=0)
        loss, _ = stability_loss(features, teacher[rank * 4:(rank + 1) * 4],
                                 reference_std, global_features)
        loss.backward()
        torch.testing.assert_close(distributed.module.weight.grad, expected, rtol=1e-9, atol=1e-9)
    finally:
        dist.destroy_process_group()


def test_distributed_stability_loss_matches_global_batch_gradient(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    mp.spawn(_global_loss_gradient_worker, args=(str(tmp_path / "gloo_init"),), nprocs=2, join=True)
