#!/usr/bin/env python3
"""Cache frozen original CT-FM features for the bounded CT-RATE sample."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from safetensors.torch import load_file

from ct_pilot import ROOT, embedding, load_model, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    torch.set_num_threads(2)
    source = ROOT / 'data/manifests/ct_rate_partial.json'
    sample = json.loads(source.read_text())
    model = load_model(args.device).eval().requires_grad_(False)
    base_path = ROOT / 'models/pretrained/ct_fm/model.safetensors'
    expected_sha = json.loads((ROOT / 'metadata/model_registry.json').read_text())['models']
    expected_sha = next(r['sha256'] for r in expected_sha if r['id'] == 'ct_fm')
    if sha256(base_path) != expected_sha:
        raise ValueError('CT-FM base checkpoint hash mismatch')
    records = []
    for record in sample['records']:
        path = ROOT / record['scaled_cache']
        if sha256(path) != record['scaled_cache_sha256']:
            raise ValueError('Scaled input cache hash mismatch')
        array = np.load(path, allow_pickle=False)
        if array.shape != (64, 64, 64) or not np.isfinite(array).all():
            raise ValueError('Unexpected CT input cache')
        with torch.inference_mode():
            features = embedding(model, torch.from_numpy(array[None, None]).to(args.device)).cpu().numpy()[0]
        if features.shape != (512,) or not np.isfinite(features).all():
            raise ValueError('Invalid frozen CT features')
        target = path.with_name(path.stem + '_ctfm_features.npy')
        np.save(target, features)
        records.append({**record, 'features_path': str(target.relative_to(ROOT)), 'features_sha256': sha256(target)})
    base = load_file(base_path)
    unchanged = all(torch.equal(tensor.detach().cpu(), base[name]) for name, tensor in model.state_dict().items())
    if not unchanged or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Frozen CT-FM parameters or buffers changed')
    report = {'status': 'passed', 'records': records, 'source_manifest_sha256': sha256(source),
              'encoder': 'original CT-FM', 'base_checkpoint_sha256': expected_sha,
              'encoder_parameters_and_buffers_unchanged': unchanged, 'encoder_trainable_parameters': 0,
              'features_shape': [len(records), 512], 'input_intensities': 'corrected CT-RATE v2 header scaling applied by nibabel',
              'input_geometry': 'coarse whole-volume 64-cube SPL; not a lesion-sensitivity validated pipeline',
              'scope': 'training-sample engineering only; no clinical or independent validation'}
    output = ROOT / 'data/manifests/ct_rate_partial_features.json'
    write_json(output, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}, indent=2))


if __name__ == '__main__':
    main()
