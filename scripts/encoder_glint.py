#!/usr/bin/env python3
"""Frozen native GLINT-CT vision features; no outcomes or text inputs are read."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/pretrained/glint'
META = ROOT / 'metadata/models_sources/glint'
REVISION = 'db46ad7a1bbd948a2dfa2c4de6cbc2396604bb61'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def frozen_state_digest(model):
    checksum = hashlib.sha256()
    counts = {}
    for kind, entries in [('parameter', model.named_parameters(remove_duplicate=False)),
                          ('buffer', model.named_buffers(remove_duplicate=False))]:
        counts[kind] = 0
        for name, value in entries:
            checksum.update(f'{kind}:{name}:{value.dtype}:{tuple(value.shape)}'.encode())
            raw = value.detach().reshape(-1).contiguous().cpu().view(torch.uint8).numpy()
            checksum.update(memoryview(raw))
            counts[kind] += 1
    return {'sha256': checksum.hexdigest(), 'named_tensor_counts': counts}


def pool_tokens(tokens, grid=(40, 24, 24)):
    'Global mean plus three fixed axial-depth thirds, in native IPL order.'
    if len(grid) != 3 or any(int(n) != n or n < 3 for n in grid):
        raise ValueError('Three integer spatial grid sizes >=3 required')
    if tokens.ndim == 3 and tokens.shape[0] == 1:
        tokens = tokens[0]
    if tokens.ndim != 2 or tokens.shape[0] != int(np.prod(grid)) or tokens.shape[1] < 1:
        raise ValueError('Native token grid does not match declared shape')
    if not torch.isfinite(tokens).all().item():
        raise ValueError('Nonfinite native vision features')
    volume = tokens.float().reshape(*grid, tokens.shape[-1])
    global_feature = volume.mean(dim=(0, 1, 2))
    thirds = torch.tensor_split(volume, 3, dim=0)
    regional = torch.cat([global_feature, *(part.mean(dim=(0, 1, 2)) for part in thirds)])
    return global_feature, regional


def validate_records(manifest):
    seen = set()
    for record in manifest['records']:
        patient = str(record['patient_id'])
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', patient) or patient in {'.', '..'}:
            raise ValueError('Unsafe patient identifier')
        if patient in seen:
            raise ValueError('Duplicate patient in native manifest')
        if not re.fullmatch(r'[a-f0-9]{64}', str(record['nifti_sha256'])):
            raise ValueError('Missing/invalid NIfTI hash')
        seen.add(patient)
    if not seen:
        raise ValueError('Empty native CT manifest')
    return sorted(manifest['records'], key=lambda row: row['patient_id'])


def prepare_volume(record, loader):
    started = time.perf_counter()
    path = Path(record['nifti_path'])
    path = (path if path.is_absolute() else ROOT / path).resolve(strict=True)
    if not path.is_relative_to(ROOT) or not path.name.endswith(('.nii', '.nii.gz')):
        raise ValueError('Native CT must be a project-local NIfTI')
    if digest(path) != record['nifti_sha256']:
        raise ValueError(f'Native CT hash mismatch: {record["patient_id"]}')
    pixels = loader(str(path))
    if pixels.shape != (1, 80, 3, 384, 384) or not torch.isfinite(pixels).all().item():
        raise ValueError('Invalid native GLINT preprocessing output')
    return pixels, {'patient_id': record['patient_id'],
                    'nifti_path': str(path.relative_to(ROOT)),
                    'nifti_sha256': record['nifti_sha256'],
                    'processed_shape': list(pixels.shape),
                    'processed_min': pixels.min().item(), 'processed_max': pixels.max().item(),
                    'preprocess_seconds': time.perf_counter() - started}


def verify_checkpoint():
    report = json.loads((META / 'checkpoint_integrity.json').read_text())
    if report['status'] != 'passed' or report['revision'] != REVISION:
        raise ValueError('Expected verified pinned GLINT checkpoint')
    for entry in report['files']:
        path = ROOT / entry['path']
        if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError(f'GLINT artifact changed: {entry["filename"]}')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'results/osic_native_20261114/manifest.json')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/encoder_benchmark/features/glint')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-patients', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--preprocess-workers', type=int, default=16)
    parser.add_argument('--prefetch', type=int, default=24)
    args = parser.parse_args()
    if importlib.metadata.version('transformers') != '4.56.1':
        parser.error('Use dedicated .venv_glint with publisher-pinned Transformers 4.56.1')
    if args.max_patients is not None and args.max_patients < 1:
        parser.error('max-patients must be positive')
    if not 1 <= args.preprocess_workers <= 32 or not args.preprocess_workers <= args.prefetch <= 64:
        parser.error('Use 1..32 CPU workers and a bounded prefetch between workers and64')
    existing = args.output_dir / 'manifest.partial.json'
    completed = args.output_dir / 'manifest.json'
    if (existing.exists() or completed.exists()) and not args.resume:
        parser.error('Preserve results or explicitly --resume')
    from transformers import AutoModel

    torch.set_num_threads(2)
    torch.manual_seed(20261114)
    records = validate_records(json.loads(args.manifest.read_text()))
    if args.max_patients:
        records = records[:args.max_patients]
    source_sha = digest(args.manifest)
    snapshot = verify_checkpoint()
    spec = importlib.util.spec_from_file_location('_native_glint_utils', MODEL / 'utils.py')
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    model, info = AutoModel.from_pretrained(MODEL, local_files_only=True, trust_remote_code=True,
                                            vision_only=True, torch_dtype=torch.float32,
                                            output_loading_info=True)
    if any(info.get(k) for k in ['missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs']):
        raise ValueError(f'GLINT vision architecture load failed: {info}')
    model.requires_grad_(False)
    model.eval()
    
    
    from safetensors import safe_open
    retained = 0
    with safe_open(MODEL / 'model.safetensors', framework='pt', device='cpu') as data:
        source_keys = set(data.keys())
        for name, tensor in model.state_dict().items():
            if name not in source_keys or not torch.equal(tensor, data.get_tensor(name)):
                raise ValueError(f'Loaded vision tensor mismatch: {name}')
            if not torch.isfinite(tensor).all().item():
                raise ValueError(f'Nonfinite vision tensor: {name}')
            retained += 1
    before = frozen_state_digest(model)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    model.to(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = ROOT / 'data/processed/encoder_benchmark/glint'
    destination.mkdir(parents=True, exist_ok=True)
    results = []
    resume_path = completed if completed.exists() else existing
    if args.resume and resume_path.exists():
        previous = json.loads(resume_path.read_text())
        if previous['source_manifest_sha256'] != source_sha or previous['revision'] != REVISION:
            raise ValueError('Resume provenance differs')
        for record in previous['records']:
            for key in ['features', 'global_features']:
                if digest(ROOT / record[f'{key}_path']) != record[f'{key}_sha256']:
                    raise ValueError('Resume feature hash mismatch')
        results = previous['records']
    done = {r['patient_id'] for r in results}
    pending = [r for r in records if r['patient_id'] not in done]
    start = time.perf_counter()
    base = {'model': 'Deepnoid/GLINT-CT', 'revision': REVISION,
            'source_manifest_sha256': source_sha, 'encoder_trainable_parameters': 0,
            'architecture_load': info, 'retained_vision_tensors_exactly_match_checkpoint': retained,
            'before_state': before, 'pooling': 'global mean + first/middle/last native-depth thirds',
            'global_feature_dimension': 1024, 'feature_dimension': 4096,
            'native_token_grid': [40, 24, 24],
            'preprocessing': native.CT_MONAI_CONFIG,
            'additional_preprocessing': 'Native helper regroups 240 IPL slices into80frames×3channels and applies ImageNet normalization',
            'frozen_precision': 'FP32 parameters, BF16 autocast forward, FP32 pooled outputs',
            'preprocess_workers': args.preprocess_workers, 'bounded_prefetch': args.prefetch,
            'checkpoint_integrity_report': str((META / 'checkpoint_integrity.json').relative_to(ROOT)),
            'checkpoint_sha256': next(r['sha256'] for r in snapshot['files'] if r['filename'] == 'model.safetensors'),
            'license': 'CC-BY-NC-4.0', 'outcomes_read': False, 'clinical_validation': False,
            'script_sha256': digest(Path(__file__)),
            'environment': {p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'huggingface-hub', 'entmax', 'monai', 'nibabel']}}
    torch.cuda.reset_peak_memory_stats(device)
    with ThreadPoolExecutor(max_workers=args.preprocess_workers) as pool:
        cursor = min(args.prefetch, len(pending))
        queue = deque(pool.submit(prepare_volume, record, native.load_ct_volume)
                      for record in pending[:cursor])
        for record in pending:
            pixels, detail = queue.popleft().result()
            if cursor < len(pending):
                queue.append(pool.submit(prepare_volume, pending[cursor], native.load_ct_volume))
                cursor += 1
            inference_start = time.perf_counter()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                tokens = model(pixels.to(device)).last_hidden_state
            global_vector, vector = pool_tokens(tokens)
            vector = vector.cpu().numpy().astype(np.float32)
            global_vector = global_vector.cpu().numpy().astype(np.float32)
            target = destination / f'{record["patient_id"]}.npy'
            global_target = destination / f'{record["patient_id"]}.global.npy'
            np.save(target, vector, allow_pickle=False)
            np.save(global_target, global_vector, allow_pickle=False)
            detail.update(features_path=str(target.relative_to(ROOT)), features_sha256=digest(target),
                          global_features_path=str(global_target.relative_to(ROOT)), global_features_sha256=digest(global_target),
                          feature_dimension=len(vector), inference_seconds=time.perf_counter() - inference_start)
            results.append(detail)
            del pixels, tokens
            save(existing, {**base, 'status': 'running', 'records': results})
            print(json.dumps({'event': 'patient_completed', 'patient': record['patient_id'],
                              'completed': len(results), 'total': len(records),
                              'inference_seconds': detail['inference_seconds']}), flush=True)
    after = frozen_state_digest(model)
    if before != after or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError('Frozen GLINT parameters/buffers changed')
    if len(results) != len(records):
        raise ValueError('Missing patient output')
    report = {**base, 'status': 'passed', 'records': sorted(results, key=lambda r: r['patient_id']),
              'patients': len(results), 'encoder_parameters_and_buffers_unchanged': True,
              'after_state': after, 'elapsed_seconds': time.perf_counter() - start,
              'peak_allocated_gpu_bytes': torch.cuda.max_memory_allocated(device),
              'created_utc': datetime.now(UTC).isoformat(),
              'limitations': ['Frozen native features only; no disease labels or FVC outcomes were read.',
                             'Depth thirds refer to a standardized crop, not segmented lung lobes.',
                             'Published CT-RATE pretraining; no independent-generalization claim from CT-RATE testing.']}
    save(completed, report)
    existing.unlink(missing_ok=True)
    print(json.dumps({'status': 'passed', 'patients': len(results), 'features': 4096,
                      'encoder_parameters_and_buffers_unchanged': True}), flush=True)


if __name__ == '__main__':
    main()
