#!/usr/bin/env python3
"""Frozen native RadFinder retrieval+disease features; no outcomes are read."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from encoder_glint import digest, frozen_state_digest, save, validate_records

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/pretrained/radfinder'
META = ROOT / 'metadata/models_sources/radfinder'
REVISION = 'cffab25fa537886f835eadb8b416d2829f383c08'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'


os.environ['MEDV_DATA_DIR'] = str(ROOT / 'data/interim/radfinder_runtime')
os.environ['MEDV_OUTPUT_DIR'] = str(ROOT / 'results/encoder_benchmark/features/radfinder/runtime')


def combine_features(retrieval, disease):
    if retrieval.shape != (1, 512) or disease is None or disease.shape != retrieval.shape:
        raise ValueError('Expected one native512D retrieval and512D disease embedding')
    if not torch.isfinite(retrieval).all().item() or not torch.isfinite(disease).all().item():
        raise ValueError('Nonfinite RadFinder embedding')
    return retrieval[0].float(), disease[0].float(), torch.cat([retrieval[0], disease[0]]).float()


def verify_checkpoint():
    report = json.loads((META / 'checkpoint_integrity.json').read_text())
    if report['status'] != 'passed' or report['revision'] != REVISION:
        raise ValueError('Expected the verified pinned RadFinder snapshot')
    for entry in report['files']:
        path = ROOT / entry['path']
        if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError(f'RadFinder source artifact changed: {entry["filename"]}')
    return report


def prepare_volume(record, processor):
    started = time.perf_counter()
    path = Path(record['nifti_path'])
    path = (path if path.is_absolute() else ROOT / path).resolve(strict=True)
    if not path.is_relative_to(ROOT) or not path.name.endswith(('.nii', '.nii.gz')):
        raise ValueError('Native CT must be a project-local NIfTI')
    if digest(path) != record['nifti_sha256']:
        raise ValueError(f'Native CT hash mismatch: {record["patient_id"]}')
    inputs = processor(str(path))
    pixels, grid = inputs['pixel_values'], inputs['grid_size']
    if pixels.ndim != 5 or tuple(pixels.shape[1:]) != (1, 128, 128, 32):
        raise ValueError('Unexpected native RadFinder window shape')
    if grid.shape != (1, 3) or int(grid.prod()) != len(pixels) or (grid < 1).any():
        raise ValueError('Window grid does not cover the native processor output')
    if not torch.isfinite(pixels).all().item() or pixels.min().item() < -0.001 or pixels.max().item() > 1.001:
        raise ValueError('Invalid native HU scaling')
    return inputs, {'patient_id': record['patient_id'], 'nifti_path': str(path.relative_to(ROOT)),
                    'nifti_sha256': record['nifti_sha256'], 'grid_size': grid.tolist(),
                    'processed_shape': list(pixels.shape), 'processed_min': pixels.min().item(),
                    'processed_max': pixels.max().item(),
                    'preprocess_seconds': time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'results/osic_native_20261114/manifest.json')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/encoder_benchmark/features/radfinder')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-patients', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--preprocess-workers', type=int, default=16)
    parser.add_argument('--prefetch', type=int, default=24)
    args = parser.parse_args()
    if not 1 <= args.preprocess_workers <= 32 or not args.preprocess_workers <= args.prefetch <= 64:
        parser.error('Use 1..32 CPU workers and bounded prefetch between workers and64')
    partial = args.output_dir / 'manifest.partial.json'
    completed = args.output_dir / 'manifest.json'
    if (partial.exists() or completed.exists()) and not args.resume:
        parser.error('Preserve existing results or explicitly --resume')
    if args.max_patients is not None and args.max_patients < 1:
        parser.error('max-patients must be positive')
    from transformers import AutoImageProcessor, AutoModel

    torch.set_num_threads(2)
    torch.manual_seed(20261114)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    records = validate_records(json.loads(args.manifest.read_text()))
    if args.max_patients:
        records = records[:args.max_patients]
    source_sha = digest(args.manifest)
    snapshot = verify_checkpoint()
    model, loading = AutoModel.from_pretrained(MODEL, local_files_only=True, trust_remote_code=True,
                                              dtype=torch.float32, output_loading_info=True)
    loading = {name: sorted(value) if isinstance(value, set) else value for name, value in loading.items()}
    if any(loading.get(k) for k in ['missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs']):
        raise ValueError(f'RadFinder checkpoint architecture mismatch: {loading}')
    model.requires_grad_(False)
    model.eval()
    from safetensors import safe_open
    with safe_open(MODEL / 'model.safetensors', framework='pt', device='cpu') as data:
        source_keys = tuple(data.keys())
        bad = [name for name in source_keys if not torch.isfinite(data.get_tensor(name)).all().item()]
        tensor_count = len(source_keys)
    if bad:
        raise ValueError(f'Nonfinite checkpoint tensors: {bad}')
    before = frozen_state_digest(model)
    model.to(device)
    processor = AutoImageProcessor.from_pretrained(MODEL, local_files_only=True, trust_remote_code=True)
    
    
    wrapper = importlib.import_module(type(model).__module__)
    build_batch = wrapper._build_image_batch
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = ROOT / 'data/processed/encoder_benchmark/radfinder'
    destination.mkdir(parents=True, exist_ok=True)
    results = []
    resume_path = completed if completed.exists() else partial
    if args.resume and resume_path.exists():
        old = json.loads(resume_path.read_text())
        if old['source_manifest_sha256'] != source_sha or old['revision'] != REVISION:
            raise ValueError('Resume provenance differs')
        for row in old['records']:
            for key in ['features', 'retrieval_features', 'disease_features']:
                if digest(ROOT / row[f'{key}_path']) != row[f'{key}_sha256']:
                    raise ValueError('Resume feature hash mismatch')
        results = old['records']
    done = {r['patient_id'] for r in results}
    pending = [r for r in records if r['patient_id'] not in done]
    source_provenance = json.loads((META / 'source_provenance.json').read_text())
    base = {'model': 'lmb-freiburg/radfinder', 'revision': REVISION,
            'source_manifest_sha256': source_sha, 'encoder_trainable_parameters': 0,
            'checkpoint_architecture_load': loading, 'all_checkpoint_tensors_finite': True,
            'checkpoint_tensor_count': tensor_count,
            'before_state': before, 'feature_dimension': 1024, 'retrieval_feature_dimension': 512,
            'disease_feature_dimension': 512, 'pooling': 'Published retrieval512D + disease512D embeddings, concatenated from one native image-only forward',
            'preprocessing': model.config.image_preprocessing,
            'native_source': source_provenance,
            'frozen_precision': 'FP32 weights, BF16 autocast forward, FP32 saved features',
            'preprocess_workers': args.preprocess_workers, 'bounded_prefetch': args.prefetch,
            'checkpoint_sha256': next(r['sha256'] for r in snapshot['files'] if r['filename'] == 'model.safetensors'),
            'license': 'CC-BY-NC-SA-4.0 weights; MIT code', 'script_sha256': digest(Path(__file__)),
            'outcomes_read': False, 'clinical_validation': False,
            'environment': {p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'radfinder', 'timm', 'monai', 'nibabel']}}
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    with ThreadPoolExecutor(max_workers=args.preprocess_workers) as pool:
        cursor = min(args.prefetch, len(pending))
        queue = deque(pool.submit(prepare_volume, record, processor) for record in pending[:cursor])
        for record in pending:
            inputs, detail = queue.popleft().result()
            if cursor < len(pending):
                queue.append(pool.submit(prepare_volume, pending[cursor], processor))
                cursor += 1
            inference_started = time.perf_counter()
            pixels = inputs['pixel_values'].to(device, dtype=torch.float32)
            grid = inputs['grid_size'].to(device)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                outputs = model.model.forward_image_only(build_batch(pixels, grid))
            retrieval, disease, features = combine_features(outputs.image_embeddings, outputs.image_embeddings_secondary)
            for key, tensor in [('features', features), ('retrieval_features', retrieval), ('disease_features', disease)]:
                target = destination / f'{record["patient_id"]}.{key}.npy'
                np.save(target, tensor.cpu().numpy().astype(np.float32), allow_pickle=False)
                detail[f'{key}_path'] = str(target.relative_to(ROOT))
                detail[f'{key}_sha256'] = digest(target)
            detail['global_features_path'] = detail['retrieval_features_path']
            detail['global_features_sha256'] = detail['retrieval_features_sha256']
            detail.update(feature_dimension=1024, inference_seconds=time.perf_counter() - inference_started)
            results.append(detail)
            del inputs, pixels, grid, outputs
            save(partial, {**base, 'status': 'running', 'records': results})
            print(json.dumps({'event': 'patient_completed', 'patient': record['patient_id'],
                              'completed': len(results), 'total': len(records),
                              'inference_seconds': detail['inference_seconds']}), flush=True)
    after = frozen_state_digest(model)
    if before != after or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError('Frozen RadFinder weights/buffers changed')
    if len(results) != len(records):
        raise ValueError('Incomplete RadFinder patient outputs')
    save(completed, {**base, 'status': 'passed', 'records': sorted(results, key=lambda r: r['patient_id']),
                     'patients': len(results), 'encoder_parameters_and_buffers_unchanged': True,
                     'after_state': after, 'elapsed_seconds': time.perf_counter() - started,
                     'peak_allocated_gpu_bytes': torch.cuda.max_memory_allocated(device),
                     'created_utc': datetime.now(UTC).isoformat(),
                     'limitations': ['Frozen feature extraction only, no clinical outcomes or text reports read.',
                                    'The model uses CT-RATE in pretraining; CT-RATE testing is not external generalization.']})
    partial.unlink(missing_ok=True)
    print(json.dumps({'status': 'passed', 'patients': len(results), 'features': 1024,
                      'encoder_parameters_and_buffers_unchanged': True}), flush=True)


if __name__ == '__main__':
    main()
