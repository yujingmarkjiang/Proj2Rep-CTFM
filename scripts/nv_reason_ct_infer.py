#!/usr/bin/env python3
'Frozen, local-only NV-Reason-CT engineering inference on an authorized CT.'
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'

ROOT = Path(__file__).resolve().parents[1]
REVISION = '386b93e034983f6c1fc841a43833a1b6a0cd9c13'
MODEL_DIR = ROOT / 'models/pretrained/nv_reason_ct'
INTEGRITY = ROOT / 'metadata/models_sources/nv_reason_ct/checkpoint_integrity.json'


def sha256(path: Path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def verify_snapshot():
    report = json.loads(INTEGRITY.read_text())
    if report['status'] != 'passed' or report['revision'] != REVISION:
        raise ValueError('Requires the verified, pinned NV-Reason-CT snapshot')
    for entry in report['files']:
        path = (ROOT / entry['path']).resolve()
        if not path.is_relative_to(MODEL_DIR.resolve()):
            raise ValueError('Model manifest path escaped the snapshot')
        if path.stat().st_size != entry['bytes'] or sha256(path) != entry['sha256']:
            raise ValueError(f'Model artifact changed: {entry["filename"]}')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--volume', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-new-tokens', type=int, default=8)
    parser.add_argument('--prompt', default='Is a pleural effusion present in this CT? Answer only Yes or No.')
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 128:
        parser.error('Engineering inference allows between 1 and 128 generated tokens')
    if args.output.exists():
        raise FileExistsError('Preserve existing output by choosing a new output path')
    if importlib.metadata.version('transformers') != '5.6.2':
        raise RuntimeError('Use .venv_nv_reason with the publisher-pinned Transformers 5.6.2')

    import nibabel as nib
    import numpy as np
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(2)
    torch.manual_seed(20261114)
    snapshot = verify_snapshot()
    source_path = args.volume.resolve(strict=True)
    if not source_path.name.endswith(('.nii', '.nii.gz')):
        raise ValueError('Publisher processor expects a NIfTI CT volume')
    source_hash = sha256(source_path)
    image = nib.load(source_path)
    array = image.get_fdata(dtype=np.float32)
    if array.ndim != 3 or not np.isfinite(array).all():
        raise ValueError('CT must contain one finite three-dimensional volume')
    if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-8:
        raise ValueError('CT requires an invertible finite physical affine')
    source = {
        'path': str(source_path), 'sha256': source_hash, 'bytes': source_path.stat().st_size,
        'shape': list(array.shape), 'spacing_mm': [float(x) for x in image.header.get_zooms()],
        'orientation': list(nib.aff2axcodes(image.affine)),
        'scaled_hu_min': float(array.min()), 'scaled_hu_max': float(array.max()),
        'nifti_proxy_slope': float(image.dataobj.slope),
        'nifti_proxy_intercept': float(image.dataobj.inter),
        'scaling': 'Original file path passed to MONAI/NIfTI loader; NIfTI slope/intercept applied once by loader, no manual HU transform',
    }
    del array, image
    print(json.dumps({'event': 'verified_snapshot_and_input', 'revision': REVISION,
                      'source_shape': source['shape']}), flush=True)
    load_start = time.perf_counter()
    model, loading = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, local_files_only=True, trust_remote_code=True,
        dtype=torch.bfloat16, attn_implementation='sdpa', output_loading_info=True,
    )
    loading = {key: sorted(value) if isinstance(value, set) else value
               for key, value in loading.items()}
    if any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError(f'Checkpoint architecture mismatch: {loading}')
    model.requires_grad_(False)
    model.eval().to(args.device)
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError('Frozen baseline unexpectedly contains trainable parameters')
    if any(m.training for m in model.modules()):
        raise ValueError('Frozen baseline unexpectedly contains training-mode modules')
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    load_seconds = time.perf_counter() - load_start
    versions = {name: p._version for name, p in model.named_parameters()}
    print(json.dumps({'event': 'frozen_model_loaded', 'model_class': type(model).__name__,
                      'trainable_parameters': 0, 'load_seconds': load_seconds}), flush=True)
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': args.prompt}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    preprocess_start = time.perf_counter()
    inputs = processor(text=prompt, images3d=[str(source_path)], anatomy_region='chest',
                       return_tensors='pt').to(args.device)
    pixels = inputs['pixel_values']
    if pixels.ndim != 5 or tuple(pixels.shape[-3:]) != (192, 192, 192):
        raise ValueError('Unexpected native 3D preprocessing shape')
    if not torch.isfinite(pixels).all().item() or pixels.min().item() < -1.001 or pixels.max().item() > 1.001:
        raise ValueError('Nonfinite or incorrectly normalized model input')
    prefix_tokens = int(inputs['input_ids'].shape[-1])
    processed = {
        'pixel_values_shape': list(pixels.shape), 'pixel_min': pixels.min().item(),
        'pixel_max': pixels.max().item(), 'image_grid_thw': inputs['image_grid_thw'].tolist(),
        'prompt_tokens': prefix_tokens, 'anatomy_region': 'chest',
        'normalization': 'Publisher CT HU [-1000,1000]/1000 -> [-1,1]',
        'spatial_preprocessing': 'Publisher anatomy-aware LPS orientation, 2mm resampling, 192-cube crop',
    }
    preprocess_seconds = time.perf_counter() - preprocess_start
    torch.cuda.reset_peak_memory_stats(args.device)
    infer_start = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                   do_sample=False, use_cache=True)
    torch.cuda.synchronize(args.device)
    infer_seconds = time.perf_counter() - infer_start
    new_tokens = generated[:, prefix_tokens:]
    answer = processor.batch_decode(new_tokens, skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)[0]
    if new_tokens.shape[-1] < 1 or not torch.isfinite(new_tokens).all().item():
        raise ValueError('No valid generated token sequence')
    unchanged = all(p._version == versions[name] for name, p in model.named_parameters())
    if not unchanged or any(p.grad is not None for p in model.parameters()):
        raise ValueError('Frozen inference altered parameters or accumulated gradients')
    
    verify_snapshot()
    if sha256(source_path) != source_hash:
        raise ValueError('Input source changed during inference')
    report = {
        'status': 'passed_frozen_inference', 'created_utc': datetime.now(UTC).isoformat(),
        'repo': snapshot['repo'], 'revision': REVISION, 'license': snapshot['license'],
        'model_path': str(MODEL_DIR.relative_to(ROOT)), 'model_class': type(model).__name__,
        'processor_class': type(processor).__name__, 'parameter_count': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': 0, 'optimizer_steps': 0,
        'checkpoint_architecture_load': loading, 'checkpoint_source_hashes_verified': True,
        'checkpoint_files_unchanged': True, 'in_memory_parameter_versions_unchanged': unchanged,
        'model_evaluation_mode': True, 'parameter_gradients_absent': True,
        'source': source, 'processed_input': processed, 'prompt': args.prompt,
        'raw_answer': answer, 'generated_token_ids': new_tokens.cpu().tolist(),
        'generated_tokens': int(new_tokens.shape[-1]), 'max_new_tokens': args.max_new_tokens,
        'greedy_decoding': True, 'thinking_disabled': True,
        'load_seconds': load_seconds, 'preprocess_seconds': preprocess_seconds,
        'generation_seconds': infer_seconds,
        'gpu': torch.cuda.get_device_name(torch.device(args.device)),
        'peak_allocated_gpu_bytes': torch.cuda.max_memory_allocated(args.device),
        'environment': {name: importlib.metadata.version(name) for name in (
            'torch', 'transformers', 'tokenizers', 'dynamic-network-architectures', 'timm', 'monai', 'nibabel')},
        'script_sha256': sha256(Path(__file__)),
        'clinical_validation': False, 'accuracy_evaluated': False,
        'limitations': ['One-volume engineering execution check; generated findings are unvalidated.',
                       'The model was trained on CT-RATE; this CT-RATE input is not independent external validation.',
                       'No disease-progression, early-COPD detection or treatment-benefit claim.'],
    }
    save(args.output, report)
    print(json.dumps({key: report[key] for key in ('status', 'raw_answer', 'generated_tokens',
                                                  'trainable_parameters', 'generation_seconds', 'peak_allocated_gpu_bytes')}), flush=True)


if __name__ == '__main__':
    main()
