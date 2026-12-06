#!/usr/bin/env python3
"""Fetch two size-bounded, corrected CT-RATE training scans for engineering."""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import nibabel as nib
import numpy as np
from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_download, hf_hub_url
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
REPO = 'ibrahimhamamci/CT-RATE'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-mib', type=int, default=256)
    parser.add_argument('--candidates', type=int, default=30)
    args = parser.parse_args()
    api = HfApi()  
    revision = api.dataset_info(REPO, expand=['sha']).sha
    out = ROOT / 'data/raw/public/ct_rate_partial'
    records_path = ROOT / 'data/manifests/ct_rate_partial.json'
    if records_path.exists():
        old = json.loads(records_path.read_text())
        for record in old['records']:
            if digest(ROOT / record['local_path']) != record['provider_sha256']:
                raise ValueError('Existing sample changed; repair before reusing it')
        print(json.dumps({'status': 'already_downloaded_verified', 'manifest': str(records_path)}))
        return
    
    auxiliary_names = ['dataset/data_correction_note.md', 'dataset/metadata/no_chest_train.txt']
    auxiliary = []
    for name in auxiliary_names:
        path = Path(hf_hub_download(REPO, name, repo_type='dataset', revision=revision, local_dir=out))
        auxiliary.append({'path': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size, 'sha256': digest(path)})
    excluded = (out / auxiliary_names[-1]).read_text()
    rows = [json.loads(line) for line in (ROOT / 'data/processed/llm_pilot/train.jsonl').read_text().splitlines()]
    rows = [r for r in rows if r['source_volume'] not in excluded][:args.candidates]

    def inspect(row):
        volume = row['source_volume']
        parts = volume.removesuffix('.nii.gz').split('_')
        if len(parts) != 4 or parts[0] != 'train':
            raise ValueError('Only official training scans are eligible')
        path = f'dataset/train_fixed/train_{parts[1]}/train_{parts[1]}_{parts[2]}/{volume}'
        metadata = get_hf_file_metadata(hf_hub_url(REPO, path, repo_type='dataset', revision=revision))
        if metadata.size is None or metadata.etag is None or len(metadata.etag) != 64:
            raise ValueError('Missing provider LFS SHA-256 or byte size')
        return row, path, metadata.size, metadata.etag

    with ThreadPoolExecutor(max_workers=4) as pool:
        candidates = list(pool.map(inspect, rows))
    chosen = []
    
    for answer in ['Yes.', 'No.']:
        eligible = [r for r in candidates if r[0]['answer'] == answer]
        if not eligible:
            raise ValueError('Need both answer categories in candidate pool')
        chosen.append(min(eligible, key=lambda r: (r[2], r[1])))
    expected = sum(x[2] for x in chosen) + sum(x['bytes'] for x in auxiliary)
    if expected > args.max_mib * 1024**2:
        raise ValueError(f'Two eligible scans exceed cap: {expected} bytes; no CT downloaded')
    print(json.dumps({'event': 'selection', 'expected_bytes': expected, 'max_mib': args.max_mib,
                      'volumes': [x[0]['source_volume'] for x in chosen]}), flush=True)
    cache = ROOT / 'data/processed/ct_rate_partial'
    cache.mkdir(parents=True, exist_ok=True)
    records = []
    for row, remote, size, expected_sha in chosen:
        path = Path(hf_hub_download(REPO, remote, repo_type='dataset', revision=revision, local_dir=out))
        if path.stat().st_size != size or digest(path) != expected_sha:
            raise ValueError('Downloaded CT does not match provider content identifier')
        image = nib.load(path)
        if len(image.shape) != 3 or min(image.shape) < 16:
            raise ValueError('Unexpected CT dimensions')
        if not np.isfinite(image.affine).all() or (np.asarray(image.header.get_zooms()) <= 0).any():
            raise ValueError('Invalid CT geometry')
        hu = image.get_fdata(dtype=np.float32)
        if not np.isfinite(hu).all() or hu.min() > -500 or hu.max() < 100:
            raise ValueError('Invalid or implausible corrected CT intensities')
        
        source = nib.orientations.io_orientation(image.affine)
        target = nib.orientations.axcodes2ornt(('S', 'P', 'L'))
        oriented = nib.orientations.apply_orientation(hu, nib.orientations.ornt_transform(source, target))
        coordinates = np.meshgrid(*[np.linspace(0, n - 1, 64, dtype=np.float32) for n in oriented.shape], indexing='ij')
        sampled = map_coordinates(oriented, np.stack(coordinates), order=1, mode='nearest', prefilter=False)
        scaled = np.clip((sampled + 1024) / 3072, 0, 1).astype(np.float32)
        cache_path = cache / (row['source_volume'].removesuffix('.nii.gz') + '.npy')
        np.save(cache_path, scaled)
        records.append({k: row[k] for k in ['patient_id', 'source_volume', 'question', 'answer',
                                          'source_report_row', 'source_answer_row', 'source_anatomy', 'source_finding']})
        records[-1].update(local_path=str(path.relative_to(ROOT)), remote_path=remote, bytes=size,
                           provider_sha256=expected_sha, nifti_shape=list(image.shape),
                           original_axis_codes=list(nib.aff2axcodes(image.affine)),
                           voxel_spacing_mm=list(map(float, image.header.get_zooms())),
                           hu_min=float(hu.min()), hu_max=float(hu.max()),
                           scaled_cache=str(cache_path.relative_to(ROOT)), scaled_cache_sha256=digest(cache_path))
        print(json.dumps({'event': 'volume_verified', 'volume': row['source_volume'], 'bytes': size}), flush=True)
    report = {'status': 'downloaded_verified_partial_engineering_sample', 'created_utc': datetime.now(UTC).isoformat(),
              'repo_id': REPO, 'revision': revision, 'api_gated': 'auto', 'authenticated_access': True,
              'version': 'corrected_v2_train_fixed', 'total_raw_bytes': expected, 'max_total_bytes': args.max_mib * 1024**2,
              'official_split': 'train', 'records': records, 'auxiliary_files': auxiliary,
              'selection': 'Smallest Yes/No weak-report-label examples among first eligible training candidates',
              'selection_candidate_count': len(candidates), 'encoder': 'frozen CT-FM',
              'clinical_use': False, 'independent_evaluation': False,
              'limitations': ['Two training cases support engineering execution only.',
                              'Weak report-derived labels; no independent clinical annotation.',
                              '64-cube whole-volume interpolation can erase small lesions.',
                              'Public pretraining overlap is possible.']}
    records_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'raw_bytes': expected, 'manifest': str(records_path)}), flush=True)


if __name__ == '__main__':
    main()
