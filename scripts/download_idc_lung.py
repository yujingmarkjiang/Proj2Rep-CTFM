#!/usr/bin/env python3
"""Reproducible public IDC lung CT acquisition; images only, no inferred labels."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from idc_index import IDCClient

ROOT = Path(__file__).resolve().parents[1]


def select(client, cohort, patients):
    index = client.index
    ct = index[(index.collection_id == cohort) & (index.Modality == 'CT')
               & index.analysis_result_id.isna()].copy()
    if cohort == 'rider_lung_ct':
        
        
        return ct.sort_values(['PatientID', 'StudyInstanceUID', 'SeriesInstanceUID'])
    if cohort != 'nlst':
        raise ValueError(cohort)
    ct = ct[ct.instanceCount >= 40].copy()
    eligible = ct.groupby('PatientID').StudyInstanceUID.nunique()
    selected_patients = sorted(eligible[eligible >= 2].index)[:patients]
    ct = ct[ct.PatientID.isin(selected_patients)]
    
    
    ct = ct.sort_values(['PatientID', 'StudyInstanceUID', 'instanceCount',
                        'SeriesInstanceUID'], ascending=[True, True, False, True])
    return ct.drop_duplicates(['PatientID', 'StudyInstanceUID'])


def verify(selected, output, cohort):
    import pydicom
    errors = []
    records = []
    for _, row in selected.iterrows():
        directory = output / cohort / row.PatientID / row.StudyInstanceUID / ('CT_' + row.SeriesInstanceUID)
        files = sorted(p for p in directory.rglob('*') if p.is_file()) if directory.exists() else []
        total_bytes = sum(p.stat().st_size for p in files)
        if len(files) != int(row.instanceCount):
            errors.append(f'{row.SeriesInstanceUID}: expected {row.instanceCount} instances, got {len(files)}')
        expected_bytes = round(float(row.series_size_MB) * 1_000_000)
        if total_bytes != expected_bytes:
            errors.append(f'{row.SeriesInstanceUID}: expected {expected_bytes} bytes, got {total_bytes}')
        header = {}
        if files:
            try:
                ds = pydicom.dcmread(files[0], stop_before_pixels=True)
                if str(ds.SeriesInstanceUID) != row.SeriesInstanceUID:
                    errors.append(f'{row.SeriesInstanceUID}: DICOM series UID mismatch')
                for key in ['SliceThickness', 'ConvolutionKernel', 'ImageType', 'Rows', 'Columns',
                            'PixelSpacing', 'ImageOrientationPatient', 'TransferSyntaxUID']:
                    value = getattr(ds.file_meta if key == 'TransferSyntaxUID' else ds, key, None)
                    header[key] = str(value) if value is not None else None
            except Exception as exc:
                errors.append(f'{row.SeriesInstanceUID}: header read failed: {exc}')
        records.append({'PatientID': row.PatientID, 'StudyInstanceUID': row.StudyInstanceUID,
                        'SeriesInstanceUID': row.SeriesInstanceUID, 'files': len(files),
                        'bytes': total_bytes, 'sample_header': header})
    return {'verified_at_utc': datetime.now(timezone.utc).isoformat(),
            'collection_id': cohort, 'patients': int(selected.PatientID.nunique()),
            'studies': int(selected.StudyInstanceUID.nunique()), 'series': len(selected),
            'files': sum(x['files'] for x in records),
            'bytes': sum(x['bytes'] for x in records),
            'checks': ['all series instance counts', 'all series byte totals against IDC index',
                       'one DICOM header and series UID per series'],
            'limitations': ['No per-voxel pixel audit or clinical-label adjudication.',
                           'Local hashes do not constitute independent remote checksum validation.'],
            'errors': errors, 'series_records': records}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cohort', choices=['rider_lung_ct', 'nlst'], required=True)
    p.add_argument('--patients', type=int, default=50)
    p.add_argument('--max-gib', type=float, default=70)
    p.add_argument('--download', action='store_true')
    p.add_argument('--verify-only', action='store_true')
    args = p.parse_args()
    manifests = ROOT / 'data/manifests'
    manifests.mkdir(parents=True, exist_ok=True)
    output = ROOT / 'data/raw/public'
    client = IDCClient()
    selection = select(client, args.cohort, args.patients)
    if selection.empty:
        raise RuntimeError('Empty cohort; no download attempted')
    manifest = manifests / f'{args.cohort}_selection.csv'
    serialized = selection.to_csv(index=False)
    if manifest.exists() and manifest.read_text() != serialized:
        raise RuntimeError(f'Refusing to change existing selection: {manifest}')
    manifest.write_text(serialized)
    info = {'collection_id': args.cohort,
            'idc_index': importlib.metadata.version('idc-index'),
            'idc_index_data': importlib.metadata.version('idc-index-data'),
            'selection_sha256': hashlib.sha256(serialized.encode()).hexdigest(),
            'patients': int(selection.PatientID.nunique()),
            'studies': int(selection.StudyInstanceUID.nunique()),
            'series': len(selection), 'instances': int(selection.instanceCount.sum()),
            'expected_bytes': round(selection.series_size_MB.sum() * 1_000_000),
            'licenses': sorted(selection.license_short_name.dropna().unique().tolist()),
            'source_dois': sorted(selection.source_DOI.dropna().unique().tolist()),
            'purpose': 'Technical development only; not treatment effect or early disease labels',
            'selection_rule': 'All native RIDER CT series' if args.cohort == 'rider_lung_ct' else
                f'First {args.patients} lexicographically sorted participants with >=2 CT studies; '
                '>=40 instances per series; highest instance count per study, UID breaks ties'}
    if info['expected_bytes'] > args.max_gib * 1024**3:
        raise RuntimeError(f'Cohort exceeds --max-gib: {info["expected_bytes"]}')
    (manifests / f'{args.cohort}_provenance.json').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps(info, indent=2), flush=True)
    if args.download:
        client.download_from_selection(downloadDir=str(output),
            seriesInstanceUID=selection.SeriesInstanceUID.tolist(),
            analysis_results='exclude', quiet=True, show_progress_bar=False,
            use_s5cmd_sync=True)
    if args.download or args.verify_only:
        report = verify(selection, output, args.cohort)
        path = manifests / f'{args.cohort}_verification.json'
        path.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({k:v for k,v in report.items() if k != 'series_records'}, indent=2), flush=True)
        if report['errors']:
            raise RuntimeError(f'Download verification failed; see {path}')


if __name__ == '__main__':
    main()
