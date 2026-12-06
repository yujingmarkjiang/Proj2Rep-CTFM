#!/usr/bin/env python3
"""Acquire the official public NLST clinical release and subset it by pilot IDs."""
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://www.cancerimagingarchive.net/wp-content/uploads/package-nlst-780.2021-05-28.zip'


def extract(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        bad = bundle.testzip()
        if bad:
            raise RuntimeError(f'Failed ZIP CRC: {bad}')
        for member in bundle.infolist():
            if not (destination / member.filename).resolve().is_relative_to(destination.resolve()):
                raise RuntimeError(f'Unsafe ZIP member: {member.filename}')
        bundle.extractall(destination)


def main():
    destination = ROOT / 'data/raw/public/nlst_clinical'
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / URL.rsplit('/', 1)[-1]
    if not archive.exists():
        response = requests.get(URL, timeout=90)
        response.raise_for_status()
        partial = archive.with_suffix('.zip.part')
        partial.write_bytes(response.content)
        extract(partial, destination)
        partial.replace(archive)
    else:
        extract(archive, destination)
    extract(destination / 'nlst_780/nlst780.idc.delivery.052821.zip',
            destination / 'nlst_780/extracted')
    tables = destination / 'nlst_780/extracted'
    for compressed in tables.glob('*.csv.zip'):
        extract(compressed, tables)
    provenance = {'source_url': URL, 'license': 'CC BY 4.0 per TCIA NLST collection page',
                  'retrieved_at_utc': datetime.now(timezone.utc).isoformat(),
                  'bytes': archive.stat().st_size,
                  'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                  'note': 'Publicly distributable subset; not full CDAS clinical dataset.',
                  'archive_crc_verified': True}
    (ROOT / 'data/manifests/nlst_clinical_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    selection_path = ROOT / 'data/manifests/nlst_selection.csv'
    if not selection_path.exists():
        print('Clinical tables downloaded; imaging selection absent, so no pilot subsets generated.')
        return
    ids = set(pd.read_csv(selection_path, dtype={'PatientID': str}).PatientID)
    summary = {}
    for path in sorted(tables.glob('*.csv')):
        table = pd.read_csv(path, dtype={'pid': str}, low_memory=False)
        if 'pid' not in table:
            raise RuntimeError(f'Expected patient key absent: {path}')
        subset = table[table.pid.isin(ids)]
        subset.to_csv(ROOT / 'metadata' / ('dataset_nlst_pilot_' + path.name), index=False)
        summary[path.name] = {'total_rows': len(table), 'pilot_rows': len(subset),
                              'pilot_patients': int(subset.pid.nunique()),
                              'id_field': 'pid', 'columns': table.columns.tolist()}
    (ROOT / 'metadata/dataset_nlst_clinical_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
