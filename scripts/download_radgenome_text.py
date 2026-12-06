#!/usr/bin/env python3
"""Download official public RadGenome text annotations for local research only.

This does not fetch CT-RATE images or circumvent gates. Dataset-card additional
research-only/no-redistribution conditions are preserved alongside the files.
"""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
REPO = 'RadGenome/RadGenome-ChestCT'
REVISION = '9f7043ea46a5bfa1adc5f209be017fd085527b28'


def acquire(filename):
    destination = ROOT / 'data/raw/public/radgenome_text' / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{filename}'
    if not destination.exists():
        partial = destination.with_suffix(destination.suffix + '.part')
        with requests.get(url, timeout=120, stream=True) as response:
            response.raise_for_status()
            with partial.open('wb') as out:
                for chunk in response.iter_content(1024 * 1024):
                    out.write(chunk)
        partial.replace(destination)
    info = {'filename': filename, 'source_url': url, 'bytes': destination.stat().st_size,
            'sha256': hashlib.sha256(destination.read_bytes()).hexdigest()}
    if filename.endswith('.csv'):
        frame = pd.read_csv(destination, low_memory=False)
        info['rows'] = len(frame)
        info['columns'] = frame.columns.tolist()
        info['sample'] = frame.head(2).fillna('').to_dict('records')
    return info


def main():
    metadata = requests.get(f'https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}', timeout=60)
    metadata.raise_for_status()
    data = metadata.json()
    if data.get('gated'):
        raise RuntimeError('Dataset now gated; obtain authorized access before download')
    names = ['README.md', 'dataset/qa_templates/presence_template.json'] + [x['rfilename'] for x in data['siblings']
                            if x['rfilename'].startswith('dataset/radgenome_files/')
                            and x['rfilename'].endswith('.csv')]
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(acquire, names))
    total = sum(x['bytes'] for x in files)
    if total > 2 * 1024**3:
        raise RuntimeError('Unexpected text corpus size exceeds 2 GiB')
    report = {'repo': REPO, 'revision': REVISION,
              'retrieved_at_utc': datetime.now(timezone.utc).isoformat(),
              'api_gated': data.get('gated'),
              'license_tag': data.get('cardData', {}).get('license'),
              'additional_terms': 'Dataset README restricts to academic/research/education, '
                                  'prohibits commercial exploitation without permission and dataset redistribution.',
              'supervision': 'Provider-generated region reports and VQA; training labels primarily automated; '
                             'provider states validation reports and VQA manually verified.',
              'clinical_limit': 'Text-only adaptation corpus; not treatment or diagnostic validation.',
              'total_bytes': total, 'files': files}
    (ROOT / 'data/manifests/radgenome_text_provenance.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'files'}, indent=2))
    for record in files:
        print(record['filename'], record.get('rows', ''), record.get('columns', []), record['bytes'])


if __name__ == '__main__':
    main()
