#!/usr/bin/env python3
"""Verify pinned public source hashes, pilot schema and every answer/report trace."""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/raw/public/radgenome_text'
REPO = 'RadGenome/RadGenome-ChestCT'
REVISION = '9f7043ea46a5bfa1adc5f209be017fd085527b28'


def normalized(value):
    return ' '.join(re.findall('[a-z0-9]+', value.lower()))


def main():
    entries = {}
    for folder in ['', '/dataset/radgenome_files', '/dataset/qa_templates']:
        url = f'https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}{folder}'
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        for entry in response.json():
            if entry['type'] == 'file':
                entries[entry['path']] = entry
    verified = []
    for path in sorted(p for p in SOURCE.rglob('*') if p.is_file()):
        name = str(path.relative_to(SOURCE))
        entry = entries[name]
        contents = path.read_bytes()
        assert len(contents) == entry['size'], name
        sha = hashlib.sha256(contents).hexdigest()
        if entry.get('lfs'):
            assert sha == entry['lfs']['oid'], name
            method = 'provider LFS SHA-256 and byte count'
        else:
            git = hashlib.sha1(b'blob ' + str(len(contents)).encode() + b'\0' + contents).hexdigest()
            assert git == entry['oid'], name
            method = 'provider Git blob identifier and byte count; local SHA-256 also retained'
        info = {'filename': name, 'bytes': len(contents), 'sha256': sha,
                'provider_integrity_method': method}
        if name.endswith('.csv'):
            table = pd.read_csv(path, low_memory=False)
            info.update(rows=len(table), columns=table.columns.tolist())
        verified.append(info)
    
    provenance_path = ROOT / 'data/manifests/radgenome_text_provenance.json'
    provenance = json.loads(provenance_path.read_text())
    provenance['files'] = verified
    provenance['total_bytes'] = sum(x['bytes'] for x in verified)
    provenance['provider_integrity_verified'] = True
    provenance_path.write_text(json.dumps(provenance, indent=2) + '\n')

    tables = SOURCE / 'dataset/radgenome_files'
    originals = {}
    for split in ['train', 'validation']:
        originals[(split, 'report')] = pd.read_csv(tables / f'{split}_region_report.csv').fillna('')
        originals[(split, 'answer')] = pd.read_csv(tables / f'{split}_vqa_presence.csv').fillna('')
    template = json.loads((SOURCE / 'dataset/qa_templates/presence_template.json').read_text())['presence'][0]
    manifest = json.loads((ROOT / 'metadata/dataset_llm_pilot.json').read_text())
    patients, contexts, qas = set(), set(), set()
    partitions = {}
    for split, expected in [('train', 2000), ('validation', 128), ('test', 128)]:
        path = ROOT / f'data/processed/llm_pilot/{split}.jsonl'
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert sha == manifest['splits'][split]['sha256'], split
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == expected
        for row in rows:
            assert all(isinstance(row[k], str) and row[k] for k in ['context', 'question', 'answer', 'patient_id'])
            assert row['answer'] in ['Yes.', 'No.']
            source_split = row['source_split']
            assert source_split == ('train' if split == 'train' else 'validation')
            report = originals[(source_split, 'report')].iloc[row['source_report_row']]
            answer = originals[(source_split, 'answer')].iloc[row['source_answer_row']]
            assert row['context'] == report.Sentence
            assert row['answer'] == answer.Presence
            assert row['source_volume'] == report.Volumename == answer.Volumename
            assert row['source_anatomy'] == report.Anatomy == answer.Anatomy
            assert row['source_finding'] == answer.Finding
            assert row['question'] == template.format(abnormality=answer.Finding,
                                                       region=answer.Anatomy.split('/')[-1])
            patient = row['patient_id']
            assert patient not in patients
            patients.add(patient)
            context = normalized(row['context'])
            qa = (context, normalized(row['question']), row['answer'])
            assert context not in contexts and qa not in qas
            contexts.add(context)
            qas.add(qa)
        partitions[split] = {'examples': len(rows), 'unique_patients': len(rows),
                              'source_trace_checks_passed': len(rows), 'sha256': sha}
    report = {'verified_at_utc': datetime.now(timezone.utc).isoformat(),
              'source_files': len(verified), 'source_bytes': provenance['total_bytes'],
              'source_integrity': 'All source files compared with pinned provider Git/LFS identifiers and byte sizes',
              'pilot': partitions, 'all_pilot_records_verified_against_original_rows': len(patients),
              'patient_overlap': 0, 'normalized_context_overlap': 0,
              'normalized_qa_overlap': 0, 'errors': [],
              'limits': 'Integrity/schema/source trace verified; clinical correctness and complete entailment not adjudicated.'}
    (ROOT / 'metadata/dataset_text_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
