#!/usr/bin/env python3
'Create a small, traceable text-only CT report presence-QA adaptation set.'
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/raw/public/radgenome_text/dataset'
REVISION = '9f7043ea46a5bfa1adc5f209be017fd085527b28'
NEGATION = re.compile(r'\b(no|not|without|absent|negative|neither|unremarkable)\b', re.I)


def normal(text):
    return ' '.join(re.findall(r'[a-z0-9]+', str(text).lower()))


def key(text):
    return hashlib.sha256(str(text).encode()).hexdigest()


def candidates(source_split):
    prefix = 'train' if source_split == 'train' else 'validation'
    reports_name = f'{prefix}_region_report.csv'
    answers_name = f'{prefix}_vqa_presence.csv'
    reports = pd.read_csv(BASE / 'radgenome_files' / reports_name).fillna('')
    reports['source_report_row'] = reports.index
    reports = reports[reports.Anatomy.str.startswith('lung')].copy()
    duplicated = reports.duplicated(['Volumename', 'Anatomy'], keep=False)
    
    reports = reports[~duplicated]
    mapping = {(r.Volumename, r.Anatomy): (r.Sentence, int(r.source_report_row))
               for r in reports.itertuples(index=False)}
    answers = pd.read_csv(BASE / 'radgenome_files' / answers_name).fillna('')
    template = json.loads((BASE / 'qa_templates/presence_template.json').read_text())['presence'][0]
    results = []
    removed = Counter()
    for source_answer_row, row in answers.iterrows():
        if not str(row.Anatomy).startswith('lung'):
            removed['non_lung_region'] += 1
            continue
        pair = mapping.get((row.Volumename, row.Anatomy))
        if pair is None:
            removed['missing_or_ambiguous_report'] += 1
            continue
        context, report_row = pair
        answer = row.Presence
        finding = row.Finding
        mention = normal(finding)
        if answer not in ('Yes.', 'No.') or not mention or not 1 <= len(mention.split()) <= 14:
            removed['invalid_or_complex_finding'] += 1
            continue
        if ',' in finding or ';' in finding or len(context) > 1800 or len(context) < 20:
            removed['complex_list_or_context_length'] += 1
            continue
        sentences = re.split(r'(?<=[.!?])\s+', context)
        matching = [s for s in sentences if re.search(r'(?<![a-z0-9])' + re.escape(mention) +
                    r'(?![a-z0-9])', normal(s))]
        if not matching:
            removed['no_literal_evidence'] += 1
            continue
        negated = [bool(NEGATION.search(s)) for s in matching]
        if (answer == 'No.' and not all(negated)) or (answer == 'Yes.' and any(negated)):
            removed['negation_conflict_or_ambiguity'] += 1
            continue
        if re.search(r'\b(possible|possibly|suspected|suspicious|cannot|could|may|might|versus|questionable)\b',
                     ' '.join(matching), re.I):
            removed['uncertain_evidence'] += 1
            continue
        match = re.match(r'^(train|valid)_(\d+)_', row.Volumename)
        if not match:
            removed['unrecognized_patient_id'] += 1
            continue
        patient = match.group(1) + '_' + match.group(2)
        region = str(row.Anatomy).split('/')[-1]
        question = template.format(abnormality=finding, region=region)
        record = {'context': context, 'question': question, 'answer': answer,
                  'patient_id': patient, 'task': 'report_grounded_presence_qa',
                  'source_dataset': 'RadGenome/RadGenome-ChestCT', 'source_revision': REVISION,
                  'source_split': source_split, 'source_volume': row.Volumename,
                  'source_anatomy': row.Anatomy, 'source_finding': finding,
                  'source_report_file': reports_name, 'source_report_row': report_row,
                  'source_answer_file': answers_name, 'source_answer_row': int(source_answer_row),
                  'source_question_template_file': 'dataset/qa_templates/presence_template.json',
                  'source_question_template_index': 0, 'evidence_sentences': matching,
                  'supervision': 'provider_presence_label_with_automated_literal_and_negation_filter'}
        record['_rank'] = key('lungct-pilot-20261114|' + patient + '|' + question + '|' + context)
        results.append(record)
    return results, dict(removed)


def choose(records, n, used_patients, used_qa, used_contexts):
    chosen = []
    counts = Counter()
    for row in sorted(records, key=lambda x: x['_rank']):
        answer = row['answer']
        qa_key = key(normal(row['context']) + '|' + normal(row['question']) + '|' + answer)
        context_key = key(normal(row['context']))
        if (counts[answer] >= n // 2 or row['patient_id'] in used_patients or
                qa_key in used_qa or context_key in used_contexts):
            continue
        chosen.append({k:v for k,v in row.items() if k != '_rank'})
        used_patients.add(row['patient_id'])
        used_qa.add(qa_key)
        used_contexts.add(context_key)
        counts[answer] += 1
        if len(chosen) == n:
            break
    if len(chosen) != n:
        raise RuntimeError(f'Insufficient eligible examples: {len(chosen)} of {n}; {counts}')
    return sorted(chosen, key=lambda x: key(x['patient_id']))


def main():
    train, train_removed = candidates('train')
    valid, valid_removed = candidates('validation')
    val_candidates = [r for r in valid if int(key(r['patient_id'])[:8], 16) % 2 == 0]
    test_candidates = [r for r in valid if int(key(r['patient_id'])[:8], 16) % 2 == 1]
    used_patients, used_qa, used_contexts = set(), set(), set()
    
    
    partitions = {'validation': choose(val_candidates, 128, used_patients, used_qa, used_contexts),
                  'test': choose(test_candidates, 128, used_patients, used_qa, used_contexts),
                  'train': choose(train, 2000, used_patients, used_qa, used_contexts)}
    output = ROOT / 'data/processed/llm_pilot'
    output.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split, rows in partitions.items():
        destination = output / (split + '.jsonl')
        destination.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
        lengths = sorted(len(r['context']) for r in rows)
        stats[split] = {'examples': len(rows), 'unique_patients': len({r['patient_id'] for r in rows}),
                        'answers': dict(Counter(r['answer'] for r in rows)),
                        'context_characters': {'min': min(lengths), 'median': lengths[len(lengths)//2],
                                               'max': max(lengths)},
                        'sha256': hashlib.sha256(destination.read_bytes()).hexdigest()}
    assert sum(s['examples'] for s in stats.values()) == len(used_patients)
    manifest = {'source_repo': 'RadGenome/RadGenome-ChestCT', 'source_revision': REVISION,
                'task': 'Text-only evidence-grounded presence QA using provider CSV answers and question template',
                'source_training_candidates': len(train), 'source_validation_candidates': len(valid),
                'excluded_training': train_removed, 'excluded_validation': valid_removed,
                'split_policy': 'Official training used only for train; official validation split by SHA256 '
                                'patient ID parity into validation/test; one example per patient; balanced Yes./No.; '
                                'no exact normalized context or QA repeats across any selected split.',
                'verification': {'patient_overlap': 0, 'exact_normalized_context_overlap': 0,
                                 'exact_normalized_qa_overlap': 0, 'answer_origin': 'original Presence field'},
                'label_quality': 'Training annotations primarily automated/weak. Provider states official '
                                 'validation reports and VQA manually verified; not independently audited here. '
                                 'Literal mention/negation filtering is heuristic, not expert entailment adjudication.',
                'license': 'CC BY4.0 tag plus README additional academic/research-only and no-redistribution '
                           'conditions; local research use only; review provider permissions before release.',
                'limits': ['No images consumed; this is not an image-based diagnosis model.',
                           'No early disease, treatment-response or treatment-benefit targets.',
                           'Balanced convenience sample is not clinical prevalence.',
                           'The known-template task can have high pretrained baseline performance.',
                           'Negation heuristics can miss subtle contradictions or scope errors.'],
                'splits': stats}
    (ROOT / 'metadata/dataset_llm_pilot.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
