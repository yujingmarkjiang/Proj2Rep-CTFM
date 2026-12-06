#!/usr/bin/env python3
'Recheck downloaded artifacts without replacing expected manifests or raw files.'
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    partial = path.with_suffix(path.suffix + '.tmp')
    partial.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    partial.replace(path)


def locked_path(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Manifest path escapes project root')
    return path


def dicom_record(entry):
    import numpy as np
    import pydicom

    expected_sha, relative = entry
    path = locked_path(relative)
    record = {'path': relative, 'errors': [], 'geometry_warnings': []}
    try:
        data = path.read_bytes()
        record['bytes'] = len(data)
        if hashlib.sha256(data).hexdigest() != expected_sha:
            record['errors'].append('Recorded SHA-256 mismatch')
        ds = pydicom.dcmread(io.BytesIO(data))
        cohort, patient, study, series = path.parts[-5:-1]
        expected_series = series.removeprefix('CT_')
        for field, expected in [('PatientID', patient), ('StudyInstanceUID', study),
                                ('SeriesInstanceUID', expected_series), ('Modality', 'CT')]:
            if str(getattr(ds, field, '')) != expected:
                record['errors'].append(f'{field} differs from manifest path')
        if not str(getattr(ds, 'SOPInstanceUID', '')):
            record['errors'].append('Missing SOPInstanceUID')
        record.update(series_uid=expected_series, sop_uid=str(getattr(ds, 'SOPInstanceUID', '')),
                      patient=patient, transfer_syntax=str(ds.file_meta.TransferSyntaxUID))
        pixels = ds.pixel_array
        shape = ((int(ds.NumberOfFrames),) if int(getattr(ds, 'NumberOfFrames', 1)) > 1 else ())
        shape += (int(ds.Rows), int(ds.Columns))
        if pixels.shape != shape:
            record['errors'].append(f'Pixel shape {pixels.shape} differs from header {shape}')
        if not np.issubdtype(pixels.dtype, np.integer) and not np.isfinite(pixels).all():
            record['errors'].append('Nonfinite decoded pixels')
        slope = float(getattr(ds, 'RescaleSlope', 1))
        intercept = float(getattr(ds, 'RescaleIntercept', 0))
        hu_extrema = [float(pixels.min()) * slope + intercept,
                      float(pixels.max()) * slope + intercept]
        if not np.isfinite([slope, intercept, *hu_extrema]).all() or slope == 0:
            record['errors'].append('Invalid rescale slope/intercept or nonfinite HU extrema')
        record.update(voxels=int(pixels.size), shape=list(pixels.shape), dtype=str(pixels.dtype),
                      hu_min=min(hu_extrema), hu_max=max(hu_extrema))
        for field, count in [('PixelSpacing', 2), ('ImageOrientationPatient', 6),
                             ('ImagePositionPatient', 3)]:
            value = getattr(ds, field, None)
            if value is None:
                record['geometry_warnings'].append(f'Missing {field}')
            else:
                value = np.asarray(value, dtype=float)
                if value.shape != (count,) or not np.isfinite(value).all():
                    record['errors'].append(f'Invalid {field}')
                elif field == 'PixelSpacing' and (value <= 0).any():
                    record['errors'].append('Nonpositive pixel spacing')
                elif field == 'ImageOrientationPatient':
                    if (abs(float(np.dot(value[:3], value[3:]))) > 1e-3 or
                            not np.allclose([np.linalg.norm(value[:3]), np.linalg.norm(value[3:])], 1, atol=1e-3)):
                        record['geometry_warnings'].append('Nonorthonormal orientation')
    except Exception as exc:
        record['errors'].append(f'{type(exc).__name__}: {exc}')
    return record


def audit_dicom(cohort, workers, out):
    import pandas as pd

    manifest = ROOT / f'data/manifests/{cohort}_files.sha256'
    entries = [tuple(line.rstrip('\n').split('  ', 1)) for line in manifest.read_text().splitlines()]
    expected_paths = {relative for _, relative in entries}
    actual_paths = {str(p.relative_to(ROOT)) for p in (ROOT / 'data/raw/public' / cohort).rglob('*') if p.is_file()}
    errors = []
    missing = sorted(expected_paths - actual_paths)
    extra = sorted(actual_paths - expected_paths)
    if len(entries) != len(expected_paths):
        errors.append('Duplicate paths in expected SHA-256 manifest')
    if missing:
        errors.append(f'{len(missing)} missing DICOM files')
    if extra:
        errors.append(f'{len(extra)} unmanifested files')
    series = collections.defaultdict(lambda: {'files': 0, 'bytes': 0, 'voxels': 0, 'sop_uids': set()})
    checked, voxels, total_bytes = 0, 0, 0
    geometry_warnings = collections.Counter()
    syntax = collections.Counter()
    with (out / f'{cohort}_file_results.jsonl').open('w') as log, ThreadPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(dicom_record, entries):
            log.write(json.dumps(record, allow_nan=False) + '\n')
            checked += 1
            voxels += record.get('voxels', 0)
            total_bytes += record.get('bytes', 0)
            for message in record['errors']:
                errors.append({'path': record['path'], 'error': message})
            geometry_warnings.update(record['geometry_warnings'])
            if 'series_uid' in record:
                item = series[record['series_uid']]
                item['files'] += 1
                item['bytes'] += record['bytes']
                item['voxels'] += record.get('voxels', 0)
                uid = record['sop_uid']
                if uid in item['sop_uids']:
                    errors.append({'path': record['path'], 'error': 'Duplicate SOPInstanceUID within series'})
                item['sop_uids'].add(uid)
                syntax.update([record['transfer_syntax']])
            if checked % 5000 == 0:
                print(json.dumps({'event': 'dicom_progress', 'cohort': cohort, 'checked': checked,
                                  'total': len(entries), 'errors': len(errors), 'utc': stamp()}), flush=True)
    selection_path = ROOT / f'data/manifests/{cohort}_selection.csv'
    selection = pd.read_csv(selection_path, dtype={'PatientID': str})
    for row in selection.itertuples():
        item = series[row.SeriesInstanceUID]
        if item['files'] != int(row.instanceCount):
            errors.append(f'{row.SeriesInstanceUID}: IDC count mismatch')
        if item['bytes'] != round(float(row.series_size_MB) * 1_000_000):
            errors.append(f'{row.SeriesInstanceUID}: IDC byte total mismatch')
    report = dict(status='passed' if not errors else 'failed', checked_files=checked,
                  decoded_voxels=voxels, bytes=total_bytes, expected_manifest_sha256=sha256(manifest),
                  selection_manifest_sha256=sha256(selection_path), series=len(selection),
                  patients=int(selection.PatientID.nunique()), missing_files=missing, extra_files=extra,
                  errors=errors, geometry_warnings=dict(geometry_warnings), transfer_syntaxes=dict(syntax),
                  checks=['Every file SHA-256 against pre-existing immutable manifest',
                          'Every header patient/study/series/modality and SOP identifier',
                          'Every pixel array decoded, header dimensions matched, HU extrema finite',
                          'Every available spatial tag checked for finite geometry',
                          'Every series IDC instance count and total bytes'],
                  limitations=['Recorded local hashes establish unchanged files, not independent provider checksums.',
                               'Scouts and metadata-defined localizers remain retained; geometry warnings do not establish diagnostic suitability.',
                               'No clinical-label correctness or disease-specific segmentation/lesion validation.'])
    save(out / f'{cohort}.json', report)
    return report


def remote_tree(repo, revision, dataset=False, folders=('',)):
    import requests
    entries = {}
    kind = 'datasets' if dataset else 'models'
    for folder in folders:
        url = f'https://huggingface.co/api/{kind}/{repo}/tree/{revision}{folder}'
        while url:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            for entry in response.json():
                if entry['type'] == 'file':
                    entries[entry['path']] = entry
            url = response.links.get('next', {}).get('url')
    return entries


def check_pinned_file(path, expected_bytes, expected_sha, upstream=None):
    contents = path.read_bytes()
    actual = hashlib.sha256(contents).hexdigest()
    errors = []
    if len(contents) != expected_bytes:
        errors.append('Recorded byte count mismatch')
    if actual != expected_sha:
        errors.append('Recorded SHA-256 mismatch')
    upstream_method = None
    if upstream is not None:
        if len(contents) != upstream['size']:
            errors.append('Provider byte count mismatch')
        lfs = upstream.get('lfs')
        if lfs:
            upstream_method = 'provider_pinned_LFS_SHA256'
            if actual != lfs['oid']:
                errors.append('Provider LFS SHA-256 mismatch')
        else:
            upstream_method = 'provider_pinned_Git_blob_SHA1'
            git = hashlib.sha1(b'blob ' + str(len(contents)).encode() + b'\0' + contents).hexdigest()
            if git != upstream['oid']:
                errors.append('Provider Git blob identifier mismatch')
    return dict(path=str(path.relative_to(ROOT)), bytes=len(contents), sha256=actual,
                errors=errors, upstream_integrity=upstream_method)


def audit_reports(out):
    import pandas as pd
    provenance = json.loads((ROOT / 'data/manifests/radgenome_text_provenance.json').read_text())
    provider = remote_tree(provenance['repo'], provenance['revision'], True,
                           ('', '/dataset/radgenome_files', '/dataset/qa_templates'))
    records = []
    for entry in provenance['files']:
        path = ROOT / 'data/raw/public/radgenome_text' / entry['filename']
        record = check_pinned_file(path, entry['bytes'], entry['sha256'], provider[entry['filename']])
        if path.suffix == '.csv':
            table = pd.read_csv(path, low_memory=False)
            record.update(rows=len(table), columns=table.columns.tolist())
            if len(table) != entry['rows'] or table.columns.tolist() != entry['columns']:
                record['errors'].append('Recorded CSV row count/schema mismatch')
        elif path.suffix == '.json':
            json.loads(path.read_text())
        records.append(record)
    report = dict(status='passed' if all(not x['errors'] for x in records) else 'failed',
                  files=records, bytes=sum(x['bytes'] for x in records), revision=provenance['revision'])
    save(out / 'radgenome_text.json', report)
    return report


def audit_clinical(out):
    import pandas as pd
    base = ROOT / 'data/raw/public/nlst_clinical'
    provenance = json.loads((ROOT / 'data/manifests/nlst_clinical_provenance.json').read_text())
    archive = base / provenance['source_url'].rsplit('/', 1)[-1]
    original = check_pinned_file(archive, provenance['bytes'], provenance['sha256'])
    records = []
    for path in sorted(base.rglob('*.zip')):
        extraction = path.parent / 'extracted' if path.name == 'nlst780.idc.delivery.052821.zip' else path.parent
        with zipfile.ZipFile(path) as bundle:
            bad = bundle.testzip()
            errors = [] if bad is None else [f'ZIP CRC failed: {bad}']
            count = 0
            for info in bundle.infolist():
                if info.is_dir():
                    continue
                target = (extraction / info.filename).resolve()
                if not target.is_relative_to(base.resolve()):
                    errors.append('Unsafe archive member path')
                    continue
                payload = bundle.read(info.filename)
                if not target.is_file() or hashlib.sha256(payload).hexdigest() != sha256(target):
                    errors.append(f'Extracted member differs or missing: {info.filename}')
                count += 1
            records.append(dict(path=str(path.relative_to(ROOT)), sha256=sha256(path),
                                archive_members=count, errors=errors))
    tables = []
    for path in sorted(base.rglob('*.csv')):
        table = pd.read_csv(path, low_memory=False)
        if 'pid' not in table:
            raise ValueError(f'Missing patient key: {path}')
        tables.append(dict(path=str(path.relative_to(ROOT)), rows=len(table), columns=table.columns.tolist(), sha256=sha256(path)))
    report = dict(status='passed' if not original['errors'] and all(not x['errors'] for x in records) else 'failed',
                  source_archive=original, archives=records, tables=tables,
                  limitations=['Source SHA-256 is the stored acquisition digest; no independent publisher checksum was supplied.',
                               'All archive CRCs and extracted bytes checked; clinical correctness not adjudicated.'])
    save(out / 'nlst_clinical.json', report)
    return report


def finite_tensors(path):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    tensors, elements, nonfinite = 0, 0, []
    def visit(obj, name=''):
        nonlocal tensors, elements
        if torch.is_tensor(obj):
            tensors += 1
            elements += obj.numel()
            if (obj.is_floating_point() or obj.is_complex()) and not bool(torch.isfinite(obj).all()):
                nonfinite.append(name)
        elif isinstance(obj, dict):
            for key, value in obj.items():
                visit(value, f'{name}.{key}')
        elif isinstance(obj, (tuple, list)):
            for i, value in enumerate(obj):
                visit(value, f'{name}[{i}]')
    if path.suffix == '.safetensors':
        with safe_open(path, framework='pt', device='cpu') as bundle:
            for key in bundle.keys():
                visit(bundle.get_tensor(key), key)
    else:
        visit(torch.load(path, map_location='cpu', weights_only=True))
    if not tensors:
        raise ValueError(f'No tensors in checkpoint: {path}')
    return dict(tensors=tensors, elements=elements, nonfinite_tensor_names=nonfinite,
                loading='safetensors native CPU' if path.suffix == '.safetensors' else 'torch.load weights_only=True CPU')


def audit_source_assets(out):
    """Verify stored downloads/derived model configuration and provenance assets."""
    import ast
    manifest_path = ROOT / 'metadata/models_sources/sources_manifest.json'
    entries = json.loads(manifest_path.read_text())
    records = []
    for entry in entries:
        path = locked_path(entry['path'])
        record = check_pinned_file(path, entry['bytes'], entry['sha256'])
        record['derived'] = entry.get('derived', False)
        if path.suffix == '.json':
            json.loads(path.read_text())
            record['json_parse'] = 'passed'
        elif path.suffix == '.py':
            ast.parse(path.read_text(), filename=str(path))
            record['python_syntax_without_execution'] = 'passed'
        elif path.suffix == '.xlsx':
            with zipfile.ZipFile(path) as bundle:
                bad = bundle.testzip()
                if bad is not None:
                    record['errors'].append('XLSX ZIP CRC failed: ' + bad)
                else:
                    record['xlsx_archive_crc'] = 'passed'
        records.append(record)
    expected = {entry['path'] for entry in entries}
    actual = {str(path.relative_to(ROOT)) for path in (ROOT / 'metadata/models_sources').rglob('*')
              if path.is_file() and path != manifest_path}
    report = dict(status='passed' if all(not record['errors'] for record in records) else 'failed',
                  files=records, bytes=sum(record['bytes'] for record in records),
                  manifest_sha256=sha256(manifest_path), missing=sorted(expected - actual),
                  unregistered=sorted(actual - expected),
                  limitations=['Stored acquisition digests checked; mutable publisher metadata snapshots are not redownloaded.',
                               'Python publisher source was parsed for syntax without executing it.'])
    save(out / 'source_assets.json', report)
    return report


def audit_models(out):
    from models_validate import inspect_safetensors
    registry = json.loads((ROOT / 'metadata/model_registry.json').read_text())
    qwen = json.loads((ROOT / 'metadata/model_llm_registry.json').read_text())
    provider = remote_tree(qwen['model_id'], qwen['revision'])
    records = []
    for entry in registry['models'] + qwen['files']:
        path = locked_path(entry['path'])
        record = check_pinned_file(path, entry['bytes'], entry['sha256'], provider[entry['file']] if 'file' in entry else None)
        if entry.get('expected_sha256') and record['sha256'] != entry['expected_sha256']:
            record['errors'].append('Publisher expected SHA-256 mismatch')
        if entry.get('expected_md5') and hashlib.md5(path.read_bytes()).hexdigest() != entry['expected_md5']:
            record['errors'].append('Publisher expected MD5 mismatch')
        if path.suffix in {'.pt', '.pth', '.safetensors'}:
            record['tensor_validation'] = finite_tensors(path)
            if record['tensor_validation']['nonfinite_tensor_names']:
                record['errors'].append('Nonfinite saved tensors')
            if path.suffix == '.safetensors':
                record['structure'] = inspect_safetensors(path)
        elif path.suffix == '.json':
            json.loads(path.read_text())
        records.append(record)
    
    from safetensors import safe_open
    qdir = ROOT / 'models/pretrained/qwen3_1_7b'
    index = json.loads((qdir / 'model.safetensors.index.json').read_text())
    seen = set()
    for shard in set(index['weight_map'].values()):
        with safe_open(qdir / shard, framework='pt', device='cpu') as bundle:
            keys = set(bundle.keys())
        expected = {key for key, filename in index['weight_map'].items() if filename == shard}
        if keys != expected or keys & seen:
            raise ValueError('Qwen tensor-index mismatch or duplicate keys')
        seen |= keys
    report = dict(status='passed' if all(not x['errors'] for x in records) else 'failed', files=records,
                  bytes=sum(x['bytes'] for x in records), qwen_mapped_tensors=len(seen),
                  limitations=['Checkpoint integrity is distinct from strict architecture loading, forward/backward execution and clinical validation.',
                               'Swin has a recorded local digest but no independent upstream checksum in its registry.'])
    save(out / 'models.json', report)
    return report


def audit_trained_checkpoints(out):
    """Check immutable original pilot artifacts, excluding new development runs."""
    import torch
    from monai.networks.nets.segresnet_ds import SegResEncoder
    torch.set_num_threads(2)
    ct_audit = json.loads((ROOT / 'results/ct_pilot/audit.json').read_text())
    llm_audit = json.loads((ROOT / 'results/llm_pilot/artifact_verification.json').read_text())
    expected = {ROOT / 'checkpoints/ct_pilot/best.pt': ct_audit['best_checkpoint_sha256'],
                ROOT / 'checkpoints/ct_pilot/final.pt': ct_audit['final_checkpoint_sha256']}
    for relative, entry in llm_audit['files'].items():
        if relative.startswith('checkpoints/'):
            expected[ROOT / relative] = entry['sha256']
    for path in sorted((ROOT / 'checkpoints/llm_pilot').glob('rng_rank*.pt')):
        expected[path] = None
    records = []
    for path, expected_sha in expected.items():
        actual = sha256(path)
        errors = []
        if expected_sha is not None and actual != expected_sha:
            errors.append('Prior artifact-audit SHA-256 mismatch')
        tensors = finite_tensors(path)
        if tensors['nonfinite_tensor_names']:
            errors.append('Nonfinite tensors')
        record = dict(path=str(path.relative_to(ROOT)), sha256=actual, bytes=path.stat().st_size,
                      prior_sha256_available=expected_sha is not None,
                      tensor_validation=tensors, errors=errors)
        if path.parent.name == 'ct_pilot':
            state = torch.load(path, map_location='cpu', weights_only=True)
            model = SegResEncoder(**json.loads((ROOT / 'metadata/models_sources/ct_fm/config.json').read_text()))
            model.load_state_dict(state['state_dict'], strict=True)
            record['strict_ctfm_architecture_load'] = 'passed'
            record['optimizer_step'] = state['step']
            del model, state
        records.append(record)
    report = dict(status='passed' if all(not x['errors'] for x in records) else 'failed', files=records,
                  scope='Original CT pilot best/final, original Qwen adapters, optimizer/scheduler state and four RNG files',
                  source_artifacts_modified=False,
                  limitations=['RNG file hashes were not recorded in the original audit; new digests are descriptive.',
                               'Finite/safe loading does not by itself reproduce historical training.'])
    save(out / 'trained_checkpoints.json', report)
    return report


def audit_processed_inputs(out):
    """Check original pilot caches and every report-QA source-row trace."""
    import re
    import numpy as np
    import pandas as pd
    errors = []
    manifest = json.loads((ROOT / 'results/ct_pilot/manifest.json').read_text())
    for entry in manifest['records']:
        path = locked_path(entry['cache'])
        if sha256(path) != entry['sha256']:
            errors.append('CT cache hash: ' + str(path))
        with np.load(path, allow_pickle=False) as bundle:
            if set(bundle.files) != {'a', 'b'}:
                errors.append('CT cache schema: ' + str(path))
            for key in bundle.files:
                array = bundle[key]
                if (array.shape != tuple(entry['shape']) or not np.isfinite(array).all()
                        or array.min() < 0 or array.max() > 1):
                    errors.append('CT cache values/shape: ' + str(path))
    source = ROOT / 'data/raw/public/radgenome_text/dataset/radgenome_files'
    originals = {}
    for split in ['train', 'validation']:
        originals[split, 'report'] = pd.read_csv(source / f'{split}_region_report.csv').fillna('')
        originals[split, 'answer'] = pd.read_csv(source / f'{split}_vqa_presence.csv').fillna('')
    template = json.loads((ROOT / 'data/raw/public/radgenome_text/dataset/qa_templates/presence_template.json').read_text())['presence'][0]
    llm_manifest = json.loads((ROOT / 'metadata/dataset_llm_pilot.json').read_text())
    patients, contexts, qas = set(), set(), set()
    partitions = {}
    normalized = lambda value: ' '.join(re.findall('[a-z0-9]+', value.lower()))
    for split in ['train', 'validation', 'test']:
        path = ROOT / 'data/processed/llm_pilot' / (split + '.jsonl')
        actual_sha = sha256(path)
        if actual_sha != llm_manifest['splits'][split]['sha256']:
            errors.append('LLM split hash: ' + split)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != llm_manifest['splits'][split]['examples']:
            errors.append('LLM split length: ' + split)
        for row in rows:
            source_split = row['source_split']
            report = originals[source_split, 'report'].iloc[row['source_report_row']]
            answer = originals[source_split, 'answer'].iloc[row['source_answer_row']]
            valid = (row['context'] == report.Sentence and row['answer'] == answer.Presence
                     and row['source_volume'] == report.Volumename == answer.Volumename
                     and row['source_anatomy'] == report.Anatomy == answer.Anatomy
                     and row['source_finding'] == answer.Finding
                     and row['question'] == template.format(abnormality=answer.Finding, region=answer.Anatomy.split('/')[-1])
                     and row['answer'] in ['Yes.', 'No.']
                     and source_split == ('train' if split == 'train' else 'validation'))
            if not valid:
                errors.append('LLM source trace: ' + row['patient_id'])
            patient, context = row['patient_id'], normalized(row['context'])
            qa = (context, normalized(row['question']), row['answer'])
            if patient in patients or context in contexts or qa in qas:
                errors.append('LLM patient/context/QA duplicate: ' + patient)
            patients.add(patient)
            contexts.add(context)
            qas.add(qa)
        partitions[split] = dict(examples=len(rows), sha256=actual_sha)
    result = dict(status='passed' if not errors else 'failed', ct_pair_caches=len(manifest['records']),
                  ct_cache_hash_and_numpy_schema_finite_range_checked=True, llm_splits=partitions,
                  llm_source_trace_rows=len(patients), errors=errors)
    save(out / 'processed_inputs.json', result)
    return result


def partials():
    suffixes = ('.part', '.partial', '.incomplete', '.tmp', '.lock', '.download', '.crdownload', '.aria2')
    paths = [p for parent in [ROOT / 'data', ROOT / 'models'] for p in parent.rglob('*')
             if p.is_file() and p.name.endswith(suffixes)]
    return [dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size,
                 age_seconds=time.time() - p.stat().st_mtime) for p in paths]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('workers must be between one and eight')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    report = dict(started_utc=stamp(), status='running', sections={}, errors=[],
                  scope='All intended downloaded raw/public artifacts and registered pretrained models',
                  expected_manifests_modified=False, source_artifacts_modified=False)
    save(out / 'summary.json', report)
    tasks = [('rider_lung_ct', lambda: audit_dicom('rider_lung_ct', args.workers, out)),
             ('nlst', lambda: audit_dicom('nlst', args.workers, out)),
             ('radgenome_text', lambda: audit_reports(out)),
             ('nlst_clinical', lambda: audit_clinical(out)),
             ('source_assets', lambda: audit_source_assets(out)),
             ('models', lambda: audit_models(out)),
             ('trained_checkpoints', lambda: audit_trained_checkpoints(out)),
             ('processed_inputs', lambda: audit_processed_inputs(out))]
    for name, action in tasks:
        print(json.dumps(dict(event='section_started', section=name, utc=stamp())), flush=True)
        try:
            section = action()
            report['sections'][name] = dict(status=section['status'], report=str(out / (name + '.json')))
            if section['status'] != 'passed':
                report['errors'].append(f'{name} failed; inspect detailed report')
        except Exception as exc:
            report['sections'][name] = dict(status='failed', error=f'{type(exc).__name__}: {exc}')
            report['errors'].append(f'{name}: {type(exc).__name__}: {exc}')
        save(out / 'summary.json', report)
        print(json.dumps(dict(event='section_finished', section=name, result=report['sections'][name], utc=stamp())), flush=True)
    report['partial_candidates'] = partials()
    report['cleanup'] = dict(deleted_files=[], freed_bytes=0,
                             reason=('No partial/stale download candidates found under data/ or models/.'
                                     if not report['partial_candidates'] else
                                     'Candidates require ownership/active-writer and verified-replacement checks.'))
    report['resume'] = dict(status='not_needed' if not report['errors'] else 'repair_required',
                            note='No redownload when all intended artifacts pass; authentication/controlled-access datasets remain deferred.')
    report['access_deferred'] = json.loads((ROOT / 'metadata/dataset_download_status.json').read_text())['blocked_access']
    report.update(status='passed' if not report['errors'] else 'failed', completed_utc=stamp())
    save(out / 'summary.json', report)
    print(json.dumps(report, indent=2), flush=True)
    raise SystemExit(0 if report['status'] == 'passed' else 1)


if __name__ == '__main__':
    main()
