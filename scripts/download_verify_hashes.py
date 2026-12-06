#!/usr/bin/env python3
"""Record local SHA-256 hashes after IDC count/byte/header verification succeeds."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest() + '  ' + str(path.relative_to(ROOT)) + '\n'


def main():
    for cohort in ['rider_lung_ct', 'nlst']:
        report = json.loads((ROOT / f'data/manifests/{cohort}_verification.json').read_text())
        if report['errors']:
            raise RuntimeError(f'Cannot hash unverified cohort: {cohort}')
        files = sorted((ROOT / 'data/raw/public' / cohort).rglob('*.dcm'))
        if len(files) != report['files']:
            raise RuntimeError(f'Unexpected local file count: {cohort}')
        target = ROOT / f'data/manifests/{cohort}_files.sha256'
        partial = target.with_suffix('.sha256.part')
        with partial.open('w') as out, ThreadPoolExecutor(max_workers=8) as pool:
            out.writelines(pool.map(digest, files))
        partial.replace(target)
        print(f'{cohort}: local SHA-256 manifest written for {len(files)} files', flush=True)


if __name__ == '__main__':
    main()
