"""Extend the fixed seven-seed analysis without changing its published outputs."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import evaluate
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', required=True, help='Consecutive seeds starting at 1, e.g. 1:12')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        start, stop = map(int, args.seeds.split(':'))
    except ValueError:
        parser.error('--seeds must be a range such as 1:12')
    if start != 1 or stop < 2:
        parser.error('The seed-1 reconciliation requires a consecutive range starting at 1')
    output = args.output.resolve()
    if output == evaluate.OUT.resolve():
        parser.error('Preserve the fixed seven-seed results; choose a different output directory')
    seeds = tuple(range(1, stop + 1))
    missing = []
    for seed in seeds:
        for route in evaluate.ROUTES:
            for fold in range(5):
                archive = evaluate.model_dir(route, seed) / f'fold{fold}.npz'
                for path in (archive, archive.with_suffix('.json')):
                    if not path.is_file() or path.stat().st_size == 0:
                        missing.append(str(path.relative_to(evaluate.ROOT)))
    if missing:
        raise SystemExit('Incomplete seed series; no analysis written:\n' + '\n'.join(missing))
    evaluate.SEEDS = seeds
    evaluate.OUT = output
    with threadpool_limits(limits=3):
        evaluate.main()
    manifest = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'seeds': list(seeds),
        'analysis': 'Retrospective extension of the fixed seven-seed supplied-dose analysis',
        'bootstrap_seed': 20261202,
        'bootstrap_replicates': 2000,
        'patients': 197,
        'source': 'experiments/seed_reproducibility/evaluate.py',
        'original_protocol_preserved': 'experiments/seed_reproducibility/protocol.md',
        'scope': 'Shared internal cohort; intervals conditional on trained fits; not external validation',
    }
    (output / 'analysis.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
