"""Summarize complete frozen-refinement stress outputs, with paired patients."""
import json
import sys
import numpy as np
import pandas as pd
from run import ROOT, OUT, sources, validate, fs, st
sys.path.insert(0, str(ROOT / 'experiments/acquisition_adapter'))
from predict import predict


def main():
    designs = json.loads((ROOT / 'results/fewshot/draws.json').read_text())
    expected = {p for f in ('10', '11') for region in ('C', 'L') for p in designs[f]['common'][region]}
    actual = {p.stem for p in (OUT / 'patients').glob('*.npz') if not p.name.endswith('.tmp.npz')}
    if actual != expected:
        raise ValueError(f'Patient mismatch: missing {expected-actual}, extra {actual-expected}')
    for part in range(4):
        fold = 10 + part // 2
        hashes, _ = sources(fold)
        manifest = json.loads((OUT / f'part{part}_manifest.json').read_text())
        if manifest != {'part': part, 'fold': fold, 'sources': hashes}:
            raise ValueError('Source/protocol changed since inference')
        if not (OUT / f'part{part}.complete').exists():
            raise ValueError('Incomplete partition')
    rows, group_scores, diagnostics = [], [], []
    for fold in (10, 11):
        manufacturer = {10: 'GE', 11: 'Siemens'}[fold]
        with np.load(ROOT / f'results/raw_encoder_lomo12/fold{fold}.npz') as f:
            ref = {k: f[k] for k in ('patient', 'z0', 'image_full')}
        for letter, region in (('C', 'chest'), ('L', 'abdomen')):
            ids = sorted(designs[str(fold)]['common'][letter])
            rng = np.random.default_rng([20261204, fold, ord(letter)])
            weights = np.vstack([np.ones(len(ids)), rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), 2000)])
            stats = {(c, draw, model): [] for c in fs.STRESS_CONDITIONS for draw in range(2) for model in ('parent', 'refined', 'adapter')}
            heads = []
            for draw in range(2):
                with np.load(ROOT / f'results/acquisition_adapter_v1/heads/{manufacturer}_{region}_draw{draw}.npz') as f:
                    heads.append(dict(f))
                meta = json.loads(str(heads[-1]['metadata']))
                support = sorted(p for p in designs[str(fold)]['adapt'][f'10_{draw}'] if p.startswith(letter))
                if meta['support'] != support or set(support) & set(ids):
                    raise ValueError('Adapter support mismatch')
            for patient in ids:
                with np.load(OUT / 'patients' / f'{patient}.npz') as f:
                    data = dict(f)
                mask = ref['patient'] == patient
                validate(data, ref['z0'][mask], ref['image_full'][mask])
                with np.load(ROOT / f'results/raw_encoder_lomo12_stress/patients/{patient}.npz') as f:
                    base = dict(f)
                with np.load(ROOT / f'results/fewshot_v12/stress/fold{fold}/{patient}.npz') as f:
                    archived = dict(f)
                for other in (base, archived):
                    np.testing.assert_array_equal(other['z0'], data['z0'])
                    np.testing.assert_array_equal(other['image_full'], data['image_full'])
                for c in fs.STRESS_CONDITIONS:
                    stride = int(c.split('_')[1]) if c.startswith('views_') else 1
                    for draw in range(2):
                        target = data['image_full']
                        for model in ('parent', 'refined'):
                            stats[c, draw, model].append(fs.sums(data[f'{model}_{draw}__{c}'], target))
                        stats[c, draw, 'adapter'].append(fs.sums(predict(heads[draw], base[f'raw_{c}'], stride), target))
                        delta = np.max(np.abs(data[f'parent_{draw}__{c}'] - archived[f'raw_{fold}_n10_d{draw}__{c}']))
                        diagnostics.append({'patient': patient, 'draw': draw, 'condition': c, 'max_abs_parent_difference': float(delta)})
            scores = {}
            for c in fs.STRESS_CONDITIONS:
                scores[c] = {model: np.mean([fs.r2s(stats[c, draw, model], weights)[0] for draw in range(2)], axis=0) for model in ('parent', 'refined', 'adapter')}
                scores[c]['vs_parent'] = scores[c]['refined'] - scores[c]['parent']
                scores[c]['vs_adapter'] = scores[c]['refined'] - scores[c]['adapter']
                rows.append(row(manufacturer, region, len(ids), c, scores[c]))
            group_scores.append(scores)
    pooled = {c: {m: np.mean([g[c][m] for g in group_scores], axis=0) for m in group_scores[0][c]} for c in fs.STRESS_CONDITIONS}
    for name, records in [('agreement', rows), ('overall', [row('equal-group mean', 'all', 117, c, pooled[c]) for c in fs.STRESS_CONDITIONS]), ('parent_reproduction', diagnostics)]:
        path = OUT / f'{name}.csv'
        pd.DataFrame(records).to_csv(path.with_suffix('.tmp'), index=False)
        path.with_suffix('.tmp').replace(path)
    (OUT / 'evaluation_complete.json').write_text(json.dumps({'patients':117,'conditions':8,'draws':2,'status':'complete','primary_condition':'views_8','release_changed':False},indent=2)+'\n')
    print(pd.read_csv(OUT / 'overall.csv').to_string(index=False), flush=True)


def row(manufacturer, region, n, condition, scores):
    result = dict(manufacturer=manufacturer, region=region, patients=n, condition=condition)
    for name, values in scores.items():
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite bootstrap score')
        result[name] = values[0]
        result[name+'_low'], result[name+'_high'] = np.quantile(values[1:], [0.025,0.975])
    return result


if __name__ == '__main__':
    main()
