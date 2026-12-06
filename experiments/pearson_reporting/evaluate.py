"""Recompute signed feature-mean Pearson r and R² from frozen predictions."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'experiments/acquisition_adapter')]
import fewshot_adaptation as fs
from predict import predict
OUT = ROOT/'results/pearson_reporting_v1'
CONDITIONS = fs.STRESS_CONDITIONS
GROUPS = [('chest','C',None), ('abdomen','L',None), ('abdomen GE','L','GE'), ('abdomen Siemens','L','SIEMENS')]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def sufficient(x,y):
    x,y=np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    if x.shape!=y.shape or x.ndim!=2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid prediction/target')
    return np.stack([np.full(x.shape[1],len(x)),x.sum(0),y.sum(0),(x*x).sum(0),(y*y).sum(0),(x*y).sum(0),((x-y)**2).sum(0)])


def scores(stats,weights,device):
    a=torch.as_tensor(np.stack(stats),device=device,dtype=torch.float64)
    w=torch.as_tensor(weights,device=device,dtype=torch.float64)
    n,sx,sy,sxx,syy,sxy,sse=[w@a[:,i,:] for i in range(7)]
    vx=(sxx-sx.square()/n).clamp_min(0)
    vy=(syy-sy.square()/n).clamp_min(0)
    valid=(vx>0)&(vy>0)
    corr=(sxy-sx*sy/n)/torch.sqrt(vx*vy)
    corr=corr.clamp(-1,1).masked_fill(~valid,torch.nan)
    r=torch.nanmean(corr,dim=1)
    r2=torch.nanmean((1-sse/vy).masked_fill(vy<=0,torch.nan),dim=1)
    if not torch.isfinite(r).all() or not torch.isfinite(r2).all():
        raise ValueError('Undefined group score')
    return {'r':r.cpu().numpy(),'r2':r2.cpu().numpy(),'valid_features':valid.sum(1).cpu().numpy()}


def archive(path,inputs):
    inputs[str(path.relative_to(ROOT))]=digest(path)
    with np.load(path) as a:return dict(a)


def task(kind,group,device):
    OUT.mkdir(parents=True,exist_ok=True)
    inputs={}
    if kind=='cv':
        label,letter,vendor=GROUPS[group]
        refdir=ROOT/'results/raw_encoder_v12_stress/patients'
        ids=sorted(p.stem for p in refdir.glob('*.npz') if not p.name.endswith('.tmp.npz') and p.stem.startswith(letter))
        if vendor:
            ids=[p for p in ids if json.loads((ROOT/f'data/processed/ctpd_full_v1/{p}/full_dose_projections.json').read_text())['manufacturer'].upper().startswith(vendor)]
        methods=['measurement','image','frozen']; draws=[0]
    else:
        fold=10+group//2; letter=('C','L')[group%2]
        vendor={10:'GE',11:'Siemens'}[fold]; region={'C':'chest','L':'abdomen'}[letter]
        label=f'{vendor} {region}'
        designpath=ROOT/'results/fewshot/draws.json'
        inputs[str(designpath.relative_to(ROOT))]=digest(designpath)
        design=json.loads(designpath.read_text())[str(fold)]
        ids=sorted(design['common'][letter]); methods=['parent','refined','adapter'];draws=[0,1]
        heads=[archive(ROOT/f'results/acquisition_adapter_v1/heads/{vendor}_{region}_draw{d}.npz',inputs) for d in draws]
        for d,h in enumerate(heads):
            support=json.loads(str(h['metadata']))['support']
            assert support==sorted(p for p in design['adapt'][f'10_{d}'] if p.startswith(letter))
            assert not set(support)&set(ids)
    rng=np.random.default_rng([20261205,0 if kind=='cv' else 1,group])
    weights=np.vstack([np.ones(len(ids)),rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),2000)])
    stats={(c,m,d):[] for c in CONDITIONS for m in methods for d in draws}
    slabs=0
    for p in ids:
        if kind=='cv':
            a=archive(ROOT/f'results/raw_encoder_v12_stress/patients/{p}.npz',inputs)
            b=archive(ROOT/f'results/plain_encoder_v12_stress/patients/{p}.npz',inputs)
        else:
            a=archive(ROOT/f'results/refined_stress_v1/patients/{p}.npz',inputs)
            b=archive(ROOT/f'results/raw_encoder_lomo12_stress/patients/{p}.npz',inputs)
        for k in ('z0','image_full'):np.testing.assert_array_equal(a[k],b[k])
        target=a['image_full']; slabs+=len(target)
        for c in CONDITIONS:
            for d in draws:
                if kind=='cv':
                    pred={'measurement':a[f'raw_{c}'],'image':b[f'raw_{c}'],'frozen':a[f'plain_{c}']}
                else:
                    stride=int(c.split('_')[1]) if c.startswith('views_') else 1
                    pred={'parent':a[f'parent_{d}__{c}'],'refined':a[f'refined_{d}__{c}'],'adapter':predict(heads[d],b[f'raw_{c}'],stride)}
                for m,x in pred.items():stats[c,m,d].append(sufficient(x,target))
    records=[]; arrays={}
    for c in CONDITIONS:
        result={m:[scores(stats[c,m,d],weights,device) for d in draws] for m in methods}
        row=dict(study=kind,group=label,patients=len(ids),slabs=slabs,condition=c)
        for m in methods:
            row[m+'_valid_features']=int(min(s['valid_features'][0] for s in result[m]))
            row[m+'_bootstrap_min_valid_features']=int(min(s['valid_features'].min() for s in result[m]))
            for metric in ('r','r2'):
                values=np.mean([s[metric] for s in result[m]],axis=0)
                arrays[f'{c}__{m}_{metric}']=values
        pairs=[('measurement','image'),('measurement','frozen')] if kind=='cv' else [('refined','parent'),('refined','adapter')]
        for left,right in pairs:
            for metric in ('r','r2'):
                arrays[f'{c}__{left}_vs_{right}_{metric}']=arrays[f'{c}__{left}_{metric}']-arrays[f'{c}__{right}_{metric}']
        for key,values in arrays.items():
            if key.startswith(c+'__'):
                name=key.split('__')[1];row[name]=values[0];row[name+'_low'],row[name+'_high']=np.quantile(values[1:],[.025,.975])
        records.append(row)
    stem=f'{kind}_{group}'
    pd.DataFrame(records).to_csv(OUT/f'{stem}.csv',index=False)
    np.savez_compressed(OUT/f'{stem}_bootstrap.npz',**arrays)
    inputs[str(Path(__file__).relative_to(ROOT))]=digest(Path(__file__))
    inputs['experiments/pearson_reporting/protocol.md']=digest(Path(__file__).with_name('protocol.md'))
    (OUT/f'{stem}_manifest.json').write_text(json.dumps({'metric':'signed mean feature-wise Pearson correlation, recomputed','bootstrap':2000,'patients':ids,'source_sha256':inputs},indent=2)+'\n')
    print(stem,len(ids),slabs,'complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',choices=['cv','adaptation'],required=True)
    p.add_argument('--group',type=int,choices=range(4),required=True)
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args();torch.set_num_threads(2);task(a.study,a.group,a.device)
