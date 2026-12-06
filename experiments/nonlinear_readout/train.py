"""Fit one manufacturer/region/draw task using only its fixed support patients."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from core import ROOT,fit_mode,legacy,predict,sha

HERE=Path(__file__).resolve().parent
OUT=ROOT/'results/nonlinear_readout_v1'


def ready():
    frozen=json.loads((HERE/'READY.json').read_text())
    if frozen.get('status')!='ready':
        raise ValueError('Study has not passed readiness checks')
    for name,digest in frozen['files'].items():
        if sha(ROOT/name)!=digest:
            raise ValueError(f'Protocol/code changed after freeze: {name}')
    return frozen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fold',type=int,choices=[10,11])
    p.add_argument('letter',choices=['C','L'])
    p.add_argument('draw',type=int,choices=[0,1])
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    frozen=ready()
    torch.set_num_threads(4)
    legacy.fs.set_version(12)
    design=legacy.fs.design()[str(a.fold)]
    ids=sorted(x for x in design['adapt'][f'10_{a.draw}'] if x.startswith(a.letter))
    if len(ids)!=10 or set(ids)&set(design['common'][a.letter]):
        raise ValueError('Invalid support/evaluation separation')
    name=f'{legacy.GROUPS[a.fold]}_{legacy.REGIONS[a.letter]}_draw{a.draw}'
    base=ROOT/f'checkpoints/raw_encoder_lomo12/fold{a.fold}.pt'
    old=ROOT/f'results/acquisition_adapter_v1/heads/{name}.npz'
    with np.load(old,allow_pickle=False) as data:
        previous=json.loads(data['metadata'].item())
    if previous['support']!=ids or previous['sha256']!=sha(base):
        raise ValueError('Published readout provenance mismatch')
    inputs={str((ROOT/f'results/raw_encoder_lomo12_stress/patients/{who}.npz').relative_to(ROOT)):sha(ROOT/f'results/raw_encoder_lomo12_stress/patients/{who}.npz') for who in ids}
    metadata={'task':name,'fold':a.fold,'letter':a.letter,'draw':a.draw,'support':ids,'evaluation_patients_excluded':design['common'][a.letter],'base_checkpoint':str(base.relative_to(ROOT)),'base_sha256':sha(base),'published_head':str(old.relative_to(ROOT)),'published_head_sha256':sha(old),'support_input_sha256':inputs,'frozen_files':frozen['files']}
    target=OUT/'heads'/f'{name}.pt'
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        existing=torch.load(target,map_location='cpu',weights_only=True)
        if existing['metadata']!=metadata:
            raise ValueError(f'Existing task metadata changed: {target}')
        if not target.with_suffix('.json').exists():
            report={**metadata,'checkpoint_sha256':sha(target),'validation':{k:v['validation'] for k,v in existing['modes'].items()}}
            target.with_suffix('.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
        print(f'{name}: already complete with matching provenance',flush=True)
        return
    head={'format':1,'metadata':metadata,'modes':{}}
    probes={}
    for stride in legacy.STRIDES:
        samples=[legacy.load_training(who,legacy.mode_conditions(stride),a.device) for who in ids]
        probes[stride]=samples[0][0][:3].cpu().numpy()
        seed=20261203+a.fold*10000+ord(a.letter)*100+a.draw*10+stride
        head['modes'][str(stride)]=fit_mode(samples,ids,seed,previous['validation'][str(stride)])
        validation=head['modes'][str(stride)]['validation']
        print(f'{name}: stride{stride} selected={validation["selected"]}, neural={validation["best_neural"]}',flush=True)
    temporary=target.with_suffix('.tmp')
    torch.save(head,temporary)
    
    loaded=torch.load(temporary,map_location='cpu',weights_only=True)
    if loaded['metadata']!=metadata or set(loaded['modes'])!={'1','2','4','8'}:
        raise ValueError('Serialized task incomplete')
    for stride,x in probes.items():
        for variant in ['selected','nonlinear']:
            np.testing.assert_array_equal(predict(head,x,stride,variant),predict(loaded,x,stride,variant))
    temporary.replace(target)
    report={**metadata,'checkpoint_sha256':sha(target),'validation':{k:v['validation'] for k,v in head['modes'].items()}}
    target.with_suffix('.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(f'{name}: complete {target.relative_to(ROOT)}',flush=True)


if __name__=='__main__':
    main()
