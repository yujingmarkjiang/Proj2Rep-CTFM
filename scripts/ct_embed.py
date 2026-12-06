#!/usr/bin/env python3
"""Encode an existing audited pilot cache pair; not a diagnostic inference tool."""
import argparse,json,pathlib
import numpy as np
import torch
from ct_pilot import ROOT,load_model,embedding,sha256,write_json

p=argparse.ArgumentParser()
p.add_argument('--cache',required=True,type=pathlib.Path,help='Pilot .npz containing scaled64cube arrays a and b')
p.add_argument('--checkpoint',type=pathlib.Path,default=ROOT/'checkpoints/ct_pilot/best.pt')
p.add_argument('--output',required=True,type=pathlib.Path)
p.add_argument('--device',default='cuda:0')
args=p.parse_args();torch.set_num_threads(4)
with np.load(args.cache,allow_pickle=False) as d:
    x=np.stack([d['a'],d['b']]).astype(np.float32)
if x.shape!=(2,64,64,64) or not np.isfinite(x).all() or x.min()<0 or x.max()>1:
    raise ValueError('Requires finite audited 64-cube cache pair scaled to[0,1]')
saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
model=load_model(args.device);model.load_state_dict(saved['state_dict'],strict=True);model.eval()
with torch.inference_mode():
    z=embedding(model,torch.from_numpy(x[:,None]).to(args.device)).cpu().numpy()
if z.shape!=(2,512) or not np.isfinite(z).all():raise ValueError('Nonfinite or unexpected embedding')
args.output.parent.mkdir(parents=True,exist_ok=True);np.save(args.output,z)
write_json(args.output.with_suffix('.json'),dict(clinical_use='research_only_not_diagnostic_or_treatment_output',checkpoint_sha256=sha256(args.checkpoint),cache_sha256=sha256(args.cache),shape=list(z.shape),all_finite=True,selected_step=saved['step'],scope='audited pilot cache input only;no clinical DICOM ingestion promise'))
print(json.dumps(dict(output=str(args.output),shape=list(z.shape),all_finite=True)),flush=True)
