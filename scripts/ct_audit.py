#!/usr/bin/env python3
"""Audit actual CT pilot parameter changes, finite values and one gradient probe."""
import json,pathlib,sys
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from ct_pilot import ROOT,RESULT,CKPT,load_model,embedding,get_arrays,sha256,write_json

torch.set_num_threads(4)
manifest=json.loads((RESULT/'manifest.json').read_text())
summary=json.loads((RESULT/'training_summary.json').read_text())
logs=json.loads((RESULT/'training_log.json').read_text())
base=load_file(ROOT/'models/pretrained/ct_fm/model.safetensors')
saved=torch.load(CKPT/'best.pt',map_location='cpu',weights_only=True)
trained=set(saved['config']['trainable_names']);changed_trainable=[];changed_frozen=[];changed_adapted_buffers=[];finite=True;delta2=0.;base2=0.;maxdelta=0.;changed_elements=0
for name,value in saved['state_dict'].items():
    finite &= bool(torch.isfinite(value).all())
    before=base[name];diff=value.float()-before.float();changed=bool(torch.any(diff!=0))
    if name in trained:
        if changed:changed_trainable.append(name)
        delta2+=float(diff.square().sum());base2+=float(before.float().square().sum())
        maxdelta=max(maxdelta,float(diff.abs().max()));changed_elements+=int((diff!=0).sum())
    elif changed:
        if name.startswith('layers.4.') and name.endswith(('running_mean','running_var','num_batches_tracked')):
            changed_adapted_buffers.append(name)
        else:changed_frozen.append(name)
all_losses_finite=all(np.isfinite([r[k] for k in ['loss','pair','teacher_anchor','variance_penalty']]).all() for r in logs)
cache_errors=[]
for rec in manifest['records']:
    path=ROOT/rec['cache']
    if sha256(path)!=rec['sha256']:cache_errors.append(str(path))
splits={s:set(p for p,v in manifest['patient_split'].items() if v==s) for s in ['train','validation','test']}
disjoint=not(splits['train']&splits['validation'] or splits['train']&splits['test'] or splits['validation']&splits['test'])
model=load_model('cuda:0');model.load_state_dict(saved['state_dict'],strict=True)
for name,p in model.named_parameters():p.requires_grad_(name in trained)
model.eval();model.layers[-1].train()
norms={}
for _,m in model.named_modules():
    if isinstance(m,(torch.nn.BatchNorm1d,torch.nn.BatchNorm2d,torch.nn.BatchNorm3d,torch.nn.InstanceNorm3d,torch.nn.GroupNorm)):
        label=type(m).__name__;norms[label]=norms.get(label,0)+1
idx=[i for i,r in enumerate(manifest['records']) if r['split']=='train'][:2]
arrays=get_arrays([manifest['records'][i] for i in idx]);teacher=np.load(RESULT/'teacher_embeddings.npy')[idx]
x=torch.from_numpy(arrays.reshape(-1,1,*arrays.shape[-3:])).to('cuda:0');target=torch.from_numpy(teacher.reshape(-1,512)).to('cuda:0')
z=F.normalize(embedding(model,x),dim=-1);tn=F.normalize(target,dim=-1)
loss=(1-(z[0::2]*z[1::2]).sum(-1)).mean()+(z-tn).square().sum(-1).mean();loss.backward();torch.cuda.synchronize()
missing=[];nonfinite=[];gradnorm2=0.
for name,p in model.named_parameters():
    if p.requires_grad:
        if p.grad is None:missing.append(name)
        elif not bool(torch.isfinite(p.grad).all()):nonfinite.append(name)
        else:gradnorm2+=float(p.grad.float().square().sum())
report=dict(status='passed' if finite and all_losses_finite and not changed_frozen and len(changed_trainable)==len(trained) and not cache_errors and disjoint and not missing and not nonfinite else 'failed',
    updates_logged=len(logs),all_logged_losses_finite=bool(all_losses_finite),all_saved_tensors_finite=finite,
    trainable_tensors=len(trained),changed_trainable_tensors=len(changed_trainable),changed_trainable_elements=changed_elements,
    trained_stage_delta_l2=delta2**.5,trained_stage_relative_delta_l2=(delta2/max(base2,1e-30))**.5,maximum_absolute_parameter_change=maxdelta,
    changed_frozen_tensors=changed_frozen,changed_adapted_stage_buffers=changed_adapted_buffers,patient_splits_disjoint=disjoint,cache_hash_errors=cache_errors,
    normalization_modules=norms,normalization_limit='BatchNorm3d in the adapted stage updated rank-local running statistics; earlier frozen stages remained in eval mode. Checkpoint uses rank0 running statistics; weight-adaptation and BN-calibration effects were not separated in primary evaluation.',
    gradient_probe=dict(scope='post-training best-checkpoint two-training-pair objective probe;not a per-update gradient audit',loss=float(loss.detach()),finite_loss=bool(torch.isfinite(loss)),missing_gradients=missing,nonfinite_gradients=nonfinite,gradient_l2=gradnorm2**.5),
    selection_rule=dict(validation_pair_cosine_distance='minimize among eligible adapted checkpoints',between_patient_variance_retention_min=.8,between_patient_cosine_distance_retention_min=.8,test_not_used_for_checkpoint_selection=True),
    training_script_sha256=sha256(ROOT/'scripts/ct_pilot.py'),best_checkpoint_sha256=sha256(CKPT/'best.pt'),final_checkpoint_sha256=sha256(CKPT/'final.pt'),manifest_sha256=sha256(RESULT/'manifest.json'))
evaluation=json.loads((RESULT/'evaluation.json').read_text());a=evaluation['metrics']['test']['adapted']['per_patient_pair_drift'];b=evaluation['metrics']['test']['baseline']['per_patient_pair_drift']
delta=np.asarray([a[p]-b[p] for p in sorted(a)]);rng=np.random.default_rng(20261114)
boot=np.asarray([rng.choice(delta,len(delta),replace=True).mean() for _ in range(1000)])
report['paired_test_change']=dict(patients=len(delta),metric='adapted minus baseline cosine distance;negative means lower reconstruction drift',mean=float(delta.mean()),patient_bootstrap_ci95=np.quantile(boot,[.025,.975]).tolist(),interpretation='exploratory six-patient adaptation holdout; not independent of foundation pretraining and not clinical performance')
write_json(RESULT/'audit.json',report)
print(json.dumps(report,indent=2),flush=True)
if report['status']!='passed':sys.exit(1)
