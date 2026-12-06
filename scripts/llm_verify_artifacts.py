#!/usr/bin/env python3
"""Verify actual LoRA artifacts and data/run provenance without retraining."""
import hashlib,json,math,pathlib
import torch
from safetensors.torch import load_file
from torch.utils.data import DistributedSampler
ROOT=pathlib.Path(__file__).resolve().parents[1]

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def wilson(correct,n):
 z=1.959963984540054;p=correct/n;den=1+z*z/n
 center=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return [center-half,center+half]

cfg=json.loads((ROOT/'results/llm_pilot/run_config.json').read_text())
metrics=json.loads((ROOT/'results/llm_pilot/metrics.json').read_text())
modelpath=ROOT/'checkpoints/llm_pilot/best_adapter/adapter_model.safetensors'
weights=load_file(modelpath,device='cpu')
if not weights or not all(bool(torch.isfinite(t).all()) for t in weights.values()):raise ValueError('Nonfinite/empty adapter')
if not all('.lora_A.' in k or '.lora_B.' in k for k in weights):raise ValueError('Unexpected non-LoRA checkpoint weights')
b_weights={k:v for k,v in weights.items() if '.lora_B.' in k}
if not b_weights or any(not bool(t.abs().sum()>0) for t in b_weights.values()):raise ValueError('Adapter B matrices were not updated from default zero initialization')
state=torch.load(ROOT/'checkpoints/llm_pilot/training_state.pt',map_location='cpu',weights_only=True)
if state['update']!=cfg['max_updates']:raise ValueError('Training-state update mismatch')
for rank in range(4):
 rng=torch.load(ROOT/f'checkpoints/llm_pilot/rng_rank{rank}.pt',map_location='cpu',weights_only=True)
 if not all(k in rng for k in ['python_rng','numpy_rng','torch_rng','cuda_rng']):raise ValueError('Incomplete rank RNG state')
file_paths=[ROOT/'scripts/llm_pilot.py',ROOT/'scripts/llm_infer.py',ROOT/'configs/llm_pilot.json',modelpath,
            ROOT/'checkpoints/llm_pilot/last_adapter/adapter_model.safetensors',ROOT/'checkpoints/llm_pilot/training_state.pt']
for split in ['train','validation','test']:file_paths.append(ROOT/f'data/processed/llm_pilot/{split}.jsonl')
files={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,sha256=digest(p)) for p in file_paths}
rows=[json.loads(s) for s in (ROOT/'data/processed/llm_pilot/train.jsonl').read_text().splitlines()]

seen=[]
for rank in range(4):
 sampler=DistributedSampler(rows,num_replicas=4,rank=rank,shuffle=True,seed=cfg['seed']);sampler.set_epoch(state['epoch'])
 indices=list(sampler)[:state['next_batch_in_epoch']*cfg['micro_batch_size']]
 seen.extend(rows[i]['patient_id'] for i in indices)
(ROOT/'results/llm_pilot/training_seen_patient_ids.json').write_text(json.dumps(dict(derivation='Reconstructed from saved epoch/next-batch state and deterministic DistributedSampler; no training IDs inferred from outcomes',patient_ids=sorted(set(seen))),indent=2)+'\n')
summary={}
for condition in ['baseline_report_context','adapted_report_context','baseline_question_only','adapted_question_only']:
 preds=[json.loads(s) for s in (ROOT/f'results/llm_pilot/{condition}_predictions.jsonl').read_text().splitlines()]
 correct=sum(p['binary_correct'] for p in preds)
 summary[condition]=dict(correct=correct,n=len(preds),binary_accuracy=correct/len(preds),wilson_95_interval=wilson(correct,len(preds)))
report=dict(status='passed',adapter_tensor_count=len(weights),adapter_parameter_count=sum(t.numel() for t in weights.values()),
            adapter_all_finite=True,nonzero_lora_B_matrices=len(b_weights),
            parameter_update_evidence='All saved LoRA B matrices are nonzero, whereas PEFT default init_lora_weights=True initializes them to zero.',
            optimizer_update=state['update'],epoch=state['epoch'],next_batch_in_epoch=state['next_batch_in_epoch'],
            training_patient_exposures=len(seen),unique_training_patients_seen=len(set(seen)),eligible_training_patients=len(rows),
            synchronized_rank_weights='Not separately checksummed during original training; standard four-rank DDP gradient synchronization was used. Four rank RNG states are present. No post-hoc loading check is represented as historical training-rank verification.',
            files=files,heldout_counts_and_intervals=summary,
            interpretation='These are weak-reference binary report-presence results on a balanced convenience sample, not medical diagnostic accuracy or independent clinical validation.')
(ROOT/'results/llm_pilot/artifact_verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
