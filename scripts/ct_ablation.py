#!/usr/bin/env python3
"""Post-hoc technical diagnostic; does not select or change the primary model."""
import json
import numpy as np
import torch
from safetensors.torch import load_file
from ct_pilot import ROOT,RESULT,CKPT,load_model,eval_embeddings,get_arrays,metrics,write_json,sha256

torch.set_num_threads(4)
manifest=json.loads((RESULT/'manifest.json').read_text());records=manifest['records'];arrays=get_arrays(records)
teacher=np.load(RESULT/'teacher_embeddings.npy')
primary=json.loads((RESULT/'evaluation.json').read_text())
base=load_file(ROOT/'models/pretrained/ct_fm/model.safetensors')
saved=torch.load(CKPT/'best.pt',map_location='cpu',weights_only=True)
adapted=saved['state_dict']
buffers=[k for k in base if k.endswith(('running_mean','running_var','num_batches_tracked'))]
arms={
    'adapted_weights_original_bn':{k:(base[k] if k in buffers else adapted[k]) for k in base},
    'original_weights_adapted_bn':{k:(adapted[k] if k in buffers else base[k]) for k in base},
}
results={s:dict(original=primary['metrics'][s]['baseline'],primary_selected_adaptation=primary['metrics'][s]['adapted']) for s in ['validation','test']}
for arm,state in arms.items():
    model=load_model('cuda:0');model.load_state_dict(state,strict=True)
    for split in results:
        idx=[i for i,r in enumerate(records) if r['split']==split]
        features=eval_embeddings(model,arrays[idx],'cuda:0')
        results[split][arm]=metrics(features,[records[i] for i in idx],teacher[idx])
    del model;torch.cuda.empty_cache()
report=dict(status='posthoc_diagnostic_completed',purpose='Examine weight/BatchNorm buffer sensitivity after the locked primary technical evaluation; no retraining or checkpoint reselection.',
    selected_checkpoint_sha256=sha256(CKPT/'best.pt'),selected_step=saved['step'],batchnorm_buffer_tensors=len(buffers),
    primary_checkpoint_unchanged=True,metrics=results,
    limitations=['These are repeated diagnostics on the already evaluated public technical holdout, not independent test results.','Weight and BatchNorm effects interact nonlinearly; these counterfactual parameter combinations do not yield an additive or clinical causal decomposition.','Adapted BatchNorm buffers are rank0 local running statistics.','Future freeze-BN versus synchronized-BN experiments must be planned and selected on development data before a new held-out evaluation.'])
write_json(RESULT/'posthoc_bn_ablation.json',report)
print(json.dumps(report,indent=2),flush=True)
