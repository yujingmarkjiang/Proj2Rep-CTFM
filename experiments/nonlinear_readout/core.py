"""Support-only fitting and portable prediction for constrained nonlinear residual readouts."""
import hashlib
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('legacy_acquisition_adapter_train', ROOT/'experiments/acquisition_adapter/train.py')
legacy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(legacy)
WIDTHS = (16,64)
CHECKPOINTS = (100,400)
STEPS = 400


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def cv_fold_split(ids):
    ids = list(ids)
    if ids != sorted(ids) or len(ids) != len(set(ids)) or len(ids)<5:
        raise ValueError('Expected sorted unique patient IDs, at least five')
    return [([i for i in range(len(ids)) if i%5!=f], [i for i in range(len(ids)) if i%5==f]) for f in range(5)]


def normalization(samples):
    center,bias,scale,_ = legacy.ridge_path(samples,[None])
    return center,bias,scale


class Residual(nn.Module):
    def __init__(self,dim,width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,width),nn.SiLU(),nn.Linear(width,dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,z):
        return 3*torch.tanh(self.net(z.clamp(-20,20))/3)


def fit_neural(samples,width,steps=STEPS,checkpoints=CHECKPOINTS,seed=20261203):
    if steps>STEPS or steps<1 or any(k>steps or k<1 for k in checkpoints):
        raise ValueError('Updates must respect the fixed400-step limit')
    torch.manual_seed(seed)
    center,bias,scale = normalization(samples)
    device=samples[0][0].device
    x,y=[torch.cat(items).float() for items in zip(*samples)]
    weights=torch.cat([torch.full((len(a),),1/(len(samples)*len(a)),device=device) for a,_ in samples])
    center,bias,scale=[a.float() for a in (center,bias,scale)]
    z=(x-center)/scale
    target=(y-x-bias)/scale
    net=Residual(x.shape[1],width).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=0.005,weight_decay=0.001)
    saved={}
    for step in range(1,steps+1):
        for group in opt.param_groups:
            group['lr']=0.005*(1+math.cos(math.pi*(step-1)/STEPS))/2
        opt.zero_grad(set_to_none=True)
        correction=net(z)
        loss=(((correction-target).square().mean(1)+0.01*correction.square().mean(1))*weights).sum()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.0)
        opt.step()
        if step in checkpoints:
            saved[step]={'kind':'neural','width':width,'steps':step,'center':center.detach().cpu().clone(),'bias':bias.detach().cpu().clone(),'scale':scale.detach().cpu().clone(),'state':{k:v.detach().cpu().clone() for k,v in net.state_dict().items()}}
    return saved


def predict_model(model,features):
    x=torch.as_tensor(np.asarray(features),dtype=torch.float32)
    if x.ndim!=2 or len(x)==0 or not torch.isfinite(x).all():
        raise ValueError('Expected finite nonempty feature matrix')
    with torch.no_grad():
        if model['kind']=='identity':
            out=x
        elif model['kind']=='linear':
            out=x+model['bias']+(x-model['center'])@model['matrix']
        elif model['kind']=='neural':
            net=Residual(x.shape[1],model['width'])
            net.load_state_dict(model['state'])
            net.eval()
            out=x+model['bias']+model['scale']*net((x-model['center'])/model['scale'])
        else:
            raise ValueError('Unknown readout kind')
    if not torch.isfinite(out).all():
        raise ValueError('Nonfinite prediction')
    return out.numpy()


def predict(head,features,stride,variant='selected'):
    return predict_model(head['modes'][str(stride)][variant],features)


def linear_model(center,bias,matrix):
    return {'kind':'linear','center':center.float().cpu(),'bias':bias.float().cpu(),'matrix':matrix.float().cpu()}


def select_recipe(losses,legacy_index):
    scores=np.asarray(losses).mean(axis=1)
    best=int(scores.argmin())
    selected=best if scores[best] < 0.99*scores[legacy_index] else legacy_index
    return selected,scores


def fit_mode(samples,ids,seed,legacy_history):
    n=len(samples)
    names=['identity','offset','ridge_0.1','ridge_1.0','ridge_10.0','ridge_100.0']+[f'neural_{w}_{k}' for w in WIDTHS for k in CHECKPOINTS]
    losses=np.full((len(names),n),np.nan)
    neural_configs={f'neural_{w}_{k}':(w,k) for w in WIDTHS for k in CHECKPOINTS}
    for fold,(fit_ix,val_ix) in enumerate(cv_fold_split(ids)):
        train=[samples[i] for i in fit_ix]
        center,bias,scale,matrices=legacy.ridge_path(train,legacy.PENALTIES)
        for i in val_ix:
            x,y=samples[i]
            predictions=[x,x+bias]+[x+bias+(x-center)@m for m in matrices[:-1]]
            for k,pred in enumerate(predictions):
                losses[k,i]=((pred-y)/scale).square().mean().item()
        for width in WIDTHS:
            models=fit_neural(train,width,seed=seed+fold*100+width)
            for checkpoint,model in models.items():
                k=names.index(f'neural_{width}_{checkpoint}')
                for i in val_ix:
                    x,y=samples[i]
                    pred=torch.as_tensor(predict_model(model,x.cpu().numpy()),device=x.device,dtype=y.dtype)
                    losses[k,i]=((pred-y)/scale).square().mean().item()
    if not np.isfinite(losses).all():
        raise ValueError('Incomplete grouped CV')
    old_scores=np.asarray(legacy_history['grouped_cv_mse'])
    recomputed=np.array([losses[names.index(f'ridge_{p}')].mean() if p is not None else losses[1].mean() for p in legacy.PENALTIES])
    np.testing.assert_allclose(recomputed,old_scores,atol=1e-8,rtol=1e-6)
    old_best=int(old_scores.argmin())
    baseline_index=1 if legacy.PENALTIES[old_best] is None else names.index(f'ridge_{legacy.PENALTIES[old_best]}')
    selected,scores=select_recipe(losses,baseline_index)
    nonlinear=min(neural_configs,key=lambda name:scores[names.index(name)])
    to_fit=set([names[selected],nonlinear])
    fitted={}
    for name in sorted(to_fit):
        if name=='identity':
            fitted[name]={'kind':'identity'}
        elif name.startswith('neural'):
            width,steps=neural_configs[name]
            fitted[name]=fit_neural(samples,width,steps=steps,checkpoints=(steps,),seed=seed+500+width)[steps]
        else:
            penalty=None if name=='offset' else float(name.split('_')[1])
            center,bias,_,matrices=legacy.ridge_path(samples,[penalty])
            fitted[name]=linear_model(center,bias,matrices[0])
    return {'selected':fitted[names[selected]],'nonlinear':fitted[nonlinear],'validation':{'patients':ids,'candidate_names':names,'per_patient_mse':losses.tolist(),'mean_mse':scores.tolist(),'selected':names[selected],'best_neural':nonlinear,'published_baseline':names[baseline_index],'relative_improvement_threshold':0.01}}
