#!/usr/bin/env python3
"""Research-only RIDER reconstruction-pair CT-FM adaptation; no clinical output."""
import argparse, csv, hashlib, itertools, json, os, pathlib, random, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/processed/ct_pilot'
RESULT = ROOT / 'results/ct_pilot'
CKPT = ROOT / 'checkpoints/ct_pilot'

def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n'); tmp.replace(path)

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()

def folder(row):
    return ROOT/'data/raw/public/rider_lung_ct'/row['PatientID']/row['StudyInstanceUID']/('CT_'+row['SeriesInstanceUID'])

def read_volume(row):
    import pydicom
    paths = sorted(folder(row).glob('*.dcm'))
    heads = [(p, pydicom.dcmread(p, stop_before_pixels=True)) for p in paths]
    ref = heads[0][1]; iop = np.asarray(ref.ImageOrientationPatient, float)
    if not np.allclose(iop, [1,0,0,0,1,0], atol=1e-4): raise ValueError('noncanonical axial geometry')
    ps = np.asarray(ref.PixelSpacing, float)
    for _, d in heads:
        if not np.allclose(d.ImageOrientationPatient, iop, atol=1e-4): raise ValueError('varying orientation')
        if not np.allclose(d.PixelSpacing, ps, atol=1e-4): raise ValueError('varying pixel spacing')
        if int(d.Rows)!=int(ref.Rows) or int(d.Columns)!=int(ref.Columns): raise ValueError('varying matrix')
    heads.sort(key=lambda a: float(a[1].ImagePositionPatient[2]))
    zs = np.asarray([float(d.ImagePositionPatient[2]) for _,d in heads]); dz = float(np.median(np.diff(zs)))
    if dz<=0 or not np.allclose(np.diff(zs), dz, atol=.02, rtol=.02): raise ValueError('duplicate or irregular slice positions')
    origins = np.asarray([d.ImagePositionPatient[:2] for _,d in heads], float)
    if not np.allclose(origins, origins[0], atol=.02): raise ValueError('gantry tilt or changing in-plane origin')
    arrays=[]
    for p,d in heads:
        a=pydicom.dcmread(p).pixel_array.astype(np.float32)
        arrays.append(a*float(d.get('RescaleSlope',1))+float(d.get('RescaleIntercept',0)))
    vol=np.stack(arrays)
    origin=np.array([zs[0], origins[0,1], origins[0,0]])
    spacing=np.array([dz,ps[0],ps[1]])
    hi=origin+spacing*(np.array(vol.shape)-1)
    return vol,origin,spacing,hi

def process_patient(task):
    from scipy.ndimage import map_coordinates
    patient, groups, size = task; accepted=[]; rejected=[]
    for group_idx, candidates in enumerate(groups):
        
        success=False
        for a,b in candidates[:8]:
            try:
                va,oa,sa,ha=read_volume(a); vb,ob,sb,hb=read_volume(b)
                lo=np.maximum(oa,ob); hi=np.minimum(ha,hb); extent=hi-lo
                if min(extent[1:])<200 or extent[0]<120: raise ValueError('insufficient common thoracic coverage')
                coords=np.meshgrid(*[np.linspace(lo[k],hi[k],size,dtype=np.float32) for k in range(3)],indexing='ij')
                patches=[]
                for vol,origin,spacing in [(va,oa,sa),(vb,ob,sb)]:
                    idx=np.stack([(coords[k]-origin[k])/spacing[k] for k in range(3)])
                    hu=map_coordinates(vol,idx,order=1,mode='constant',cval=-1024,prefilter=False)
                    patches.append(np.clip((hu+1024)/3072,0,1).astype(np.float16))
                del va,vb
                if np.array_equal(patches[0],patches[1]): raise ValueError('identical resampled pixels')
                name=f'{patient}_{group_idx:02d}.npz'; path=CACHE/name
                np.savez_compressed(path,a=patches[0],b=patches[1])
                rec=dict(patient_id=patient,cache=str(path.relative_to(ROOT)),series_a=a['SeriesInstanceUID'],series_b=b['SeriesInstanceUID'],study_uid=a['StudyInstanceUID'],acquisition_key=a['_acquisition_key'],kernel_a=a['_kernel'],kernel_b=b['_kernel'],thickness_a=a['_thickness'],thickness_b=b['_thickness'],physical_grid_extent_mm=extent.tolist(),grid_spacing_mm=(extent/(size-1)).tolist(),orientation='SPL',shape=[size]*3,sha256=sha256(path),pair_type='same_acquisition_reconstruction')
                accepted.append(rec); success=True; break
            except Exception as e:
                rejected.append(dict(patient_id=patient,series_a=a['SeriesInstanceUID'],series_b=b['SeriesInstanceUID'],reason=str(e)))
        if not success: rejected.append(dict(patient_id=patient,reason='no usable pair in acquisition group'))
    return accepted,rejected

def prepare(args):
    import pydicom
    CACHE.mkdir(parents=True,exist_ok=True); RESULT.mkdir(parents=True,exist_ok=True)
    rows=list(csv.DictReader((ROOT/'data/manifests/rider_lung_ct_selection.csv').open()))
    groups={};rejections=[]
    for row in rows:
        if int(row['instanceCount'])<40: rejections.append(dict(series=row['SeriesInstanceUID'],reason='fewer than40instances'));continue
        paths=sorted(folder(row).glob('*.dcm'))
        if len(paths)!=int(row['instanceCount']): rejections.append(dict(series=row['SeriesInstanceUID'],reason='incomplete download'));continue
        try:
            d=pydicom.dcmread(paths[0],stop_before_pixels=True)
            if 'LOCALIZER' in str(d.get('ImageType','')).upper(): raise ValueError('localizer')
            if not np.allclose(np.asarray(d.ImageOrientationPatient,float),[1,0,0,0,1,0],atol=1e-4): raise ValueError('unsupported axial orientation')
            acquisition=[str(d.get(k,'')) for k in ['AcquisitionDate','AcquisitionTime','FrameOfReferenceUID']]
            if not all(acquisition): raise ValueError('missing acquisition date/time/frame metadata')
            row['_acquisition_key']=acquisition;row['_kernel']=str(d.get('ConvolutionKernel',''));row['_thickness']=float(d.get('SliceThickness',999))
            if not row['_kernel'] or row['_thickness']>5.1: raise ValueError('missing kernel or excessively thick slices')
            key=(row['PatientID'],row['StudyInstanceUID'],*acquisition)
            groups.setdefault(key,[]).append(row)
        except Exception as e: rejections.append(dict(series=row['SeriesInstanceUID'],reason=str(e)))
    bypatient={}
    for key,rr in sorted(groups.items()):
        pairs=[(a,b) for a,b in itertools.combinations(rr,2) if a['_kernel']!=b['_kernel']]
        pairs.sort(key=lambda ab:(max(ab[0]['_thickness'],ab[1]['_thickness']),abs(ab[0]['_thickness']-ab[1]['_thickness']),ab[0]['SeriesInstanceUID']))
        if pairs: bypatient.setdefault(key[0],[]).append(pairs)
    tasks=[(p,g[:args.max_pairs],args.size) for p,g in sorted(bypatient.items())]
    records=[]
    print(json.dumps(dict(event='prepare_start',candidate_patients=len(tasks),candidate_acquisition_groups=sum(len(t[1]) for t in tasks))),flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        future={pool.submit(process_patient,t):t[0] for t in tasks}
        for f in as_completed(future):
            good,bad=f.result();records.extend(good);rejections.extend(bad)
            print(json.dumps(dict(event='patient_prepared',patient=future[f],accepted_pairs=len(good),finished_patients=len({r['patient_id'] for r in records}))),flush=True)
    patients=sorted({r['patient_id'] for r in records});random.Random(args.seed).shuffle(patients)
    if len(patients)<15: raise RuntimeError(f'Only{len(patients)}valid-pair patients: insufficient for pilot partitions')
    ntest=max(3,round(len(patients)*.2));nval=max(3,round(len(patients)*.2))
    split={p:('test' if i<ntest else 'validation' if i<ntest+nval else 'train') for i,p in enumerate(patients)}
    for r in records:r['split']=split[r['patient_id']]
    records.sort(key=lambda r:(r['patient_id'],r['cache']))
    manifest=dict(seed=args.seed,records=records,patient_split=split,patient_counts={s:sum(v==s for v in split.values()) for s in ['train','validation','test']},rejections=rejections,limitations=['Public adaptation holdout; foundation pretraining overlap possible.','Same-acquisition reconstruction invariance only; no independent retest or disease endpoint validation.','Whole-thorax common physical grid resampled to small64cube engineering resolution; no early-lesion sensitivity claim.'])
    write_json(RESULT/'manifest.json',manifest)
    print(json.dumps(dict(event='prepare_complete',pairs=len(records),patient_counts=manifest['patient_counts'],cache_bytes=sum((ROOT/r['cache']).stat().st_size for r in records))),flush=True)

def load_model(device):
    import torch
    from monai.networks.nets.segresnet_ds import SegResEncoder
    from safetensors.torch import load_file
    model=SegResEncoder(**json.loads((ROOT/'metadata/models_sources/ct_fm/config.json').read_text()))
    model.load_state_dict(load_file(ROOT/'models/pretrained/ct_fm/model.safetensors'),strict=True)
    return model.to(device)

def embedding(model,x):
    import torch
    with torch.autocast('cuda',dtype=torch.bfloat16): y=model(x)[-1]
    return y.float().mean(dim=(2,3,4))

def get_arrays(records):
    arrays=[]
    for r in records:
        with np.load(ROOT/r['cache']) as d: arrays.append(np.stack([d['a'],d['b']]))
    return np.stack(arrays).astype(np.float32)

def eval_embeddings(model,arrays,device,batch=4):
    import torch
    model.eval();out=[]
    flat=arrays.reshape(-1,1,*arrays.shape[-3:])
    with torch.inference_mode():
        for start in range(0,len(flat),batch):out.append(embedding(model,torch.from_numpy(flat[start:start+batch]).to(device)).cpu().numpy())
    return np.concatenate(out).reshape(len(arrays),2,-1)

def metrics(features,records,teacher=None):
    norm=features/np.maximum(np.linalg.norm(features,axis=-1,keepdims=True),1e-12)
    patient_ids=sorted({r['patient_id'] for r in records})
    grouped=np.stack([features[[i for i,r in enumerate(records) if r['patient_id']==p]].mean(axis=0) for p in patient_ids])
    gn=grouped/np.maximum(np.linalg.norm(grouped,axis=-1,keepdims=True),1e-12)
    pair=1-(norm[:,0]*norm[:,1]).sum(-1)
    perpatient=np.asarray([pair[[i for i,r in enumerate(records) if r['patient_id']==p]].mean() for p in patient_ids])
    reference=gn[:,0];between=1-reference@reference.T;other=~np.eye(len(patient_ids),dtype=bool)
    centered=grouped.mean(1)-grouped.mean(axis=(0,1));sing=np.linalg.svd(centered,compute_uv=False);eig=sing**2
    prob=eig/max(eig.sum(),1e-12);rank=float(np.exp(-(prob*np.log(np.maximum(prob,1e-30))).sum()))
    sims=gn[:,0]@gn[:,1].T;order=np.argsort(-sims,axis=1);ranks=np.asarray([np.where(order[i]==i)[0][0]+1 for i in range(len(patient_ids))])
    rng=np.random.default_rng(20261114);boot=np.asarray([rng.choice(perpatient,size=len(perpatient),replace=True).mean() for _ in range(300)])
    out=dict(patients=len(patient_ids),pairs=len(records),pair_cosine_distance_mean=float(perpatient.mean()),pair_cosine_distance_ci95=np.quantile(boot,[.025,.975]).tolist(),between_patient_cosine_distance_mean=float(between[other].mean()),pair_to_between_ratio=float(perpatient.mean()/max(between[other].mean(),1e-12)),between_patient_feature_variance=float(np.var(grouped.mean(1),axis=0,ddof=1).mean()),effective_rank=rank,effective_rank_ceiling=min(features.shape[-1],len(patient_ids)-1),recall_at_1=float((ranks==1).mean()),recall_at_5=float((ranks<=5).mean()),mean_reciprocal_rank=float((1/ranks).mean()),per_patient_pair_drift=dict(zip(patient_ids,perpatient.tolist())))
    if teacher is not None:
        tn=teacher/np.maximum(np.linalg.norm(teacher,axis=-1,keepdims=True),1e-12)
        out['mean_cosine_distance_to_original_features']=float((1-(tn*norm).sum(-1)).mean())
    return out

def baseline(args):
    import torch
    torch.set_num_threads(4);manifest=json.loads((RESULT/'manifest.json').read_text());records=manifest['records']
    arrays=get_arrays(records);model=load_model('cuda:0').eval();features=eval_embeddings(model,arrays,'cuda:0')
    np.save(RESULT/'teacher_embeddings.npy',features)
    reports={}
    for split in ['train','validation','test']:
        idx=[i for i,r in enumerate(records) if r['split']==split]
        reports[split]=metrics(features[idx],[records[i] for i in idx])
    write_json(RESULT/'baseline_metrics.json',reports)
    print(json.dumps(dict(event='baseline_complete',metrics=reports)),flush=True)

def train(args):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.distributed.nn.functional import all_gather
    import torch.nn.functional as F
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(local);device=f'cuda:{local}';torch.set_num_threads(2)
    dist.init_process_group('nccl');torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    manifest=json.loads((RESULT/'manifest.json').read_text());records=manifest['records'];arrays=get_arrays(records);teacher=np.load(RESULT/'teacher_embeddings.npy')
    train_idx=np.asarray([i for i,r in enumerate(records) if r['split']=='train']);val_idx=np.asarray([i for i,r in enumerate(records) if r['split']=='validation'])
    train_patients=sorted({records[i]['patient_id'] for i in train_idx});by_patient={p:[int(i) for i in train_idx if records[i]['patient_id']==p] for p in train_patients}
    student=load_model(device)
    for p in student.parameters():p.requires_grad_(False)
    for p in student.layers[-1].parameters():p.requires_grad_(True)
    trained=[n for n,p in student.named_parameters() if p.requires_grad]
    ddp=DistributedDataParallel(student,device_ids=[local],broadcast_buffers=False)
    opt=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=args.lr,weight_decay=.01)
    base_std=torch.from_numpy(teacher[train_idx].reshape(-1,512).std(0)).to(device)
    stdscale=base_std.square().mean().clamp_min(1e-8)
    base_val=json.loads((RESULT/'baseline_metrics.json').read_text())['validation'];best=float('inf');beststep=None
    CKPT.mkdir(parents=True,exist_ok=True)
    config=dict(seed=args.seed,updates=args.updates,lr=args.lr,global_pair_batch=world*args.local_batch,world_size=world,local_batch=args.local_batch,trainable_names=trained,trainable_parameters=sum(p.numel() for p in student.parameters() if p.requires_grad),base_checkpoint_sha256=sha256(ROOT/'models/pretrained/ct_fm/model.safetensors'),manifest_sha256=sha256(RESULT/'manifest.json'),objective='paired cosine +1.0teacher normalized feature distance +0.1relative variance guard',clinical_use='research_only',pretraining_overlap='possible_public_IDC_overlap;not_external_validation',torch=str(torch.__version__))
    if rank==0:write_json(ROOT/'configs/ct_pilot_run.json',config)
    start=time.monotonic();logs=[]
    for step in range(1,args.updates+1):
        ddp.eval();student.layers[-1].train();rng=np.random.default_rng(args.seed+step)
        chosen=rng.choice(train_patients,size=min(len(train_patients),world*args.local_batch),replace=False).tolist()
        while len(chosen)<world*args.local_batch:chosen+=chosen[:world*args.local_batch-len(chosen)]
        picked=[int(rng.choice(by_patient[p])) for p in chosen]
        idx=picked[rank*args.local_batch:(rank+1)*args.local_batch]
        x=torch.from_numpy(arrays[idx].reshape(-1,1,*arrays.shape[-3:])).to(device)
        target=torch.from_numpy(teacher[idx].reshape(-1,512)).to(device)
        opt.zero_grad(set_to_none=True);z=embedding(ddp,x);zn=F.normalize(z,dim=-1);tn=F.normalize(target,dim=-1)
        pair=(1-(zn[0::2]*zn[1::2]).sum(-1)).mean()
        anchor=(zn-tn).square().sum(-1).mean()
        global_z=torch.cat(all_gather(z),dim=0)
        var=F.relu(.5*base_std-torch.sqrt(global_z.var(0,unbiased=False)+1e-8)).square().mean()/stdscale
        loss=pair+anchor+.1*var;loss.backward();torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad],1.0);opt.step()
        scalars=torch.stack([loss.detach(),pair.detach(),anchor.detach(),var.detach()]);dist.all_reduce(scalars);scalars/=world
        if rank==0:
            rec=dict(step=step,loss=float(scalars[0]),pair=float(scalars[1]),teacher_anchor=float(scalars[2]),variance_penalty=float(scalars[3]),elapsed_seconds=time.monotonic()-start)
            logs.append(rec)
            if step==1 or step%10==0:
                print(json.dumps(dict(event='training_progress',**rec)),flush=True);write_json(RESULT/'heartbeat.json',rec)
        if step%args.validate_every==0 or step==args.updates:
            dist.barrier()
            if rank==0:
                feats=eval_embeddings(student,arrays[val_idx],device);mr=metrics(feats,[records[i] for i in val_idx],teacher[val_idx])
                ratio=mr['between_patient_feature_variance']/max(base_val['between_patient_feature_variance'],1e-12)
                eligible=ratio>=.8 and mr['between_patient_cosine_distance_mean']>=.8*base_val['between_patient_cosine_distance_mean']
                print(json.dumps(dict(event='validation',step=step,variance_retention_ratio=ratio,eligible=eligible,metrics=mr)),flush=True)
                logs[-1]['validation']=mr;logs[-1]['variance_retention_ratio']=ratio;logs[-1]['eligible_for_selection']=eligible
                if eligible and mr['pair_cosine_distance_mean']<best:
                    best=mr['pair_cosine_distance_mean'];beststep=step
                    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in student.state_dict().items()},config=config,step=step,validation=mr),CKPT/'best.pt')
                write_json(RESULT/'training_log.json',logs)
            dist.barrier()
    if rank==0:
        torch.save(dict(state_dict={k:v.detach().cpu() for k,v in student.state_dict().items()},config=config,step=args.updates),CKPT/'final.pt')
        write_json(RESULT/'training_summary.json',dict(status='completed',updates=args.updates,elapsed_seconds=time.monotonic()-start,best_step=beststep,best_validation_pair_drift=best if np.isfinite(best) else None,config=config))
    dist.barrier();dist.destroy_process_group()

def evaluate(args):
    import torch
    torch.set_num_threads(4);manifest=json.loads((RESULT/'manifest.json').read_text());records=manifest['records'];arrays=get_arrays(records);teacher=np.load(RESULT/'teacher_embeddings.npy')
    checkpoint=CKPT/'best.pt'
    if not checkpoint.exists():raise RuntimeError('No validation-eligible adapted checkpoint; final checkpoint cannot be substituted post hoc')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True);model=load_model('cuda:0');model.load_state_dict(saved['state_dict'],strict=True)
    results={}
    for split in ['validation','test']:
        idx=[i for i,r in enumerate(records) if r['split']==split];features=eval_embeddings(model,arrays[idx],'cuda:0')
        np.save(RESULT/f'adapted_{split}_embeddings.npy',features)
        results[split]=dict(baseline=metrics(teacher[idx],[records[i] for i in idx]),adapted=metrics(features,[records[i] for i in idx],teacher[idx]))
    report=dict(status='completed_research_engineering_pilot',checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=sha256(checkpoint),selected_step=saved['step'],metrics=results,limitations=manifest['limitations']+['Only32or fewerindependentRIDERpatients;not a clinicalbenchmark.','No pathologylabels,earlydiagnosislabels,treatmentoutcomes or individualcounterfactualvalidation.','Small64cubephysicalresampling can remove earlylesion detail.','Teacherfeaturepreservation and identityretrieval cannot establish pathology preservation.'])
    write_json(RESULT/'evaluation.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','baseline','train','evaluate']);p.add_argument('--seed',type=int,default=20261114);p.add_argument('--size',type=int,default=64);p.add_argument('--max-pairs',type=int,default=2);p.add_argument('--updates',type=int,default=160);p.add_argument('--validate-every',type=int,default=40);p.add_argument('--local-batch',type=int,default=2);p.add_argument('--lr',type=float,default=2e-5)
    args=p.parse_args();globals()[args.command](args)
