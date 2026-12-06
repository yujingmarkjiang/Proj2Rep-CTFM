#!/usr/bin/env python3
'Strict-load CT-FM and run a real CT patch as an engineering smoke check.'
import argparse,csv,json,pathlib,time
import nibabel as nib
import numpy as np
import pydicom
import torch
import monai
from monai.networks.nets.segresnet_ds import SegResEncoder
from safetensors.torch import load_file

ROOT=pathlib.Path(__file__).resolve().parents[1]

def load_rider():
    with (ROOT/'data/manifests/rider_lung_ct_selection.csv').open() as f:
        rows=list(csv.DictReader(f))
    rejected=[]
    for row in rows:
        folder=ROOT/'data/raw/public/rider_lung_ct'/row['PatientID']/row['StudyInstanceUID']/('CT_'+row['SeriesInstanceUID'])
        paths=sorted(folder.glob('*.dcm'))
        if len(paths)==int(row['instanceCount']) and len(paths)>=64:
            headers=[pydicom.dcmread(p,stop_before_pixels=True) for p in paths]
            reference_iop=np.asarray(headers[0].ImageOrientationPatient,dtype=float)
            normal=np.cross(reference_iop[:3],reference_iop[3:])
            positions=np.sort([np.dot(np.asarray(s.ImagePositionPatient,dtype=float),normal) for s in headers])
            deltas=np.diff(positions);median=float(np.median(deltas))
            if median<=0 or not np.allclose(deltas,median,rtol=0.02,atol=0.02):
                rejected.append(dict(series_instance_uid=row['SeriesInstanceUID'],reason='Duplicate or irregular slice positions',slice_spacing_values_mm=np.unique(np.round(deltas,5)).tolist()))
                continue
            break
    else:raise RuntimeError('No complete suitable RIDER CT series found')
    slices=[pydicom.dcmread(p) for p in paths]
    reference=slices[0]
    iop=np.asarray(reference.ImageOrientationPatient,dtype=float)
    direction_col,direction_row=iop[:3],iop[3:]
    normal=np.cross(direction_col,direction_row)
    if any(not np.allclose(np.asarray(s.ImageOrientationPatient,dtype=float),iop,atol=1e-5) for s in slices):
        raise ValueError('Varying slice orientation')
    slices.sort(key=lambda s:float(np.dot(np.asarray(s.ImagePositionPatient,dtype=float),normal)))
    locations=np.asarray([np.dot(np.asarray(s.ImagePositionPatient,dtype=float),normal) for s in slices])
    delta=np.diff(locations);dz=float(np.median(delta))
    if dz<=0 or not np.allclose(delta,dz,rtol=0.02,atol=0.02):raise ValueError('Duplicate or irregular CT slice positions')
    arrays=[]
    for s in slices:
        px=s.pixel_array.astype(np.float32)
        arrays.append(px*float(s.get('RescaleSlope',1))+float(s.get('RescaleIntercept',0)))
    
    volume=np.stack(arrays,axis=-1).transpose(1,0,2)
    affine_lps=np.eye(4)
    spacing=np.asarray(slices[0].PixelSpacing,dtype=float)
    affine_lps[:3,0]=direction_col*spacing[1]
    affine_lps[:3,1]=direction_row*spacing[0]
    affine_lps[:3,2]=normal*dz
    affine_lps[:3,3]=np.asarray(slices[0].ImagePositionPatient,dtype=float)
    affine=np.diag([-1.,-1.,1.,1.])@affine_lps
    original=nib.orientations.io_orientation(affine)
    target=nib.orientations.axcodes2ornt(('S','P','L'))
    transform=nib.orientations.ornt_transform(original,target)
    oriented=nib.orientations.apply_orientation(volume,transform)
    new_affine=affine@nib.orientations.inv_ornt_aff(transform,volume.shape)
    return oriented,new_affine,row,len(paths),rejected

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cuda:0');args=parser.parse_args()
    config=json.loads((ROOT/'metadata/models_sources/ct_fm/config.json').read_text())
    model=SegResEncoder(**config)
    keys=model.load_state_dict(load_file(ROOT/'models/pretrained/ct_fm/model.safetensors'),strict=True)
    hu,affine,row,count,rejected=load_rider()
    
    mid=hu.shape[0]//2;plane=hu[mid]
    mask=(plane>-950)&(plane<-450)
    p,l=np.indices(plane.shape)
    mask&=(p>plane.shape[0]*.2)&(p<plane.shape[0]*.8)&(l>plane.shape[1]*.15)&(l<plane.shape[1]*.45)
    coords=np.argwhere(mask)
    if len(coords)<100:raise ValueError('Cannot identify a lung-containing engineering patch')
    center=[mid,*np.median(coords,axis=0).astype(int).tolist()]
    half=32
    padded=np.pad(hu,[(half,half)]*3,constant_values=-1024)
    patch=padded[center[0]:center[0]+64,center[1]:center[1]+64,center[2]:center[2]+64].copy()
    if patch.shape!=(64,64,64):raise ValueError('Unexpected patch dimensions')
    x=torch.from_numpy(np.clip((patch+1024)/3072,0,1)).float()[None,None].to(args.device)
    model=model.eval().to(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)
    timings=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        model(x)  
        for _ in range(3):
            torch.cuda.synchronize(args.device);start=time.perf_counter()
            features=model(x);torch.cuda.synchronize(args.device)
            timings.append(time.perf_counter()-start)
        embedding=torch.nn.functional.adaptive_avg_pool3d(features[-1].float(),1).flatten().cpu().numpy()
    if embedding.shape!=(512,) or not np.isfinite(embedding).all():raise ValueError('Invalid CT-FM embedding')
    out=ROOT/'results/model_smoke/ct_fm_patch_embedding.npy';out.parent.mkdir(parents=True,exist_ok=True);np.save(out,embedding)
    report=dict(status='engineering_smoke_passed',clinical_use='research_only_not_a_diagnostic_prediction',
                checkpoint='models/pretrained/ct_fm/model.safetensors',strict_load=str(keys),
                torch=torch.__version__,monai=monai.__version__,device=args.device,gpu=torch.cuda.get_device_name(args.device),
                public_collection='rider_lung_ct',patient_id=row['PatientID'],series_instance_uid=row['SeriesInstanceUID'],
                dicom_instances=count,ct_shape=list(hu.shape),orientation='SPL',spacing_mm=nib.affines.voxel_sizes(affine).tolist(),rejected_candidates=rejected,
                patch_shape=list(patch.shape),patch_center_voxels=center,patch_hu_min=float(patch.min()),patch_hu_max=float(patch.max()),
                preprocessing='DICOM per-slice slope/intercept; geometry validated; LPS-to-RAS affine; reorient SPL; native spacing; deterministic lung-containing 64-cube patch; clip HU[-1024,2048] and scale[0,1]. No whole-volume clinical preprocessing validation.',
                output_shape=list(embedding.shape),all_finite=True,latency_seconds=timings,
                mean_patch_latency_seconds=float(np.mean(timings)),peak_allocated_gpu_bytes=torch.cuda.max_memory_allocated(args.device),
                embedding_path=str(out.relative_to(ROOT)),limitations=['Patch smoke test only; full-volume inference, clinical performance, treatment benefit and external validation were not tested.','RIDER is engineering-only; foundation-pretraining overlap must be resolved for independent evaluation.'])
    (ROOT/'metadata/model_ctfm_smoke.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
