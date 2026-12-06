#!/usr/bin/env python3
"""Safely inspect checkpoint structure without executing publisher code."""
import argparse, hashlib, json, math, pathlib, struct, time

ROOT = pathlib.Path(__file__).resolve().parents[1]

def inspect_safetensors(path):
    with path.open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0]
        if size>100_000_000: raise ValueError('Implausible safetensors header size')
        header=json.loads(f.read(size))
    n=0;count=0; examples=[]; ranges=[]
    for key,value in header.items():
        if key=='__metadata__': continue
        start,end=value['data_offsets']
        if not (0<=start<=end<=path.stat().st_size-8-size):raise ValueError('Invalid tensor data offsets')
        shape=value['shape'];n+=math.prod(shape);count+=1;ranges.append((start,end))
        if len(examples)<12:examples.append(dict(key=key,shape=shape,dtype=value['dtype']))
    ranges.sort()
    if any(b>c for (a,b),(c,d) in zip(ranges,ranges[1:])):raise ValueError('Overlapping tensor data offsets')
    return dict(validation='safetensors_header_and_offsets_verified',tensor_count=count,tensor_elements=n,examples=examples,
                limitation='Header integrity does not establish architecture compatibility or clinical validity.')

def inspect_torch(path):
    import torch
    try:
        data=torch.load(path,map_location='cpu',weights_only=True)
    except Exception as exc:
        result=dict(validation='safe_load_failed',error=f'{type(exc).__name__}: {exc}')
        if hasattr(torch.serialization,'get_unsafe_globals_in_checkpoint'):
            try:result['unsafe_globals']=torch.serialization.get_unsafe_globals_in_checkpoint(path)
            except Exception as other:result['unsafe_globals_error']=str(other)
        return result
    seen=set();summary=dict(tensor_count=0,tensor_elements=0,nonfinite_tensor_count=0,examples=[])
    def visit(obj,prefix=''):
        if torch.is_tensor(obj):
            if id(obj) in seen:return
            seen.add(id(obj));summary['tensor_count']+=1;summary['tensor_elements']+=obj.numel()
            if obj.is_floating_point() and not bool(torch.isfinite(obj).all()):summary['nonfinite_tensor_count']+=1
            if len(summary['examples'])<12:summary['examples'].append(dict(key=prefix,shape=list(obj.shape),dtype=str(obj.dtype)))
        elif isinstance(obj,dict):
            for key,value in obj.items():visit(value,f'{prefix}.{key}' if prefix else str(key))
        elif isinstance(obj,(list,tuple)):
            for i,value in enumerate(obj):visit(value,f'{prefix}[{i}]')
    visit(data)
    status='torch_weights_only_load_verified' if summary['nonfinite_tensor_count']==0 else 'nonfinite_weights_detected'
    return dict(validation=status,torch_version=torch.__version__,top_level_keys=list(data.keys())[:30] if isinstance(data,dict) else None,**summary,
                limitation='No publisher model code was executed; no prediction or clinical validation performed.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--only',nargs='*');args=parser.parse_args();results=[]
    for folder in sorted((ROOT/'models/pretrained').iterdir()):
        if not folder.is_dir() or (args.only and folder.name not in args.only):continue
        files=[x for x in folder.iterdir() if x.suffix in ['.pt','.pth','.safetensors']]
        for path in files:
            try:
                report=inspect_safetensors(path) if path.suffix=='.safetensors' else inspect_torch(path)
                report.update(id=folder.name,path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,
                              inspected_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            except Exception as exc:report=dict(id=folder.name,validation='failed',error=f'{type(exc).__name__}: {exc}')
            results.append(report);print(json.dumps(report),flush=True)
    target=ROOT/'metadata/model_integrity.json';target.write_text(json.dumps(results,indent=2)+'\n')
    raise SystemExit(0 if results and all(r['validation'] in ['safetensors_header_and_offsets_verified','torch_weights_only_load_verified'] for r in results) else 1)
