#!/usr/bin/env python3
"""Fetch public Qwen3-1.7B weights/tokenizer at a pinned revision without custom code."""
import concurrent.futures,hashlib,json,pathlib,time,urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[1]
REPO='Qwen/Qwen3-1.7B'
REVISION='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
TARGET=ROOT/'models/pretrained/qwen3_1_7b'
FILES={'LICENSE','README.md','config.json','generation_config.json','merges.txt','model-00001-of-00002.safetensors','model-00002-of-00002.safetensors','model.safetensors.index.json','tokenizer.json','tokenizer_config.json','vocab.json'}

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def fetch(entry):
 name=entry['path'];path=TARGET/name;part=path.with_suffix(path.suffix+'.part')
 url=f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}'
 expected_hash=entry.get('lfs',{}).get('oid');size=entry['size']
 result=dict(file=name,url=url,expected_bytes=size,expected_sha256=expected_hash)
 try:
  if not path.exists():
   with urllib.request.urlopen(url,timeout=120) as source,part.open('wb') as dest:
    if 'text/html' in source.headers.get('Content-Type',''):raise ValueError('Unexpected HTML instead of model file')
    while chunk:=source.read(8*1024*1024):dest.write(chunk)
   if part.stat().st_size!=size:raise ValueError('Downloaded byte count mismatch')
   if expected_hash and digest(part)!=expected_hash:raise ValueError('Publisher SHA256 mismatch')
   part.replace(path)
  actual_hash=digest(path)
  if path.stat().st_size!=size or (expected_hash and actual_hash!=expected_hash):raise ValueError('Existing file verification failed')
  result.update(status='downloaded_integrity_verified',path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=actual_hash)
 except Exception as exc:result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
 print(json.dumps({k:result.get(k) for k in ['file','status','bytes','error']}),flush=True)
 return result

if __name__=='__main__':
 TARGET.mkdir(parents=True,exist_ok=True)
 u=f'https://huggingface.co/api/models/{REPO}/tree/{REVISION}?expand=false'
 with urllib.request.urlopen(u,timeout=45) as response:metadata=json.load(response)
 selected=[x for x in metadata if x.get('path') in FILES]
 if len(selected)!=len(FILES):raise ValueError('Expected model files missing in pinned tree')
 if sum(x['size'] for x in selected)>5*1024**3:raise ValueError('Exceeds 5 GiB acquisition budget')
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:files=list(pool.map(fetch,selected))
 report=dict(model_id=REPO,revision=REVISION,gated=False,license='Apache-2.0',model_class='General-purpose instruction/post-trained causal language model; not a medical or CT foundation model',
             architecture='Qwen3ForCausalLM, 1.7B parameters, 28 layers, grouped-query attention',
             intended_role='Research-only LoRA adaptation for faithful structured findings or report-related tasks; no treatment prescribing or autonomous diagnosis',
             trust_remote_code=False,downloaded_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),files=files,total_bytes=sum(x.get('bytes',0) for x in files),
             clinical_limitations=['General pretraining and instruction tuning do not establish clinical knowledge, treatment benefit, report fidelity, or safety.','Public-data fine-tuning must preserve patient-level splits and separate real supervision from templated or synthetic findings.'])
 (ROOT/'metadata/model_llm_registry.json').write_text(json.dumps(report,indent=2)+'\n')
 raise SystemExit(0 if all(x['status']=='downloaded_integrity_verified' for x in files) else 1)
