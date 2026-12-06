#!/usr/bin/env python3
"""Validate local Qwen shard layout and native tokenizer/config loading."""
import json,pathlib,struct,time
from models_validate import inspect_safetensors
from transformers import AutoConfig,AutoTokenizer
ROOT=pathlib.Path(__file__).resolve().parents[1]
folder=ROOT/'models/pretrained/qwen3_1_7b'
index=json.loads((folder/'model.safetensors.index.json').read_text())
reports=[];seen=set()
for name in sorted(set(index['weight_map'].values())):
 path=folder/name
 with path.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(n))
 keys=set(header)-{'__metadata__'}
 expected={k for k,v in index['weight_map'].items() if v==name}
 if keys!=expected:raise ValueError(f'Index/header key mismatch in {name}')
 if seen&keys:raise ValueError('Duplicate tensor keys across shards')
 seen|=keys
 report=inspect_safetensors(path);report['file']=name;reports.append(report)
if seen!=set(index['weight_map']):raise ValueError('Incomplete weight map')
config=AutoConfig.from_pretrained(folder,trust_remote_code=False,local_files_only=True)
tokenizer=AutoTokenizer.from_pretrained(folder,trust_remote_code=False,local_files_only=True)
messages=[{'role':'user','content':'Return only the supplied findings in a structured format. Findings: no pleural effusion.'}]
text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
encoded=tokenizer(text,return_tensors='pt')
if encoded['input_ids'].numel()==0:raise ValueError('Tokenizer produced empty input')
report=dict(status='local_shards_index_config_tokenizer_verified',revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
            shard_reports=reports,mapped_tensors=len(seen),config_class=type(config).__name__,tokenizer_class=type(tokenizer).__name__,
            model_type=config.model_type,tokenizer_test_tokens=int(encoded['input_ids'].numel()),
            chat_template_thinking_disabled=True,trust_remote_code=False,local_files_only=True,
            checked_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            limitation='No language-model forward pass, fine-tuning, report factuality, diagnostic performance or treatment validation performed by this check.')
(ROOT/'metadata/model_llm_integrity.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
