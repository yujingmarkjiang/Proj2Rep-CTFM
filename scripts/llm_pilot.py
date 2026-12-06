#!/usr/bin/env python3
'Four-rank Qwen LoRA pilot for source-report grounded binary presence QA.'
import argparse,collections,contextlib,hashlib,json,math,os,pathlib,random,re,time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset,DataLoader,DistributedSampler
from transformers import AutoTokenizer,AutoModelForCausalLM,get_cosine_schedule_with_warmup
from peft import LoraConfig,TaskType,get_peft_model,PeftModel

ROOT=pathlib.Path(__file__).resolve().parents[1]
SYSTEM=('Determine whether the supplied chest CT report describes the finding asked about. '
        'Use only the supplied report. Answer only Yes or No, without explanation. '
        'Do not add findings, treatment advice, or information from outside the report.')

def normalized(text):return ' '.join(re.findall(r'\w+',str(text).lower()))
def sha256(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def read_splits(folder):
 splits={}
 for split in ['train','validation','test']:
  p=folder/f'{split}.jsonl'
  rows=[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
  for row in rows:
   for key in ['context','question','answer','patient_id']:
    if key not in row or not str(row[key]).strip():raise ValueError(f'Missing {key} in {split}')
   if normalized(row['answer']) not in ['yes','no']:raise ValueError('Pilot permits only source Yes/No targets')
   if re.search(r'\b(treat(?:ment)?|therap(?:y|eutic)|prescrib\w*|dosing|medication|drug)\b',row['question'],re.I):
    raise ValueError('Treatment-advice question is outside the pilot task')
  if not rows:raise ValueError(f'Empty {split}')
  splits[split]=rows
 validate_disjoint(splits)
 return splits

def validate_disjoint(splits):
 names=list(splits)
 for name,rows in splits.items():
  ids=[str(r['patient_id']) for r in rows]
  if len(ids)!=len(set(ids)):raise ValueError(f'Repeated patient in {name}')
 for i,a in enumerate(names):
  for b in names[i+1:]:
   if {str(r['patient_id']) for r in splits[a]}&{str(r['patient_id']) for r in splits[b]}:
    raise ValueError(f'Patient leakage: {a}/{b}')
   if {normalized(r['context']) for r in splits[a]}&{normalized(r['context']) for r in splits[b]}:
    raise ValueError(f'Context leakage: {a}/{b}')

def encode(row,tokenizer,cfg,with_context=True):
 answer=tokenizer(str(row['answer']).strip(),add_special_tokens=False)['input_ids']+[tokenizer.eos_token_id]
 if len(answer)>cfg['max_answer_tokens']:raise ValueError('Answer exceeds configured token budget')
 ctx=str(row['context']) if with_context else '[Report withheld for question-only ablation]'
 ctxids=tokenizer(ctx,add_special_tokens=False)['input_ids']
 limit=min(len(ctxids),cfg['max_context_tokens']);truncated=limit<len(ctxids)
 while True:
  context=tokenizer.decode(ctxids[:limit],skip_special_tokens=False)
  messages=[{'role':'system','content':SYSTEM},{'role':'user','content':f'Report:\n{context}\n\nQuestion: {row["question"]}'}]
  prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
  prompt_ids=tokenizer(prompt,add_special_tokens=False)['input_ids']
  excess=len(prompt_ids)+len(answer)-cfg['max_seq_len']
  if excess<=0:break
  if limit<=excess:raise ValueError('Question/instructions exceed token budget')
  limit-=excess;truncated=True
 return dict(input_ids=prompt_ids+answer,labels=[-100]*len(prompt_ids)+answer,prompt_ids=prompt_ids,
             patient_id=str(row['patient_id']),answer=str(row['answer']),context_truncated=truncated)

class Encoded(Dataset):
 def __init__(self,rows,tokenizer,cfg,with_context=True):self.examples=[encode(r,tokenizer,cfg,with_context) for r in rows]
 def __len__(self):return len(self.examples)
 def __getitem__(self,i):return self.examples[i]

def collate(examples,pad):
 width=max(len(x['input_ids']) for x in examples)
 ids=[];labels=[];masks=[]
 for row in examples:
  missing=width-len(row['input_ids']);ids.append(row['input_ids']+[pad]*missing)
  labels.append(row['labels']+[-100]*missing);masks.append([1]*len(row['input_ids'])+[0]*missing)
 return dict(input_ids=torch.tensor(ids),attention_mask=torch.tensor(masks),labels=torch.tensor(labels))

def loss_eval(model,dataset,cfg,rank,world,device):
 model.eval();totals=torch.zeros(2,device=device,dtype=torch.float64)
 rows=[dataset[i] for i in range(rank,len(dataset),world)]
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  for start in range(0,len(rows),cfg['eval_batch_size']):
   batch={k:v.to(device) for k,v in collate(rows[start:start+cfg['eval_batch_size']],cfg['pad_token_id']).items()}
   count=(batch['labels'][:,1:]!=-100).sum()
   loss=model(**batch,use_cache=False).loss
   if not torch.isfinite(loss):raise ValueError('Nonfinite evaluation loss')
   totals[0]+=loss.double()*count;totals[1]+=count
 dist.all_reduce(totals)
 return dict(token_weighted_nll=float(totals[0]/totals[1]),answer_tokens=int(totals[1]))

def text_f1(pred,answer):
 p=normalized(pred).split();a=normalized(answer).split();overlap=sum((collections.Counter(p)&collections.Counter(a)).values())
 return 2*overlap/(len(p)+len(a)) if p and a else float(p==a)

def generation_eval(model,dataset,tokenizer,cfg,rank,world,device):
 rows=[dataset[i] for i in range(rank,len(dataset),world)];records=[];model.eval()
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  for start in range(0,len(rows),cfg['eval_batch_size']):
   subset=rows[start:start+cfg['eval_batch_size']];width=max(len(x['prompt_ids']) for x in subset)
   ids=torch.tensor([[cfg['pad_token_id']]*(width-len(x['prompt_ids']))+x['prompt_ids'] for x in subset],device=device)
   mask=torch.tensor([[0]*(width-len(x['prompt_ids']))+[1]*len(x['prompt_ids']) for x in subset],device=device)
   generated=model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=cfg['max_new_tokens'],do_sample=False,
                            use_cache=True,pad_token_id=cfg['pad_token_id'],eos_token_id=tokenizer.eos_token_id)
   texts=tokenizer.batch_decode(generated[:,width:].cpu(),skip_special_tokens=True)
   for row,pred in zip(subset,texts):
    p=normalized(pred);a=normalized(row['answer']);valid=p in ['yes','no']
    records.append(dict(patient_id=row['patient_id'],prediction=pred,reference=row['answer'],normalized_prediction=p,
                        exact_match=float(p==a),token_f1=text_f1(pred,row['answer']),valid_binary=valid,binary_correct=bool(valid and p==a)))
 gathered=[None]*world;dist.all_gather_object(gathered,records)
 allrows=sorted([r for group in gathered for r in group],key=lambda r:r['patient_id'])
 valid=[r for r in allrows if r['valid_binary']]
 return dict(n=len(allrows),normalized_exact_match=sum(r['exact_match'] for r in allrows)/len(allrows),
             token_f1=sum(r['token_f1'] for r in allrows)/len(allrows),
             binary_accuracy_all=sum(r['binary_correct'] for r in allrows)/len(allrows),valid_binary_rate=len(valid)/len(allrows),
             binary_accuracy_valid_only=sum(r['binary_correct'] for r in valid)/len(valid) if valid else None),allrows

def event(rank,kind,**kwargs):
 if rank==0:
  record=dict(event=kind,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kwargs)
  print(json.dumps(record),flush=True)
  with (ROOT/'results/llm_pilot/events.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')

def self_test(tokenizer,cfg):
 row=dict(context='No emphysema. This report mentions the word Yes only as metadata.',question='Is emphysema present?',answer='No.',patient_id='test-patient')
 encoded=encode(row,tokenizer,cfg)
 boundary=len(encoded['prompt_ids'])
 assert all(x==-100 for x in encoded['labels'][:boundary]),'Prompt tokens were supervised'
 assert encoded['labels'][boundary:]==encoded['input_ids'][boundary:],'Answer supervision mismatch'
 assert encoded['labels'][-1]==tokenizer.eos_token_id,'EOS not supervised'
 assert normalized(tokenizer.decode(encoded['labels'][boundary:-1]))=='no','Supervised text differs from target'
 batch=collate([encoded,encode({**row,'context':'No emphysema.'},tokenizer,cfg)],tokenizer.pad_token_id)
 assert bool((batch['labels'][batch['attention_mask']==0]==-100).all()),'Padding tokens were supervised'
 good={'train':[row],'validation':[{**row,'patient_id':'v','context':'Lungs are clear.'}], 'test':[{**row,'patient_id':'t','context':'Small effusion.'}]}
 validate_disjoint(good)
 for field,value in [('patient_id','test-patient'),('context',row['context'])]:
  bad={k:[dict(x) for x in v] for k,v in good.items()};bad['test'][0][field]=value
  try:validate_disjoint(bad)
  except ValueError:pass
  else:raise AssertionError(f'{field} leakage went undetected')
 print('PASS: answer-only mask, EOS, padding mask, patient leakage and context leakage checks',flush=True)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/llm_pilot.json');parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
 cfg=json.loads((ROOT/args.config).read_text());tokenizer=AutoTokenizer.from_pretrained(ROOT/cfg['base_model'],trust_remote_code=False,local_files_only=True)
 if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
 cfg['pad_token_id']=tokenizer.pad_token_id
 if args.self_test:self_test(tokenizer,cfg);return
 rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
 if world!=4:raise ValueError('This locked pilot expects four ranks')
 if os.environ.get('CUDA_VISIBLE_DEVICES')!='4,5,6,7':raise ValueError('This pilot is restricted to physical GPUs 4-7')
 torch.set_num_threads(4);torch.cuda.set_device(local);device=torch.device('cuda',local);dist.init_process_group('nccl',device_id=device)
 random.seed(cfg['seed']+rank);np.random.seed(cfg['seed']+rank);torch.manual_seed(cfg['seed']+rank);torch.cuda.manual_seed_all(cfg['seed']+rank)
 try:
  data_dir=ROOT/cfg['data_dir'];splits=read_splits(data_dir)
  
  datasets={k:Encoded(v,tokenizer,cfg) for k,v in splits.items()}
  if rank==0:
   (ROOT/'results/llm_pilot').mkdir(parents=True,exist_ok=True);(ROOT/'checkpoints/llm_pilot').mkdir(parents=True,exist_ok=True)
   (ROOT/'results/llm_pilot/events.jsonl').write_text('')
   (ROOT/'results/llm_pilot/run_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
   audit=dict(data_hashes={k:sha256(data_dir/f'{k}.jsonl') for k in splits},patient_counts={k:len(v) for k,v in splits.items()},
              label_counts={k:dict(collections.Counter(normalized(r['answer']) for r in v)) for k,v in splits.items()},
              truncated_contexts={k:sum(x['context_truncated'] for x in d.examples) for k,d in datasets.items()},
              patient_disjoint=True,normalized_context_disjoint=True,source_provenance='metadata/dataset_llm_pilot.json',
              target_status='Automated/weak labels; provider manual verification claim for official validation is not independently audited')
   (ROOT/'results/llm_pilot/data_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
  dist.barrier();event(rank,'data_ready',sizes={k:len(v) for k,v in datasets.items()})
  model=AutoModelForCausalLM.from_pretrained(ROOT/cfg['base_model'],dtype=torch.bfloat16,attn_implementation='sdpa',trust_remote_code=False,local_files_only=True).to(device)
  model.config.use_cache=False
  lora=LoraConfig(r=cfg['lora_r'],lora_alpha=cfg['lora_alpha'],lora_dropout=cfg['lora_dropout'],target_modules=cfg['target_modules'],task_type=TaskType.CAUSAL_LM)
  model=get_peft_model(model,lora);model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.enable_input_require_grads()
  
  ddp=DDP(model,device_ids=[local],output_device=local,broadcast_buffers=False,find_unused_parameters=False)
  bare=ddp.module
  event(rank,'model_loaded',trainable_parameters=sum(p.numel() for p in bare.parameters() if p.requires_grad),total_parameters=sum(p.numel() for p in bare.parameters()))
  with bare.disable_adapter():baseline_val=loss_eval(bare,datasets['validation'],cfg,rank,world,device)
  event(rank,'baseline_validation',**baseline_val)
  optimizer=torch.optim.AdamW([p for p in bare.parameters() if p.requires_grad],lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
  scheduler=get_cosine_schedule_with_warmup(optimizer,cfg['warmup_updates'],cfg['max_updates'])
  sampler=DistributedSampler(datasets['train'],num_replicas=world,rank=rank,shuffle=True,seed=cfg['seed'])
  loader=DataLoader(datasets['train'],batch_size=cfg['micro_batch_size'],sampler=sampler,num_workers=0,collate_fn=lambda x:collate(x,cfg['pad_token_id']))
  best=float('inf');best_step=None;step=0;epoch=0;micro=0;accum_loss=0.;accum_tokens=0;started=time.perf_counter();optimizer.zero_grad(set_to_none=True)
  while step<cfg['max_updates']:
   sampler.set_epoch(epoch)
   for batch_in_epoch,batch in enumerate(loader):
    bare.train();batch={k:v.to(device) for k,v in batch.items()};sync=(micro+1)%cfg['gradient_accumulation']==0
    with (contextlib.nullcontext() if sync else ddp.no_sync()):
     with torch.autocast('cuda',dtype=torch.bfloat16):loss=ddp(**batch,use_cache=False).loss
     if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
     (loss/cfg['gradient_accumulation']).backward()
    count=int((batch['labels'][:,1:]!=-100).sum());accum_loss+=float(loss.detach())*count;accum_tokens+=count;micro+=1
    if not sync:continue
    grad=torch.nn.utils.clip_grad_norm_([p for p in bare.parameters() if p.requires_grad],cfg['gradient_clip'])
    optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);step+=1
    if step%10==0:
     sums=torch.tensor([accum_loss,accum_tokens],device=device,dtype=torch.float64);dist.all_reduce(sums)
     event(rank,'train',update=step,token_weighted_train_nll=float(sums[0]/sums[1]),gradient_norm=float(grad),lr=scheduler.get_last_lr()[0],elapsed_seconds=time.perf_counter()-started)
     accum_loss=0.;accum_tokens=0
    if step%cfg['eval_every']==0 or step==cfg['max_updates']:
     score=loss_eval(bare,datasets['validation'],cfg,rank,world,device);event(rank,'validation',update=step,**score)
     if score['token_weighted_nll']<best:
      best=score['token_weighted_nll'];best_step=step
      if rank==0:
       bare.save_pretrained(ROOT/'checkpoints/llm_pilot/best_adapter',safe_serialization=True)
       (ROOT/'checkpoints/llm_pilot/selection.json').write_text(json.dumps(dict(selected_update=step,validation_token_weighted_nll=best,criterion='Minimum validation answer-token NLL among prespecified 25/50/75/100 updates; test never used'),indent=2)+'\n')
      dist.barrier()
    if step>=cfg['max_updates']:break
   if step<cfg['max_updates']:epoch+=1
  
  if rank==0:
   bare.save_pretrained(ROOT/'checkpoints/llm_pilot/last_adapter',safe_serialization=True)
   torch.save(dict(optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),update=step,epoch=epoch,next_batch_in_epoch=batch_in_epoch+1,config=cfg),ROOT/'checkpoints/llm_pilot/training_state.pt')
  ns=np.random.get_state()
  torch.save(dict(python_rng=random.getstate(),numpy_rng=[ns[0],ns[1].tolist(),ns[2],ns[3],ns[4]],torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),ROOT/f'checkpoints/llm_pilot/rng_rank{rank}.pt')
  dist.barrier();event(rank,'training_frozen',updates=step,selected_update=best_step,validation_nll=best,training_seconds=time.perf_counter()-started)
  
  from safetensors.torch import load_file
  from peft import set_peft_model_state_dict
  selected=load_file(ROOT/'checkpoints/llm_pilot/best_adapter/adapter_model.safetensors',device=str(device))
  set_peft_model_state_dict(bare,selected,adapter_name='default')
  test_full=datasets['test'];test_question=Encoded(splits['test'],tokenizer,cfg,with_context=False)
  metrics=dict(task=cfg['task'],clinical_status=cfg['clinical_status'],selected_update=best_step,baseline_validation=baseline_val,
               selected_validation_token_weighted_nll=best,base_model_revision=cfg['base_revision'],seed=cfg['seed'],world_size=world)
  for condition,data in [('report_context',test_full),('question_only',test_question)]:
   for mode in ['baseline','adapted']:
    manager=bare.disable_adapter() if mode=='baseline' else contextlib.nullcontext()
    with manager:
     nll=loss_eval(bare,data,cfg,rank,world,device);gen,records=generation_eval(bare,data,tokenizer,cfg,rank,world,device)
    name=f'{mode}_{condition}';metrics[name]={**nll,**gen};event(rank,'heldout_evaluation',condition=name,**metrics[name])
    if rank==0:
     with (ROOT/f'results/llm_pilot/{name}_predictions.jsonl').open('w') as f:
      for row in records:f.write(json.dumps(row)+'\n')
  if rank==0:
   metrics['limitations']=['Weak/automated presence labels; provider verification of source validation is not an independent audit.','Binary lung-region report QA only; no CT pixels, open-ended reporting, treatment benefit, clinical readiness or novel clinical result.','Question-only ablation measures lexical shortcuts; held-out test patients are not a foundation-pretraining independence claim.']
   (ROOT/'results/llm_pilot/metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
   (ROOT/'checkpoints/llm_pilot/best_adapter/run_provenance.json').write_text(json.dumps(dict(config=cfg,data_audit='results/llm_pilot/data_audit.json',metrics='results/llm_pilot/metrics.json'),indent=2)+'\n')
  event(rank,'complete')
 finally:dist.destroy_process_group()

if __name__=='__main__':main()
