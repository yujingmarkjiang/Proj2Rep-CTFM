#!/usr/bin/env python3
"""Local report-presence QA using a research-only Qwen LoRA adapter."""
import argparse,hashlib,json,pathlib,re
ROOT=pathlib.Path(__file__).resolve().parents[1]


def check_question(question):
 if re.search(r'\b(treat\w*|therap\w*|prescrib\w*|dos\w*|medicat\w*|drug\w*|recommend\w*|management|should)\b',question,re.I):
  raise ValueError('Treatment or management advice is outside this report-presence research model.')
 if not re.match(r'^\s*(does|do|is|are|was|were|can)\b',question,re.I):
  raise ValueError('Use a binary report-presence question, such as: Does the report describe emphysema?')


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--report-file',type=pathlib.Path,required=True)
 parser.add_argument('--question',required=True)
 parser.add_argument('--adapter',type=pathlib.Path,default=pathlib.Path('checkpoints/llm_pilot/best_adapter'))
 parser.add_argument('--device',default='cuda:0')
 args=parser.parse_args()
 try:check_question(args.question)
 except ValueError as exc:parser.error(str(exc))
 report=args.report_file.read_text().strip()
 if not report:parser.error('Report is empty.')
 adapter=args.adapter if args.adapter.is_absolute() else ROOT/args.adapter
 if not (adapter/'adapter_model.safetensors').is_file():parser.error('Local adapter checkpoint not found.')
 import torch
 from transformers import AutoModelForCausalLM,AutoTokenizer
 from peft import PeftModel
 from llm_pilot import encode,normalized
 cfg=json.loads((ROOT/'configs/llm_pilot.json').read_text())
 base=ROOT/cfg['base_model']
 tokenizer=AutoTokenizer.from_pretrained(base,trust_remote_code=False,local_files_only=True)
 if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
 row=dict(context=report,question=args.question,answer='No.',patient_id='local-inference')
 encoded=encode(row,tokenizer,cfg)
 if encoded['context_truncated']:parser.error('Report exceeds the validated pilot context budget; refusing silent truncation.')
 dtype=torch.bfloat16 if str(args.device).startswith('cuda') else torch.float32
 model=AutoModelForCausalLM.from_pretrained(base,dtype=dtype,attn_implementation='sdpa',trust_remote_code=False,local_files_only=True)
 model=PeftModel.from_pretrained(model,adapter,is_trainable=False,local_files_only=True).eval().to(args.device)
 ids=torch.tensor([encoded['prompt_ids']],device=args.device)
 with torch.inference_mode():
  outputs=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=8,do_sample=False,use_cache=True,
                         pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
 answer=tokenizer.decode(outputs[0,ids.shape[1]:],skip_special_tokens=True).strip()
 canonical=normalized(answer);valid=canonical in ['yes','no']
 print(json.dumps(dict(raw_answer=answer,valid_binary=valid,binary_answer=canonical if valid else None,
                       report_sha256=hashlib.sha256(report.encode()).hexdigest(),context_truncated=False,
                       adapter=str(adapter.relative_to(ROOT)) if adapter.is_relative_to(ROOT) else str(adapter),
                       scope='Research-only binary presence QA over supplied report text. No CT image input, diagnosis, confidence estimate, treatment advice or clinical validation.'),indent=2))

if __name__=='__main__':main()
