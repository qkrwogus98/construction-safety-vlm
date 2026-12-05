"""Generate baseline/SFT answers with the exact exported training prompt."""
import argparse
import json
import time
from pathlib import Path
import torch
from PIL import Image
from peft import PeftModel
from transformers import Qwen3VLForConditionalGeneration
from common import log, read_rows, write_json, sha, chat
from modeling import load_processor,load_image


def main():
    """Persist one answer per image; never pass the reference answer or metadata to generation."""
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--input',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--adapter')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--max-new-tokens',type=int,default=1024)
    args=p.parse_args()
    config=json.loads(Path(args.config).read_text())
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise ValueError('Expose exactly one CUDA GPU')
    out=Path(args.out)
    if out.exists():
        raise ValueError('Choose a fresh prediction output directory')
    out.mkdir(parents=True)
    processor=load_processor(config)
    model=Qwen3VLForConditionalGeneration.from_pretrained(config['model_path'],local_files_only=True,
                     dtype=torch.bfloat16,attn_implementation=config['attention_implementation'])
    if args.adapter:
        model=PeftModel.from_pretrained(model,args.adapter,is_trainable=False)
    model=model.to('cuda').eval()
    rows=read_rows(args.input)
    if args.limit:
        rows=rows[:args.limit]
    write_json(out/'run.json',dict(config=config,input_sha256=sha(args.input),adapter=args.adapter,
                max_new_tokens=args.max_new_tokens,decoding='greedy',sample_count=len(rows)))
    for i,row in enumerate(rows,1):
        if sha(row['image'])!=row['image_sha256']:
            raise ValueError('Image changed after dataset export')
        text=processor.apply_chat_template(chat(row,False),tokenize=False,add_generation_prompt=True)
        batch=processor(text=[text],images=[load_image(row)],return_tensors='pt').to('cuda')
        if batch['input_ids'].shape[1]>config['max_length']:
            raise ValueError('Input exceeds configured cap; not truncated')
        torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.inference_mode():
            output=model.generate(**batch,do_sample=False,max_new_tokens=args.max_new_tokens)
        torch.cuda.synchronize()
        continuation=output[0,batch['input_ids'].shape[1]:]
        answer=processor.tokenizer.decode(continuation,skip_special_tokens=True)
        result=dict(id=row['id'],answer=answer,seconds=time.perf_counter()-start,
                    coordinate_space=row['coordinate_space'],width=row['width'],height=row['height'],
                    generated_tokens=continuation.numel(),hit_token_budget=continuation.numel()>=args.max_new_tokens)
        # Names are fixed numeric positions, not arbitrary source paths.
        write_json(out/f'{i:06d}.json',result)
        log('prediction_saved',done=i,total=len(rows),id=row['id'],seconds=result['seconds'])
    log('prediction_complete',count=len(rows),out=str(out))


if __name__=='__main__':
    main()
