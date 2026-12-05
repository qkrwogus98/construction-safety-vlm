"""Parallel CPU-only processor audit; avoids repeating complete image preprocessing at launch."""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse
import concurrent.futures
import importlib.metadata
import json
from pathlib import Path
import torch
from common import log,read_rows,sha,write_json
from modeling import load_processor,SingleImageCollator


def audit_identity(config):
    """Bind an audit to data, processor, image budgets and masking code, not optimizer knobs."""
    dataset=Path(config['dataset_dir'])
    return dict(dataset_manifest_sha256=sha(dataset/'manifest.json'),
                model_lock_sha256=sha(config['model_lock']),
                processor_config={k:config[k] for k in ('model_path','min_pixels','max_pixels','max_length')},
                code={name:sha(Path(__file__).parent/name) for name in ['common.py','modeling.py','audit_tokens.py']},
                packages={name:importlib.metadata.version(name) for name in ['torch','transformers','pillow']})


def initialize(config):
    """Construct one processor per worker and avoid CPU thread oversubscription."""
    global COLLATOR
    torch.set_num_threads(1)
    COLLATOR=SingleImageCollator(load_processor(config),config['max_length'])


def check(row):
    """Verify image bytes and the full answer mask without truncation."""
    if sha(row['image'])!=row['image_sha256']:
        raise ValueError('Image checksum mismatch')
    batch=COLLATOR.encode(row)
    return dict(id=row['id'],tokens=batch['input_ids'].numel(),answer_tokens=int(batch['labels'].ne(-100).sum()))


def main():
    """Publish only a complete train/validation audit, logging progress throughout."""
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args();config=json.loads(Path(args.config).read_text());out=Path(args.out)
    if out.exists():
        raise ValueError('Choose a fresh audit output')
    identity=audit_identity(config)
    rows=[r for s in ('train','validation') for r in read_rows(Path(config['dataset_dir'])/f'{s}.jsonl')]
    records=[];log('full_token_audit_start',count=len(rows),workers=args.workers)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(config,)) as pool:
        for i,result in enumerate(pool.map(check,rows,chunksize=8),1):
            records.append(result)
            if i%250==0 or i==len(rows):
                log('full_token_audit_progress',done=i,total=len(rows))
    write_json(out,dict(identity=identity,records=records,count=len(records),success=True,
                        max_tokens=max(r['tokens'] for r in records),max_answer_tokens=max(r['answer_tokens'] for r in records)))
    log('full_token_audit_complete',count=len(records),max_tokens=max(r['tokens'] for r in records))


if __name__=='__main__':
    main()
