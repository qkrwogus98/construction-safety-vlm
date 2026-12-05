"""Export new SFT data without touching original train/test or explanation text."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
from PIL import Image
from common import (log, sha, read_rows, write_rows, write_json, field, source_answer,
                    remap_image, normalize_answer, boxes_in_answer, make_prompt,source_prompt,prompt_template)


def grouped_validation(rows, key, fraction, seed):
    """Select whole groups from train only, deterministically, preserving train scenarios."""
    if not 0 < fraction < 0.5:
        raise ValueError('Validation fraction must be between 0 and 0.5')
    groups = collections.defaultdict(list)
    remaining = collections.Counter(r['scenario'] for r in rows)
    for r in rows:
        groups[field(r, key)].append(r)
    if len(groups) < 2:
        raise ValueError('At least two independent groups are required')
    ordered = sorted(groups, key=lambda g: hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest())
    chosen, size, target = set(), 0, len(rows) * fraction
    for g in ordered:
        counts = collections.Counter(r['scenario'] for r in groups[g])
        if any(remaining[s] - n <= 0 for s,n in counts.items()):
            continue
        if not chosen or abs(size + len(groups[g]) - target) < abs(size - target):
            chosen.add(g)
            size += len(groups[g])
            remaining.subtract(counts)
    train = [r for r in rows if field(r,key) not in chosen]
    valid = [r for r in rows if field(r,key) in chosen]
    if not train or not valid:
        raise ValueError('Cannot create grouped validation while preserving train scenario coverage')
    return train, valid


def export_row(row, args, contract):
    """Validate real image and source answer; produce a separate model-facing export."""
    if len(row['images']) != 1:
        raise ValueError('Only one image per example is supported')
    path = remap_image(row['images'][0], args.old_root, args.image_root)
    with Image.open(path) as im:
        orientation=im.getexif().get(274,1)
        if getattr(im,'n_frames',1) != 1:
            raise ValueError('Animated images require a coordinate audit')
        width, height = im.size
        im.verify()
    image_sha=sha(path)
    if orientation!=1:
        approved=args.exif_approvals.get(row['id'],{})
        if approved.get('sha256')!=image_sha or approved.get('orientation')!=orientation or approved.get('policy')!='stored_pixels_no_exif':
            raise ValueError(f"{row['id']}: EXIF rotation requires image-specific coordinate audit")
    if (width,height) != (row['image_width'],row['image_height']):
        raise ValueError('Image dimensions disagree with source metadata')
    answer, assessment = source_answer(row)
    if source_prompt(row)!=make_prompt(dict(contract,coordinate_space='original_pixels_xyxy'),width,height):
        raise ValueError('Source questions differ beyond image size; inspect before SFT')
    boxes = boxes_in_answer(answer,width,height)
    if row.get('objects') and not boxes:
        raise ValueError('Annotated objects exist but answer contains no supported bbox')
    if contract['coordinate_space'] == 'normalized_1000_xyxy':
        answer = normalize_answer(answer,width,height)
    return dict(id=row['id'], image=str(path), image_sha256=image_sha, width=width,height=height,
                exif_orientation=orientation,image_orientation_policy='stored_pixels_no_exif',
                prompt=make_prompt(contract,width,height),answer=answer,assessment=assessment,
                coordinate_space=contract['coordinate_space'],objects_exhaustive=False,
                objects=row.get('objects',[]), object_coordinate_space='original_pixels_xyxy',
                metadata=row['metadata'], scenario=str(row['metadata']['situation_id']))


def main():
    """Audit sources and publish manifests only after every source row passes."""
    p=argparse.ArgumentParser()
    p.add_argument('--train-source',required=True)
    p.add_argument('--test-source',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--contract',default='contract_source.json')
    p.add_argument('--old-root',default='/media/jaehyeon/1042C71242C6FC0A/construction_safety')
    p.add_argument('--image-root',default='/mnt/hdd1/construction_safety')
    p.add_argument('--coordinate-space',choices=['original_pixels_xyxy','normalized_1000_xyxy'],required=True)
    p.add_argument('--group-field',default='metadata.location_id')
    p.add_argument('--validation-fraction',type=float,default=.1)
    p.add_argument('--seed',type=int,default=20260917)
    p.add_argument('--exif-approval-json',help='Image-specific reviewed exceptions: ID to sha256, orientation, policy')
    args=p.parse_args()
    args.exif_approvals=json.loads(Path(args.exif_approval_json).read_text()) if args.exif_approval_json else {}
    out=Path(args.out)
    if out.exists():
        raise ValueError('Choose a new export directory; existing datasets are never overwritten')
    log('prepare_start',train_source=args.train_source,test_source=args.test_source)
    contract=json.loads(Path(args.contract).read_text())
    contract.pop('contract_sha256',None)
    contract['coordinate_space']=args.coordinate_space
    contract['sft_export_version']='qwen3vl4b-a-v1'
    sources={k:read_rows(v) for k,v in [('train',args.train_source),('test',args.test_source)]}
    contract['source_prompt_template']=prompt_template(sources['train'][0])
    contract['output_instructions']=contract['source_prompt_template'].split('Return exactly',1)[-1]
    contract['prompt_authority']='Verbatim received VQA user prompt, with only dimensions templated; normalized export changes coordinate instruction explicitly'
    if {r['id'] for r in sources['train']} & {r['id'] for r in sources['test']}:
        raise ValueError('Train/test ID overlap')
    converted={}
    for split, rows in sources.items():
        converted[split]=[]
        for i,row in enumerate(rows,1):
            if row.get('split') != split:
                raise ValueError('Source split field does not match input file')
            try:
                converted[split].append(export_row(row,args,contract))
            except Exception as exc:
                raise ValueError(f"{split}/{row['id']}: {exc}") from exc
            if i % 100 == 0 or i == len(rows):
                log('image_audit',split=split,done=i,total=len(rows))
    for key in ['image_sha256','metadata.raw_data_id']:
        if {field(r,key) for r in converted['train']} & {field(r,key) for r in converted['test']}:
            raise ValueError(f'Existing train/test overlap: {key}')
    train,valid=grouped_validation(converted['train'],args.group_field,args.validation_fraction,args.seed)
    if {r['image_sha256'] for r in train} & {r['image_sha256'] for r in valid}:
        raise ValueError('Exact image duplicate crosses train/validation')
    # Location grouping is conservative. Custom grouping requires a prior near-duplicate/pair audit.
    out.mkdir(parents=True)
    write_json(out/'contract.json',contract)
    splits={'train':train,'validation':valid,'test':converted['test']}
    for split,rows in splits.items():
        write_rows(out/f'{split}.jsonl',sorted(rows,key=lambda r:r['id']))
    manifest=dict(seed=args.seed,group_field=args.group_field,validation_requested=args.validation_fraction,
                  source_sha256={k:sha(v) for k,v in [('train',args.train_source),('test',args.test_source)]},
                  export_sha256={k:sha(out/f'{k}.jsonl') for k in splits},contract_sha256=sha(out/'contract.json'),
                  counts={k:len(v) for k,v in splits.items()},
                  scenarios={k:dict(sorted(collections.Counter(r['scenario'] for r in v).items())) for k,v in splits.items()},
                  test_site_holdout=False,near_duplicate_audit='Original train/test audit must accompany source files; new validation uses whole location groups by default',
                  reference_scope=contract['reference_scope'])
    write_json(out/'manifest.json',manifest)
    log('prepare_complete',**manifest)


if __name__=='__main__':
    main()
