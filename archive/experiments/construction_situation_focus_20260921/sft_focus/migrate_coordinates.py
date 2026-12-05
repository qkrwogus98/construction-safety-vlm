"""Version an existing split into normalized Qwen targets without changing membership or pixel GT."""
import argparse
import copy
import json
import math
from pathlib import Path
from common import (BOX, log, sha, read_rows, write_rows, write_json, make_prompt,
                    normalize_answer, boxes_in_answer, prediction_coordinate_mode)
from monitor_metrics import iou, parse_legacy_objects, maximum_matches


def convert_row(row, source_contract, target_contract):
    """Change only model-facing prompt, answer coordinates and declared output frame."""
    if prediction_coordinate_mode(row)!='original_pixels':
        raise ValueError('Migration accepts pixel targets only; prevent double normalization')
    width,height=row['width'],row['height']
    if width<=0 or height<=0 or row['prompt']!=make_prompt(source_contract,width,height):
        raise ValueError('Image dimensions or source prompt contract mismatch')
    output=copy.deepcopy(row)
    output['answer']=normalize_answer(row['answer'],width,height)
    output['prompt']=make_prompt(target_contract,width,height)
    output['coordinate_space']='normalized_1000_xyxy'
    old_boxes=boxes_in_answer(row['answer'],width,height)
    new_boxes=boxes_in_answer(output['answer'],1000,1000)
    if len(old_boxes)!=len(new_boxes) or BOX.sub('<BBOX>',row['answer'])!=BOX.sub('<BBOX>',output['answer']):
        raise AssertionError('Explanation prose or number of answer boxes changed')
    stats={'answer_boxes':len(old_boxes),'max_roundtrip_pixel_error':0.,'min_roundtrip_iou':1.}
    for original,normalized in zip(old_boxes,new_boxes):
        restored=[v*d/1000 for v,d in zip(normalized,[width,height,width,height])]
        error=max(abs(a-b) for a,b in zip(original,restored))
        if error>max(width,height)*5e-8+1e-9:
            raise AssertionError('Roundtrip exceeds declared four-decimal normalization precision')
        stats['max_roundtrip_pixel_error']=max(stats['max_roundtrip_pixel_error'],error)
        stats['min_roundtrip_iou']=min(stats['min_roundtrip_iou'],iou(original,restored))
    for key in row:
        if key not in ['prompt','answer','coordinate_space'] and output[key]!=row[key]:
            raise AssertionError(f'Unexpected change to {key}')
    old_parsed=parse_legacy_objects(row['answer'],width,height,'original_pixels')
    new_parsed=parse_legacy_objects(output['answer'],width,height,'normalized_1000')
    if len(old_parsed['objects'])!=len(new_parsed['objects']):
        raise AssertionError('Normalized answer cannot be parsed with the same object names')
    gt=[dict(name=o['name'],bbox_2d=o['bbox_xyxy_px']) for o in row['objects']]
    for threshold in [.5,.75]:
        if maximum_matches(old_parsed['objects'],gt,threshold)['matched']!=maximum_matches(new_parsed['objects'],gt,threshold)['matched']:
            raise AssertionError('Coordinate migration changed name+IoU reference matching')
    return output,stats


def main():
    """Audit every record and publish a new immutable dataset manifest after verification."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    source,out=Path(args.source).resolve(),Path(args.out).resolve()
    if out.exists():
        raise ValueError('Destination exists; never overwrite source data or an existing version')
    manifest=json.loads((source/'manifest.json').read_text())
    contract=json.loads((source/'contract.json').read_text())
    if contract['coordinate_space']!='original_pixels_xyxy' or sha(source/'contract.json')!=manifest['contract_sha256']:
        raise ValueError('Source contract is not the audited original-pixel version')
    target=copy.deepcopy(contract)
    target.update(coordinate_space='normalized_1000_xyxy',prompt_version='construction-safety-qwen-normalized1000-v1',
                  sft_export_version='qwen3vl4b-a-normalized1000-v2',
                  source_coordinate_space='original_pixels_xyxy',object_coordinate_space='original_pixels_xyxy',
                  coordinate_rounding_decimals=4,
                  prompt_authority='Active model_prompt_template; source_prompt_template is archived pixel-contract provenance')
    target.pop('model_prompt_template',None)
    template=make_prompt(target,'__SOURCE_WIDTH__','__SOURCE_HEIGHT__')
    target['model_prompt_template']=template
    log('coordinate_migration_start',source=str(source),out=str(out))
    out.mkdir(parents=True)
    write_json(out/'contract.json',target)
    (out/'COMMON_PROMPT.txt').write_text(template+'\n')
    report={'source_dir':str(source),'source_manifest_sha256':sha(source/'manifest.json'),
            'counts':{},'answer_boxes':0,'max_roundtrip_pixel_error':0.,'min_roundtrip_iou':1.,
            'split_membership_preserved':True,'split_order_preserved':True,
            'pixel_objects_metadata_images_assessment_preserved':True,'non_bbox_answer_text_preserved':True,
            'reference_name_iou_matching_preserved_at':[.5,.75],
            'image_files_modified':False,'image_bytes_rehashed':False,
            'limitation':'coordinate-only migration from audited source; source image hashes retained, image files not reread'}
    examples=[]
    for split in ['train','validation','test']:
        if sha(source/f'{split}.jsonl')!=manifest['export_sha256'][split]:
            raise ValueError('Source split bytes changed after audit')
        original=read_rows(source/f'{split}.jsonl')
        converted=[]
        for index,row in enumerate(original,1):
            result,stats=convert_row(row,contract,target)
            converted.append(result)
            report['answer_boxes']+=stats['answer_boxes']
            report['max_roundtrip_pixel_error']=max(report['max_roundtrip_pixel_error'],stats['max_roundtrip_pixel_error'])
            report['min_roundtrip_iou']=min(report['min_roundtrip_iou'],stats['min_roundtrip_iou'])
            if index<=2:
                examples.append(dict(split=split,id=row['id'],width=row['width'],height=row['height'],
                                     pixel_answer=row['answer'],normalized_answer=result['answer'],
                                     normalized_prompt=result['prompt'],pixel_objects=result['objects']))
            if index%1000==0 or index==len(original):
                log('coordinate_migration_progress',split=split,done=index,total=len(original))
        write_rows(out/f'{split}.jsonl',converted)
        report['counts'][split]=len(converted)
    if report['counts']!=manifest['counts']:
        raise AssertionError('Split counts changed')
    write_json(out/'conversion_examples.json',examples)
    write_json(out/'coordinate_audit.json',report)
    new_manifest=copy.deepcopy(manifest)
    new_manifest.update(export_sha256={s:sha(out/f'{s}.jsonl') for s in report['counts']},
                        contract_sha256=sha(out/'contract.json'),
                        parent_manifest_sha256=sha(source/'manifest.json'),
                        coordinate_space='normalized_1000_xyxy',
                        coordinate_migration_audit_sha256=sha(out/'coordinate_audit.json'))
    write_json(out/'manifest.json',new_manifest)
    log('coordinate_migration_complete',**report)


if __name__=='__main__':
    main()
