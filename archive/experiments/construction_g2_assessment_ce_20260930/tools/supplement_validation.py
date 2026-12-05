"""CPU-only canonical SFT object metrics for this pilot's completed validation answers."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def read(path):
    """Read an immutable JSON artifact."""
    return json.loads(path.read_text())


def sha(path):
    """Bind derived results to exact source bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log(event, **data):
    """Write timestamped postprocessing progress without calling a model."""
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),event=event,**data)),flush=True)


def main():
    """Reuse frozen v5 scoring after proving complete identical validation IDs and labels."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--root',type=Path,default=Path('/mnt/nvme0ssd/vlm_con_2'))
    args=parser.parse_args(); root=args.root
    log('validation_supplement_started',source=str(args.source))
    old_script=root/'construction_sft_compatible_eval_20260925/score_saved.py'
    spec=importlib.util.spec_from_file_location('frozen_completed_validation_reader',old_script)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    report,identity,records=helper.load_completed(args.source,'validation')
    assert identity['greedy'] and identity['max_new_tokens'] in (640,1024)
    baseline=read(root/'runs/eval_test_lora_v5_final_20260918/identity.json')
    baseline_metrics=read(root/'runs/eval_test_lora_v5_final_20260918/metrics.json')
    sft=root/'sft'
    mapping={'object_matching_code_sha256':'object_matching_v2.py',
             'rescore_code_sha256':'rescore_name_iou_v2.py','gpt_metric_adapter_sha256':'gpt_vqa_metrics.py',
             'v5_parser_sha256':'situation_prompt_v5.py','ontology_sha256':'object_ontology_v2.json'}
    for key,name in mapping.items():
        assert sha(sft/name)==baseline_metrics['metric_provenance'][key], name
    sys.path.insert(0,str(sft))
    from gpt_vqa_metrics import score_gpt_vqa_outputs
    v5=Path(baseline['config']['dataset_dir'])
    focus=root/'data/approved_v6_situation_focus_normalized1000'
    data=[]
    for folder in (v5,focus):
        path=folder/'validation.jsonl'
        assert sha(path)==read(folder/'manifest.json')['export_sha256']['validation']
        items=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        assert len(items)==len({r['id'] for r in items})==1647
        data.append(items)
    old_rows,focus_rows=data; focuses={r['id']:r for r in focus_rows}
    assert set(records)==set(focuses)=={r['id'] for r in old_rows}
    predictions=[]
    confusion={gt:{pred:0 for pred in ('normal','abnormal','unparsed')} for gt in ('normal','abnormal')}
    for row in old_rows:
        item=records[row['id']]; fr=focuses[row['id']]
        for field in ('image_sha256','width','height','assessment','objects'):
            assert row[field]==fr[field], (row['id'],field)
        assert row['assessment']==item['gt_assessment']
        assert helper.strip_focus(fr['answer']).strip()==row['answer'].strip()
        predictions.append(dict(id=row['id'],answer=helper.strip_focus(item['answer']),reference_answer=row['answer']))
        pred=item['predicted_assessment']
        assert pred in (None,'normal','abnormal')
        confusion[row['assessment']][pred or 'unparsed']+=1
    log('population_and_metric_provenance_verified',samples=len(predictions))
    metrics,details,scenarios,status=score_gpt_vqa_outputs(old_rows,predictions)
    parser_diff=helper.assessment_parser_audit(status,records)
    result=dict(success=True,complete=True,split='validation',samples=len(records),
        source_report_sha256=sha(args.source),source_identity_hash=report['identity_hash'],
        decoding=dict(greedy=True,max_new_tokens=identity['max_new_tokens']),confusion_matrix=confusion,
        assessment_accuracy=report['means']['assessment'],macro_f1=report['macro_f1'],classes=report['classes'],
        object_iou=report['means']['object_iou'],situation_iou=report['means']['situation_iou'],
        name_iou_recall_05=metrics['name_iou_recall_05'],name_iou_recall_075=metrics['name_iou_recall_075'],
        matched_05=metrics['matched_05'],matched_075=metrics['matched_075'],annotated_gt=metrics['annotated_gt'],
        judgment_parse_failures=report['judgment_parse_failures'],hit_token_budget=report['hit_token_budget'],
        parser_differences=parser_diff,metric_provenance=metrics['metric_provenance'],
        script_sha256=sha(Path(__file__)),reader_sha256=sha(old_script),
        bertscore='not run by this CPU-only supplement',gpt_judge='not run',
        regenerated=False,semantic_state_factuality_evaluated=False)
    args.output.mkdir(parents=True,exist_ok=True)
    target=args.output/'metrics.json'
    if target.exists():
        assert read(target)==result,'Derived inputs/code changed; use another output'
    else:
        for name,item in (('metrics.json',result),('bbox_details.json',details),('scenarios.json',scenarios)):
            (args.output/name).write_text(json.dumps(item,indent=2,ensure_ascii=False)+'\n')
    log('validation_supplement_complete',samples=len(records),recall_05=result['name_iou_recall_05'],recall_075=result['name_iou_recall_075'])


if __name__=='__main__':
    main()
