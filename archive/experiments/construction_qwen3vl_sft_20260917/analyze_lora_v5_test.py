"""Audit frozen LoRA test outputs and compare ID-aligned GPT outputs, without inference."""
import csv
import hashlib
import json
import re
import statistics
import tarfile
from collections import Counter
from pathlib import Path
from object_matching_v2 import ObjectOntology, match_objects
from situation_prompt_v5 import parse_structure, situation_text


def status(text):
    """Keep malformed binary assessments explicit rather than guessing a class."""
    values=re.findall(r'(?im)^\s*Assessment:\s*(Normal|Abnormal)\.?\s*$',text)
    return values[0].lower() if len(values)==1 else None


def main():
    """Preserve archive contents, verify aggregates and export per-image/scenario diagnostics."""
    base=Path(__file__).resolve().parent
    archive=Path('/Users/henry98/Downloads/lora_v5_test_results.tar.gz')
    out=base/'server_evidence/lora_v5_test_20260918'
    out.mkdir(parents=True,exist_ok=True)
    print('Audit started: extracting supplied test evidence',flush=True)
    with tarfile.open(archive) as tar:
        for item in tar.getmembers():
            if not item.isfile():
                raise ValueError('Unexpected non-file archive entry')
            path=out/item.name
            if not path.resolve().is_relative_to(out.resolve()):
                raise ValueError('Unsafe archive path')
            data=tar.extractfile(item).read()
            if path.exists() and path.read_bytes()!=data:
                raise ValueError('Existing evidence differs')
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
    read=lambda name:json.loads((out/name).read_text())
    metrics=read('metrics.json');identity=read('identity.json');boxes=read('bbox_details.json')
    bert=read('bertscore_details.json')['rows']
    predictions=[json.loads(p.read_text()) for p in sorted(out.glob('prediction-*.json'))]
    assert len(predictions)==len({p['id'] for p in predictions})==1647
    for items in [predictions,boxes,bert]:assert [p['id'] for p in items]==identity['ids']
    gptroot=base/'server_evidence/gpt51_v5_20260918'
    gptidentity=json.loads((gptroot/'identity.json').read_text())
    comparison=[json.loads(line) for line in (gptroot/'comparison.jsonl').read_text().splitlines()]
    gptmetrics=json.loads((gptroot/'metrics.json').read_text())
    assert [p['id'] for p in comparison]==identity['ids']==gptidentity['ids']
    assert identity['dataset_manifest_sha256']==gptidentity['manifest_sha256']
    ontology=ObjectOntology.load(base/'object_ontology_v2.json')
    for key in ['ontology_sha256','object_matching_code_sha256','rescore_code_sha256','v5_parser_sha256']:
        assert metrics['metric_provenance'][key]==gptmetrics['metric_provenance'][key]
    cm=Counter();pair=Counter();totals=Counter();unknown=Counter();rows=[];examples=[]
    for pred,box,b,c in zip(predictions,boxes,bert,comparison):
        assert pred['reference_answer']==c['reference_answer']
        reference=status(pred['reference_answer']);answer=status(pred['answer']);gptstatus=status(c['gpt_answer'])
        cm[reference,answer]+=1;correct=answer==reference
        pair['both_correct' if correct and gptstatus==reference else 'lora_only' if correct else 'gpt_only' if gptstatus==reference else 'both_wrong']+=1
        assert b['candidate']==situation_text(pred['answer'])
        assert b['reference']==situation_text(pred['reference_answer'])
        w,h=map(int,re.search(r'width=(\d+), height=(\d+)',c['question']).groups())
        entries=re.findall(r'Object:\s*([^;\n]+);\s*Box:\s*\[([^\]]+)\]',pred['answer'])
        converted=[(name.strip(),[x*(w if i%2==0 else h)/1000 for i,x in enumerate(map(float,bb.split(',')))]) for name,bb in entries]
        for obj in box['parsed']['objects']:
            assert any(name==obj['name'] and max(abs(x-y) for x,y in zip(coords,obj['bbox_2d']))<1e-6 for name,coords in converted)
            if not obj['name_resolution']['known']:unknown[obj['name']]+=1
        for policy in ['canonical','geometry_only']:
            for th in [.5,.75]:
                result=match_objects(box['parsed']['objects'],box['truth'],th,ontology,policy)
                assert result['matched']==box['matching'][policy][str(th)]['matched']
                totals[f'{policy}_{th}']+=result['matched']
        gt=len(box['truth']);matched=box['matching']['canonical']['0.5']['matched']
        full=gt>0 and matched==gt
        row=dict(id=pred['id'],scenario=box['scenario'],reference=reference,prediction=answer,correct=correct,
            gt=gt,matched_05=matched,matched_075=box['matching']['canonical']['0.75']['matched'],all_gt_matched=full,
            raw_f1=b['raw_f1'],rescaled_f1=b['rescaled_f1'],situation_exact=b['candidate']==b['reference'],
            structure_valid=parse_structure(pred['answer'])['valid_structure'],hit_token_budget=pred['hit_token_budget'])
        rows.append(row)
        if not correct and full:
            examples.append(dict(row,candidate=b['candidate'],reference_situation=b['reference']))
    assert sum(r['gt'] for r in rows)==metrics['annotated_gt']==4127
    assert sum(r['correct'] for r in rows)/1647==metrics['status_accuracy_diagnostic']
    assert totals['canonical_0.5']==metrics['matched_05'] and totals['canonical_0.75']==metrics['matched_075']
    assert abs(statistics.mean(r['raw_f1'] for r in rows)-metrics['bertscore']['mean_raw_f1'])<1e-12
    assert abs(statistics.mean(r['rescaled_f1'] for r in rows)-metrics['bertscore']['mean_rescaled_f1'])<1e-12
    classes={}
    for label in ['normal','abnormal']:
        tp=cm[label,label];support=sum(n for (a,b),n in cm.items() if a==label);predicted=sum(n for (a,b),n in cm.items() if b==label)
        precision=tp/predicted;recall=tp/support
        classes[label]=dict(support=support,predicted=predicted,precision=precision,recall=recall,f1=2*precision*recall/(precision+recall))
    scenarios=[]
    for name in sorted({r['scenario'] for r in rows}):
        items=[r for r in rows if r['scenario']==name];gt=sum(r['gt'] for r in items)
        scenarios.append(dict(scenario=name,n=len(items),accuracy=statistics.mean(r['correct'] for r in items),
            recall_05=sum(r['matched_05'] for r in items)/gt,recall_075=sum(r['matched_075'] for r in items)/gt,
            rescaled_f1=statistics.mean(r['rescaled_f1'] for r in items)))
    for name,items in [('status_object_details.csv',rows),('scenario_analysis.csv',scenarios)]:
        with (out/name).open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
    result=dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),checkpoint=identity['checkpoint'],
        samples=1647,classes=classes,confusion=[dict(reference=a,prediction=b,count=n) for (a,b),n in cm.items()],
        macro_f1=statistics.mean(v['f1'] for v in classes.values()),paired_gpt_comparison=dict(pair),
        parse_failures=sum(r['prediction'] is None for r in rows),structure_invalid=sum(not r['structure_valid'] for r in rows),
        token_budget_hits=sum(r['hit_token_budget'] for r in rows),unknown_names=unknown.most_common(),
        all_gt_matched_wrong_status=sum(r['all_gt_matched'] and not r['correct'] for r in rows),
        correct_status_incomplete_gt_matching=sum(r['correct'] and not r['all_gt_matched'] for r in rows),
        correct_status_all_gt_matched=sum(r['correct'] and r['all_gt_matched'] for r in rows),
        exact_situation=sum(r['situation_exact'] for r in rows),
        exact_situation_wrong_status=sum(r['situation_exact'] and not r['correct'] for r in rows),
        bert_wrong_mean=statistics.mean(r['rescaled_f1'] for r in rows if not r['correct']),
        bert_correct_mean=statistics.mean(r['rescaled_f1'] for r in rows if r['correct']),
        metrics_recomputed=dict(totals),scenarios=scenarios,examples=examples,
        generation_seconds_sum=sum(p['seconds'] for p in predictions),same_manifest=True,same_id_order=True,
        same_reference_text=True,same_matching_provenance=True,max_output_tokens=identity['max_new_tokens'])
    (out/'analysis_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['scenarios','examples']},ensure_ascii=False,indent=2))
    print('Wrong-state matched-object examples:',json.dumps(examples[:6],ensure_ascii=False,indent=2))
    print('Audit complete: no model inference or metric-rule changes',flush=True)


if __name__=='__main__':
    main()
