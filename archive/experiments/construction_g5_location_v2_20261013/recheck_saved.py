"""Rescore frozen SFT/G5 answers under v2; preserve originals and verify geometry independently."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys


def log(event,**values):
    """Record progress with UTC timestamps for a resumable offline investigation."""
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),event=event,**values)),flush=True)


def write(path,value):
    """Atomically write an additive v2 artifact, never an original run file."""
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def sha(path):
    """Hash a source or record file for reproducibility."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_iou(a,b):
    """Independently compute intersection/union without the runtime geometry helper."""
    overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    total=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap
    return overlap/total if total else 0.


def reference_object(fields,row,ontology):
    """Verify min-cost flow with independent exact subset dynamic programming.

    This dataset has at most ten GT objects, so the 2**GT state space is bounded.
    The calculation allows unmatched predictions and uses each GT at most once.
    """
    pred=[];seen=set()
    for o in fields['objects']:
        name=ontology.resolve(o['name']);scale=[row['width']/1000,row['height']/1000]*2
        box=[v*s for v,s in zip(o['bbox'],scale)]
        key=(name['concept'] or name['normalized'],*(round(v,4) for v in box))
        if key not in seen:pred.append((name['concept'],box));seen.add(key)
    truth=[(ontology.resolve(o['name'])['concept'],o['bbox_xyxy_px']) for o in row['objects']]
    if not pred:return 0.
    if len(truth)>16:raise ValueError('Independent verifier requires at most 16 GT objects')
    weights=[[reference_iou(pb,tb) if ontology.semantic_score(pn,tn)[0]==1 else 0.
              for tn,tb in truth] for pn,pb in pred]
    states={0:0.}
    for scores in weights:
        updated=dict(states)
        for mask,value in states.items():
            for j,weight in enumerate(scores):
                if weight>0 and not mask & (1<<j):
                    target=mask|(1<<j)
                    updated[target]=max(updated.get(target,0.),value+weight)
        states=updated
    return max(states.values())/len(truth)


def main():
    """Recheck all epoch test/validation outputs with unchanged sample denominators."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=Path('/mnt/nvme0ssd/vlm_con_2'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();started=datetime.now(timezone.utc).isoformat()
    root=Path(__file__).resolve().parent
    cfg=json.loads((root/'configs/g5_location_v2.json').read_text())
    sys.path[:0]=[str(root),cfg['sft_code'],cfg['training_backend']]
    from location_contract import VERSION,parse_location_fields
    from core import score_components
    from rewards import score_response
    from focus_contract import parse_focus_response
    from situation_prompt_v5 import parse_structure
    from object_matching_v2 import ObjectOntology
    ontology=ObjectOntology.load(Path(cfg['sft_code'])/'object_ontology_v2.json')
    dataset=Path(cfg['dataset_dir']);manifest=json.loads((dataset/'manifest.json').read_text())
    datasets={}
    for split in ['test','validation']:
        assert sha(dataset/f'{split}.jsonl')==manifest['export_sha256'][split]
        datasets[split]={r['id']:r for r in map(json.loads,(dataset/f'{split}.jsonl').read_text().splitlines())}
    runs=args.base/'runs';g5=runs/'g5_batched_3epoch_1024_20261001'
    sources=[('sft_test','test',runs/'eval_test_focus_sft_full_1024_20260925',None)]
    for epoch,step,name in [(1,6588,'eval_test_g5_batched_epoch1_step6588_1024_20261003'),
                           (2,13176,'eval_test_g5_epoch2_step13176_1024_20261005'),
                           (3,19764,'eval_test_g5_epoch3_step19764_1024_20261007')]:
        sources.extend([(f'g5_epoch{epoch}_test','test',runs/name,None),
                        (f'g5_epoch{epoch}_validation','validation',g5/'validation'/f'step-{step:06d}',
                         g5/'validation'/f'step-{step:06d}.json')])
    identity=dict(version=VERSION,code={p.name:sha(p) for p in sorted(root.glob('*.py'))},
                  dataset_sha256=manifest['export_sha256'],scope='saved_answer_rescore_no_generation')
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'IDENTITY.json').exists():
        assert json.loads((args.output/'IDENTITY.json').read_text())==identity,'Refuse changed rescore identity'
    write(args.output/'IDENTITY.json',identity)
    results=[];log('rescore_start',sources=len(sources),output=str(args.output),model_loaded=False)
    for label,split,folder,report_path in sources:
        report_path=report_path or folder/'REPORT.json';old_report=json.loads(report_path.read_text())
        assert old_report['complete'] and old_report['samples']==1647
        result=[];counts=Counter();max_error=0.;source_hash=hashlib.sha256()
        for path in sorted((folder/'records').glob('*.json')):
            source_hash.update(path.name.encode()+bytes.fromhex(sha(path)))
            outer=json.loads(path.read_text());r=outer.get('record',outer)
            assert outer['identity_hash']==old_report['identity_hash']
            if 'record_hash' in outer:
                assert hashlib.sha256(json.dumps(r,sort_keys=True,ensure_ascii=False).encode()).hexdigest()==outer['record_hash']
            row=datasets[split][r['id']];fields=parse_location_fields(r['answer'])
            rewards=score_components(r['answer'],row,ontology,score_response,parse_focus_response,parse_structure)
            assert rewards['assessment']==r['rewards']['assessment']
            ref_object=reference_object(fields,row,ontology)
            ref_focus=reference_iou(fields['focus_bbox'],row['focus_bbox_normalized_1000']) if fields['focus_bbox'] else 0.
            error=max(abs(ref_object-rewards['object_iou']),abs(ref_focus-rewards['situation_iou']))
            max_error=max(max_error,error);assert error<1e-8,(label,r['id'],error)
            for k in rewards:counts[k+'_changed']+=abs(rewards[k]-r['rewards'][k])>1e-8
            counts['hit_token_budget']+=r['hit_token_budget'];counts['duplicate_object_responses']+=fields['duplicate_object_lines']>0
            result.append(dict(id=r['id'],source_file=str(path),source_sha256=sha(path),
                answer_sha256=hashlib.sha256(r['answer'].encode()).hexdigest(),old_rewards=r['rewards'],
                rewards=rewards,location_fields=fields,hit_token_budget=r['hit_token_budget'],
                independent_object_iou=ref_object,independent_situation_iou=ref_focus))
        assert len(result)==1647 and {r['id'] for r in result}==set(datasets[split])
        for k in old_report['means']:
            assert abs(statistics.fmean(r['old_rewards'][k] for r in result)-old_report['means'][k])<1e-8
        summary=dict(label=label,split=split,samples=len(result),complete=True,reward_contract=VERSION,
            source=str(folder),original_report_sha256=sha(report_path),source_record_digest=source_hash.hexdigest(),
            old_means=old_report['means'],new_means={k:statistics.fmean(r['rewards'][k] for r in result) for k in result[0]['rewards']},
            counts=dict(counts),maximum_independent_geometry_error=max_error,
            assessment_macro_f1_unchanged=old_report['macro_f1'],generation_changed=False)
        write(args.output/label/'records.json',result);write(args.output/label/'REPORT.json',summary)
        results.append(summary);log('source_complete',**{k:summary[k] for k in ['label','samples','new_means','counts']})
    write(args.output/'REPORT.json',dict(complete=True,started_at=started,completed_at=datetime.now(timezone.utc).isoformat(),
        identity=identity,results=results,scope='Existing responses rescored; decoder fix not retroactively applied'))
    log('rescore_complete',total_samples=sum(r['samples'] for r in results))


if __name__=='__main__':main()
