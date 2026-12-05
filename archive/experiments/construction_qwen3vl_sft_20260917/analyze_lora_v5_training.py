"""Recompute the supplied v5 SFT training/validation summary without model inference."""
import csv
import hashlib
import json
import math
import os
import statistics
from collections import Counter
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/codex-vlm-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def analyze():
    """Verify stored aggregates, retain sample-level errors and export a reproducible curve."""
    base=Path(__file__).resolve().parent
    root=base/'server_evidence/lora_v5_completed_20260918'
    read=lambda name:json.loads((root/name).read_text())
    report=read('training_report.json');state=read('trainer_state.json');identity=read('run_identity.json')
    assert report['identity']==identity
    assert identity['config']==read('configs/experiment_a_situation_v5.json')
    assert report['success'] and report['reached_training_horizon']
    assert report['optimizer_steps']==state['global_step']==3294
    logs=[v for v in state['log_history'] if 'loss' in v]
    assert [v['step'] for v in logs]==list(range(1,3295))
    assert all(math.isfinite(v[k]) for v in logs for k in ['loss','grad_norm','learning_rate'])
    ids=read('monitor/subset.json')['ids']
    timeline=[]
    for f in sorted((root/'monitor').glob('step-*.json')):
        if f.name.count('.')!=1:continue
        v=json.loads(f.read_text())
        if 'validation' not in v:continue
        step=v['step']; m=v['validation']
        pred=read(f'monitor/step-{step:08d}.predictions.json')
        bert=read(f'monitor/step-{step:08d}.bertscore.json')['rows']
        assert [r['id'] for r in pred]==[r['id'] for r in bert]==ids
        acc=sum(r['assessment']==r['reference_assessment'] for r in pred)/len(pred)
        assert abs(acc-m['status_accuracy'])<1e-12
        gt=sum(len(r['matching']['0.5']['matched_pairs'])+len(r['matching']['0.5']['unmatched_truth_indices']) for r in pred)
        assert gt==46
        for threshold,name in [('0.5','recall_05'),('0.75','recall_075')]:
            assert abs(sum(r['matching'][threshold]['matched'] for r in pred)/gt-m[name])<1e-12
        raw=statistics.mean(r['raw_f1'] for r in bert);scaled=statistics.mean(r['rescaled_f1'] for r in bert)
        assert abs(raw-m['bertscore']['mean_raw_f1'])<1e-12
        assert abs(scaled-m['bertscore']['mean_rescaled_f1'])<1e-12
        timeline.append(dict(step=step,full_validation_loss=v.get('full_validation',{}).get('eval_loss'),
            monitor_loss=m['answer_token_loss'],accuracy=acc,recall_05=m['recall_05'],recall_075=m['recall_075'],
            raw_f1=raw,rescaled_f1=scaled,truncated=m['truncated'],empty_candidates=m['bertscore']['empty_candidates']))
    final=read('monitor/step-00003294.predictions.json'); bert={v['id']:v for v in read('monitor/step-00003294.bertscore.json')['rows']}
    cm=Counter((r['reference_assessment'],r['assessment']) for r in final)
    errors=[]
    for r in final:
        if r['assessment']==r['reference_assessment']:continue
        m=r['matching']['0.5']
        errors.append(dict(id=r['id'],assessment=r['assessment'],reference_assessment=r['reference_assessment'],
            candidate=bert[r['id']]['candidate'],reference=bert[r['id']]['reference'],raw_f1=bert[r['id']]['raw_f1'],
            rescaled_f1=bert[r['id']]['rescaled_f1'],matched=m['matched'],annotated_gt=m['matched']+len(m['unmatched_truth_indices'])))
    full=[v for v in timeline if v['full_validation_loss'] is not None]
    summary=dict(success=True,steps=3294,train_count=13176,validation_count=1647,monitor_count=20,monitor_gt=46,
        generated_evaluations=len(timeline),full_loss_evaluations=len(full),full_loss_monotonic=all(a['full_validation_loss']>=b['full_validation_loss'] for a,b in zip(full,full[1:])),
        best_full_loss=min(full,key=lambda v:v['full_validation_loss']),final=timeline[-1],
        best_monitor_accuracy=max(v['accuracy'] for v in timeline),best_monitor_accuracy_steps=[v['step'] for v in timeline if v['accuracy']==max(x['accuracy'] for x in timeline)],
        train_runtime_seconds=report['metrics']['train_runtime'],full_validation_seconds=sum(v.get('eval_runtime',0) for v in state['log_history']),
        generation_monitor_seconds=sum(report['monitoring_seconds']),optimizer_window_seconds=sum(report['step_seconds']),
        peak_allocated_gib=report['peak_allocated_gib'],peak_reserved_gib=report['peak_reserved_gib'],
        train_loss=report['metrics']['train_loss'],confusion=[dict(reference=a,prediction=b,count=n) for (a,b),n in cm.items()],
        errors=errors,final_exact_situation_matches=sum(bert[r['id']]['candidate']==bert[r['id']]['reference'] for r in final),
        timeline=timeline,source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['training_report.json','trainer_state.json','run_identity.json','monitor/subset.json']})
    (root/'analysis_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    with (root/'validation_timeline.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(timeline[0]));writer.writeheader();writer.writerows(timeline)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    windows=[logs[i:i+100] for i in range(0,len(logs),100)]
    axes[0].plot([w[-1]['step'] for w in windows],[statistics.mean(v['loss'] for v in w) for w in windows],label='Training loss (100-step mean)')
    axes[0].plot([v['step'] for v in full],[v['full_validation_loss'] for v in full],'o-',label='Full validation loss (1,647 images)')
    axes[0].set_ylabel('Cross-entropy loss');axes[0].set_title('Loss: no sustained validation increase')
    for key,label in [('accuracy','Status accuracy'),('recall_05','Name+IoU recall@0.5'),('rescaled_f1','Rescaled BERTScore-F1')]:
        axes[1].plot([v['step'] for v in timeline],[v[key] for v in timeline],marker='.',label=label)
    axes[1].set_title('Fixed 20-image validation monitor (not test)');axes[1].set_ylabel('Metric value')
    for ax in axes:ax.set_xlabel('Optimizer step');ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(root/'training_validation_curves.png',dpi=170);plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['timeline','source_sha256','errors']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    print('Starting stored training-result audit',flush=True)
    analyze()
    print('Audit, summary, CSV and plot complete',flush=True)
