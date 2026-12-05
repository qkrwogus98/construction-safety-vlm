"""Independently verify and activate a completed version; no model training is launched."""
import collections
import csv
import json
from pathlib import Path
import shutil
import sys
from common import log, read_rows, sha, write_json
from resplit_811 import SPLITS, pair_key


def main():
    """Check untouched records and hard invariants, then back up and switch dataset configs."""
    root=Path(sys.argv[1]).resolve()
    old=root/'data/approved_v2_normalized1000'
    new=root/'data/approved_v3_grouped811_normalized1000'
    log('activation_audit_start',dataset=str(new))
    manifest=json.loads((new/'manifest.json').read_text())
    report=json.loads((new/'split_audit.json').read_text())
    old_manifest=json.loads((old/'manifest.json').read_text())
    previous={r['id']:r for s in SPLITS for r in read_rows(old/f'{s}.jsonl')}
    current={s:read_rows(new/f'{s}.jsonl') for s in SPLITS}
    ids=[r['id'] for rows in current.values() for r in rows]
    assert len(ids)==len(set(ids))==len(previous)==16470
    assert set(ids)==set(previous)
    assert all(row==previous[row['id']] for rows in current.values() for row in rows)
    assert {s:len(v) for s,v in current.items()}==dict(train=13176,validation=1647,test=1647)
    assert all(len({r['scenario'] for r in v})==100 for v in current.values())
    assert report['deterministic_membership_replay'] and not any(report['leakage_crossings'].values())
    assert report['dhash_near_pairs_crossing']==0
    for key in (pair_key,lambda r:r['metadata']['raw_data_id'],lambda r:r['image_sha256']):
        sets={s:{key(r) for r in rows} for s,rows in current.items()}
        assert not (sets['train']&sets['validation'] or sets['train']&sets['test'] or sets['validation']&sets['test'])
    membership={r['id']:s for s,rows in current.items() for r in rows}
    for edge in (json.loads(line) for line in (new/'near_duplicate_edges.jsonl').read_text().splitlines()):
        assert membership[edge['left']]==membership[edge['right']]
    for s in SPLITS:
        assert sha(new/f'{s}.jsonl')==manifest['export_sha256'][s]
        assert sha(old/f'{s}.jsonl')==old_manifest['export_sha256'][s]
    assert sha(new/'contract.json')==sha(old/'contract.json')==manifest['contract_sha256']
    assert sha(new/'COMMON_PROMPT.txt')==sha(old/'COMMON_PROMPT.txt')
    raw_sha={s:sha(root/f'{s}.jsonl') for s in ('train','test')}
    assert raw_sha==old_manifest['source_sha256']
    assignment=json.loads((new/'assignments.jsonl').read_text().splitlines()[0])
    assert assignment['split'] in SPLITS
    with (new/'scenario_split_counts.csv').open('w') as stream:
        writer=csv.writer(stream); writer.writerow(['scenario','train','validation','test','total'])
        for scenario in sorted(report['scenarios']['train']):
            counts=[report['scenarios'][s][scenario] for s in SPLITS]
            writer.writerow([scenario,*counts,sum(counts)])
    groups=collections.Counter((s,r['metadata']['location_id'],r['scenario']) for s,rows in current.items() for r in rows)
    with (new/'site_scenario_split_counts.csv').open('w') as stream:
        writer=csv.writer(stream); writer.writerow(['split','site','scenario','count'])
        writer.writerows([*key,value] for key,value in sorted(groups.items()))
    notes=['# Construction VQA grouped 8:1:1 split','',
           '- Date: 2026-09-17 (Asia/Seoul).',f'- Dataset: `{new}`.',
           '- No images, prompts, answers, object annotations or source metadata changed.',
           '- Model coordinates remain normalized 0–1000; annotation coordinates remain original pixels.',
           '- Filename-based N/Y capture pairs, clips, byte-identical images and dHash64 Hamming≤4 neighbors stay in one split.',
           '- This is NOT a site-holdout evaluation. Unrecorded semantic correspondence is not guaranteed.',
           '- Exact 8:1:1 image counts are hard constraints; scenario proportions are optimized but need not be exactly 8:1:1.',
           '- The test set changed. Prior test scores and development-smoke results do not constitute scores on this test.',
           '- Earlier inspected/development examples may now be in test; this resplit does not establish a never-inspected benchmark.',
           '- Training has not been launched. Old checkpoints/profile reports cannot be reused as matching new-data runs.','',
           '| Split | Images | Normal | Abnormal | Base scenarios | N/Y scenarios |',
           '|---|---:|---:|---:|---:|---:|']
    for s in SPLITS:
        c=report['assessments'][s]
        notes.append(f'| {s} | {report["counts"][s]} | {c["normal"]} | {c["abnormal"]} | 50/50 | 100/100 |')
    notes+=['',f'- Components: {report["components"]}; largest: {report["largest_component"]} images.',
            f'- dHash neighbor edges: {report["dhash_near_pairs"]}; cross-split edges: 0.',
            f'- Sites shared between split pairs: `{report["site_overlap"]}`.',
            '- Every source image SHA256 was reverified. All 16,470 exported rows match the prior version exactly by ID.',
            '- Identical-input allocation was run twice and produced identical split memberships.',
            '- See `split_audit.json`, `manifest.json`, `assignments.jsonl`, `scenario_split_counts.csv` and `site_scenario_split_counts.csv`.',
            '- The solver minimizes count imbalance; a feasible time-limited result is allowed and does not imply a globally optimal stratification.',
            f'- Solver status: {report["solver"]["message"]}; relative gap: {report["solver"]["mip_gap"]}.','']
    (new/'README.md').write_text('\n'.join(notes))
    shutil.copyfile(new/'README.md',root/'SPLIT_811_REPORT.md')
    backup=root/'backups/before_grouped811'
    backup.mkdir(exist_ok=True)
    updated={}
    for name in ('experiment_a.json','experiment_a_normalized1000.json'):
        path=root/'configs'/name
        config=json.loads(path.read_text())
        if config['dataset_dir']!=str(old):
            raise ValueError('Active config changed unexpectedly; inspect before activation')
        if (backup/name).exists():
            raise ValueError('Config backup already exists')
        shutil.copyfile(path,backup/name)
        config['dataset_dir']=str(new)
        write_json(path,config)
        updated[name]=sha(path)
    shutil.copyfile(root/'configs/experiment_a.json',root/'configs/experiment_a_grouped811.json')
    write_json(root/'reports/split_811_activation.json',dict(
        dataset=str(new),counts=report['counts'],new_manifest_sha256=sha(new/'manifest.json'),
        all_records_identical_by_id=True,original_raw_source_sha256=raw_sha,
        active_config_sha256=updated,config_backups=str(backup),training_started=False,
        requires_new_profile=True,existing_checkpoints_not_resumable_with_new_split=True))
    log('split_activation_complete',counts=report['counts'],config_sha256=updated)


if __name__=='__main__':
    main()
