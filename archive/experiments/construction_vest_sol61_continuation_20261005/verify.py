"""Read-only audit of Sol review commits, exact keep decisions and fixed final labels."""
import argparse
import json
from collections import Counter
import review as r


def run(allow_partial):
    """Recompute committed data and compare saved exports without any model call."""
    r.g.ROOT, r.g.MODEL = r.ROOT, r.MODEL
    manifest, identity = r.load_manifest(4)
    groups=[manifest[i:i+4] for i in range(0,len(manifest),4)]
    checker=r.contract_module()
    records={}
    refs=0
    decisions=Counter()
    for number,sources in enumerate(groups):
        produced=r.committed(number,sources,identity)
        if produced is None:
            continue
        commit=json.loads((r.g.batch_path(number)/'COMMIT.json').read_text())
        refs+=len(commit['sha256'])
        for source,row in zip(sources,produced):
            teacher=r.make_teacher(source,row,identity)
            checker._teacher_answer(teacher,source)
            if row['decision']=='keep' and teacher!=r.ORIGINALS[source['id']]:
                raise ValueError('Keep record changed')
            records[source['id']]=teacher
            decisions[row['decision']]+=1
    if not allow_partial and len(records)!=r.EXPECTED:
        raise ValueError('Full review not finished')
    expected=[records[k] for k in r.SOURCE_ORDER if k in records]
    filename='train.teacher.candidate.jsonl' if len(records)==r.EXPECTED else 'train.partial.teacher.jsonl'
    export=r.ROOT/'exports'/filename
    if r.g.rows(export)!=expected:
        raise ValueError('Export differs from committed review')
    report={'completed':len(records),'expected':r.EXPECTED,'all_selected_reviewed':len(records)==r.EXPECTED,
        'unique_ids':len(records),'referenced_file_hashes_verified':refs,'decision_counts':dict(decisions),
        'teacher_contract_pass':len(records),'source_final_labels_unchanged':True,
        'keep_records_exact':True,'export_matches_commits':True,'export_sha256':r.g.sha(export),
        'original_source_hashes_match':True,'account_matches_requested':True,'model':r.MODEL,
        'reviewer_model_counts':dict(Counter(r.reviewer_model(k) for k in records)),
        'human_review':False,'model_calls_performed_by_verifier':0}
    print(r.g.dump(report))
    r.g.atomic(r.ROOT/('VERIFIED_COMPLETE.json' if not allow_partial else 'VERIFIED_PARTIAL.json'),report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    run(args.allow_partial)
