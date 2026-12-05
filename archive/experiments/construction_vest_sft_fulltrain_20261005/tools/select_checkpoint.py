"""Select only the two approved trained checkpoints, using full validation."""
import argparse
import json
import math
from pathlib import Path
import sys


def summarize(report, expected_step, identity_key):
    """Require the full held-out validation and retain invalid outputs in denominators."""
    if report.get('status') != 'complete' or report.get('split') != 'validation':
        raise ValueError('Completed validation report required')
    if report.get('count') != 1647 or report.get('step') != expected_step or report.get('identity_key') != identity_key:
        raise ValueError('Report count/step/identity mismatch')
    if report.get('decoding') != 'greedy' or report.get('max_new_tokens') != 1024:
        raise ValueError('Evaluation settings differ')
    invalid = report['invalid_assessment_count']
    if type(invalid) is not int or not 0 <= invalid <= 1647:
        raise ValueError('Invalid assessment count')
    result = {'step':expected_step, 'macro_f1':report['macro_f1'],
              'assessment_accuracy':report['assessment_accuracy'],
              'abnormal_recall':report['per_class']['abnormal']['recall'],
              'normal_recall':report['per_class']['normal']['recall'],
              'assessment_parse_success_rate':1-invalid/1647,
              'format_valid_rate':report['format_valid_rate']}
    if any(not isinstance(v, (int,float)) or not math.isfinite(v) or not 0<=v<=1 for k,v in result.items() if k!='step'):
        raise ValueError('Invalid metric')
    return result


def choose(rows):
    """Rank only half/full-epoch checkpoints by macro F1; ties prefer the earlier one."""
    if len(rows) != 2 or {r['step'] for r in rows} != {3294,6588}:
        raise ValueError('Only the two approved trained checkpoints may compete')
    return max(rows, key=lambda r:(r['macro_f1'], -r['step']))


def main():
    """Publish a comparison and selected-checkpoint pointer without running test or GRPO."""
    ap=argparse.ArgumentParser()
    ap.add_argument('--trainer', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args=ap.parse_args()
    sys.path.insert(0,str(args.trainer.resolve()))
    from recovery import _verify_checkpoint, atomic_json, file_sha256, log_event
    output=args.output
    identity=json.loads((output/'IDENTITY.json').read_text())
    status=json.loads((output/'STATUS.json').read_text())
    if status.get('status') != 'complete' or status.get('step') != 6588:
        raise ValueError('One-epoch training and final validation must complete first')
    log_event(output,'checkpoint_selection_started',candidates=[3294,6588])
    rows=[]
    for step in (3294,6588):
        path=output/'validation'/f'step-{step:08d}'/'REPORT.json'
        row=summarize(json.loads(path.read_text()),step,identity['key'])
        checkpoint=output/f'checkpoint-{step}'
        _verify_checkpoint(checkpoint,identity['key'])
        row.update(report=str(path),report_sha256=file_sha256(path),checkpoint=str(checkpoint),
                   checkpoint_manifest_sha256=file_sha256(checkpoint/'MANIFEST.json'))
        rows.append(row)
    selected=choose(rows)
    result={'status':'complete','identity_key':identity['key'],'criterion':'validation_macro_f1',
            'tie_break':'earlier_step','test_used':False,'baseline_step0_excluded':True,
            'selected_step':selected['step'],'selected_checkpoint':selected['checkpoint'],'comparison':rows,
            'final_adapter_note':'final_adapter is the epoch-end adapter; follow selected_checkpoint for the validation-selected model'}
    atomic_json(output/'SELECTED_CHECKPOINT.json',result)
    lines=['# Validation checkpoint comparison','',
           '| Step | Macro F1 | Assessment | Abnormal recall | Normal recall | Assessment parse success | Full format valid |',
           '|---:|---:|---:|---:|---:|---:|---:|']
    keys=('macro_f1','assessment_accuracy','abnormal_recall','normal_recall','assessment_parse_success_rate','format_valid_rate')
    for row in rows:
        lines.append('| '+str(row['step'])+' | '+' | '.join(f'{100*row[k]:.3f}%' for k in keys)+' |')
    lines += ['',f"Selected step: **{selected['step']}**. Full validation: 1,647 images. Test was not used.",
              '', 'Step 0 is a baseline, not a selection candidate. The final_adapter directory remains the epoch-end artifact.']
    (output/'CHECKPOINT_COMPARISON.md').write_text('\n'.join(lines)+'\n')
    log_event(output,'checkpoint_selection_completed',selected_step=selected['step'],test_used=False)


if __name__=='__main__':
    main()
