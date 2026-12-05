"""Bounded real-GPU STOP-file/resume test against an existing uninterrupted profile."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import torch
from safetensors.torch import load_file
from common import log, write_json


def main():
    """Stop at step two, resume to four and compare actual adapters and saved validation answers."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--full-run',required=True)
    parser.add_argument('--resumed-run',required=True)
    parser.add_argument('--report',required=True)
    args=parser.parse_args()
    full,partial=Path(args.full_run).resolve(),Path(args.resumed_run).resolve()
    report_path=Path(args.report).resolve()
    reference=json.loads((full/'profile_report.json').read_text())
    if reference['optimizer_steps']!=4 or not reference['reached_training_horizon']:
        raise ValueError('A completed uninterrupted four-step profile is required')
    if partial.exists():
        raise ValueError('Choose a fresh resumed-run directory')
    command=[sys.executable,str(Path(__file__).parent/'train.py'),'--config',args.config,
             '--mode','profile','--max-steps','4','--output',str(partial)]
    log_path=report_path.with_suffix('.stop.log')
    log('resume_test_start',phase='stop_file',output=str(partial))
    requested=False
    start=time.monotonic()
    with log_path.open('w') as stream:
        process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
        while process.poll() is None:
            if time.monotonic()-start>600:
                process.terminate()
                process.wait(timeout=120)
                raise TimeoutError('STOP-file profile exceeded bounded test duration')
            if not requested:
                for line in log_path.read_text(errors='replace').splitlines():
                    try:
                        event=json.loads(line)
                    except ValueError:
                        continue
                    if event.get('event')=='monitor_sample' and event.get('step')==2:
                        (partial/'STOP').touch()
                        requested=True
                        log('stop_file_created',step=2)
                        break
            time.sleep(.25)
    if process.returncode!=0 or not requested:
        raise RuntimeError(f'STOP run failed; inspect {log_path}')
    stopped=json.loads((partial/'profile_report.json').read_text())
    if stopped['optimizer_steps']!=2 or stopped['stop_reason']!='STOP_file':
        raise AssertionError('Did not stop at requested completed optimizer boundary')
    log('resume_test_start',phase='resume_auto',checkpoint=2)
    with report_path.with_suffix('.resume.log').open('w') as stream:
        subprocess.run(command+['--resume','auto'],stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=600)
    a=load_file(full/'adapter/adapter_model.safetensors')
    b=load_file(partial/'adapter/adapter_model.safetensors')
    exact=a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    difference=max(float((a[k]-b[k]).abs().max()) for k in a)
    checks=[]
    for step in range(1,5):
        name=f'step-{step:08d}.json'
        left=json.loads((full/'monitor'/name).read_text())
        right=json.loads((partial/'monitor'/name).read_text())
        pred_name=f'step-{step:08d}.predictions.json'
        left_pred=json.loads((full/'monitor'/pred_name).read_text()) if (full/'monitor'/pred_name).exists() else None
        right_pred=json.loads((partial/'monitor'/pred_name).read_text()) if (partial/'monitor'/pred_name).exists() else None
        lv,rv=left.get('validation',{}),right.get('validation',{})
        checks.append(dict(step=step,train_loss_equal=left['training']['loss']==right['training']['loss'],
                           validation_loss_equal=lv.get('answer_token_loss')==rv.get('answer_token_loss'),
                           bertscore_equal=all(lv.get('bertscore',{}).get(key)==rv.get('bertscore',{}).get(key) for key in ['mean_raw_f1','mean_rescaled_f1']),
                           generation_and_matching_equal=left_pred==right_pred))
    success=exact and all(all(v for k,v in row.items() if k!='step') for row in checks)
    report=dict(success=success,adapter_tensor_count=len(a),adapter_bitwise_equal=exact,max_abs_difference=difference,
                checks=checks,stop_reason=stopped['stop_reason'],stop_step=stopped['optimizer_steps'],
                full_run=str(full),resumed_run=str(partial),scope='same GPU, package environment, data, code/config; no cross-hardware claim')
    write_json(report_path,report)
    log('resume_test_complete',**report)
    if not success:
        raise AssertionError('Resume changed adapter or monitored predictions')


if __name__=='__main__':
    main()
