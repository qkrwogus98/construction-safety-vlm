"""Run the approved single-epoch study and its validation-only checkpoint selection."""
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    """Resume the verified step-zero run; select a checkpoint only after full completion."""
    experiment=Path(__file__).resolve().parents[1]
    project=experiment.parent
    trainer=project/'construction_vest_training_20261003'
    config=experiment/'sft_config.json'
    output=Path(json.loads(config.read_text())['output_dir'])
    sys.path.insert(0,str(trainer))
    from recovery import atomic_json, file_sha256, log_event
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='1',PYTHONHASHSEED='20260917',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    cmd=[sys.executable,'-u',str(trainer/'train.py'),'train','--config',str(config),
         '--output',str(output),'--profile',str(experiment/'profile/PROFILE.json'),
         '--resume-verification',str(experiment/'resume_check/RESUME_VERIFICATION.json'),
         '--resume','--accept-adaptation']
    log_event(experiment,'launch_started',config_sha256=file_sha256(config),gpu=1,training_output=str(output))
    try:
        subprocess.run(cmd,cwd=project,env=env,check=True)
        status=json.loads((output/'STATUS.json').read_text())
        if status.get('status')=='complete':
            subprocess.run([sys.executable,str(experiment/'tools/select_checkpoint.py'),
                            '--trainer',str(trainer),'--output',str(output)],cwd=project,check=True)
            result={'status':'complete','selection':str(output/'SELECTED_CHECKPOINT.json')}
        else:
            result={'status':status.get('status'),'selection':'pending_training_completion'}
        atomic_json(experiment/'LAUNCH_STATUS.json',result)
        log_event(experiment,'launch_finished',**result)
    except Exception as exc:
        atomic_json(experiment/'LAUNCH_STATUS.json',{'status':'failed','error_type':type(exc).__name__})
        log_event(experiment,'launch_failed',error_type=type(exc).__name__)
        raise


if __name__=='__main__':
    main()
