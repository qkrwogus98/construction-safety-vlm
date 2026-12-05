"""Execute only G2+CE for three complete epochs, reusing the audited existing G2 baseline."""
from __future__ import annotations
import argparse
from pathlib import Path
from run_pilots import Queue, read, sha


class FullEpochQueue(Queue):
    """Reuse safe subprocess controls while removing all redundant baseline training."""
    def run(self):
        """Require current GPU verification, resource profile and process-resume equality."""
        self.check();cert=read(self.args.verification)
        assert cert['success'] and cert['alpha_zero_equal_adapter_and_rollouts'] and cert['exact_disk_resume']
        assert cert['frozen_reference_unchanged'] and cert['source_sft_files_unchanged']
        assert all(sha(Path(p))==h for p,h in cert['identity']['code'].items()),'Verified runtime changed'
        cfg=self.configs[0];config=read(cfg)
        assert config['study_stage']=='full_epochs' and config['epochs']==3 and config['train_steps']==19764 and config['max_new_tokens']==1024
        assert config['assessment_ce_alpha']==cert['alpha']
        checked=cert['identity']['config_without_arm_and_profile_path']
        ignored={'arm','profile_report'}
        assert {k:v for k,v in config.items() if k not in ignored}=={k:v for k,v in checked.items() if k not in ignored},'GPU execution settings changed since verification'
        assert config['eval_steps']==2000
        assert config['evaluate_at_start'] is False
        reuse_path=self.root/'verification/G2_REUSE_VERIFIED.json';reuse=read(reuse_path)
        assert reuse['reusable_as_historical_comparator'] and reuse['full_validation_complete']
        assert sha(Path(reuse['old_identity_path']))==reuse['old_identity_sha256']
        assert sha(cfg)==reuse['new_config_sha256']
        profile=Path(config['profile_report']).parent
        self.trainer(cfg,'profile',profile)
        restart=self.base/'runs/assessment_ce_3epoch_1024_process_resume_20260930'
        resume_cert=self.output/'PROCESS_RESUME_VERIFIED.json'
        if not resume_cert.exists():
            if not restart.exists():self.trainer(cfg,'profile',restart,extra=('--stop-after-step','1'),expected=130)
            assert read(restart/'LATEST.json')['step'] in (1,2)
            if not (restart/'profile_report.json').exists() or not read(restart/'profile_report.json')['success']:
                self.execute('ce_full_profile_process_resume',[self.root/'train.py','--config',cfg,'--output',restart,'--mode','profile','--allow-optimizer-updates','--resume'],run=restart)
            self.execute('compare_full_process_resume',[self.root/'tools/compare_resume.py','--continuous-dir',profile,'--resumed-dir',restart,'--output',resume_cert])
        assert read(resume_cert)['success']
        self.event('all_pretraining_checks_passed',alpha=config['assessment_ce_alpha'],reused_baseline=reuse['old_run'])
        out=self.base/'runs/g2_assessment_ce_3epoch_1024_20260930'
        self.trainer(cfg,'train',out)
        for step in sorted({*range(2000,19765,2000),6588,13176,19764}):
            self.execute(f'ce_full_metrics_{step}',[self.root/'tools/supplement_validation.py','--source',out/'validation'/f'step-{step:06d}.json','--output',out/'validation_metrics'/f'step-{step:06d}'])
        self.event('complete',run=str(out),alpha=config['assessment_ce_alpha'],reused_baseline=reuse['old_run'])


def main():
    """Launch the explicitly authorized three-epoch experiment on GPU 0 only."""
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--verification',type=Path,required=True)
    p.add_argument('--allow-optimizer-updates',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if not args.allow_optimizer_updates:p.error('Explicit optimizer authorization required')
    args.execution_name='three_epoch_1024_execution';args.config_names=('configs/ce_3epoch_1024.json',)
    queue=FullEpochQueue(args)
    try:queue.run()
    except Exception as error:
        queue.event('failed',error=type(error).__name__,reason=str(error));raise


if __name__=='__main__':
    main()
