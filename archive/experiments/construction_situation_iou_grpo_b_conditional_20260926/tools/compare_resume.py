"""Compare continuous and interrupted actual GPU profiles at the optimizer boundary."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import train


def equal_state(a,b):
    """Recursively compare tensors and optimizer/RNG containers without serialization noise."""
    import torch
    import numpy as np
    if isinstance(a,torch.Tensor): return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray): return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict): return a.keys()==b.keys() and all(equal_state(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)): return len(a)==len(b) and all(equal_state(x,y) for x,y in zip(a,b))
    return a==b


def main():
    """Require identical adapter, optimizer, RNG, sampled text and reward/advantage traces."""
    import torch
    p=argparse.ArgumentParser();p.add_argument('continuous',type=Path);p.add_argument('resumed',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    paths=[args.continuous,args.resumed]
    reports=[json.loads((x/'profile_report.json').read_text()) for x in paths]
    if not all(r['success'] for r in reports): raise AssertionError('Both profiles must finish')
    horizons = [r['horizon'] for r in reports]
    if len(set(horizons)) != 1 or horizons[0] < 2: raise AssertionError('Need the same multi-step profile horizon')
    last = horizons[0]
    checkpoints=[x/f'checkpoint-{last}' for x in paths]
    states=[torch.load(x/'state.pt',map_location='cpu',weights_only=False) for x in checkpoints]
    steps=[json.loads((x/'steps'/f'step-{last:06d}.json').read_text()) for x in paths]
    values=dict(identity_exact=reports[0]['identity']==reports[1]['identity'],
                adapter_sha256_exact=train.sha256(checkpoints[0]/'adapter_model.safetensors')==train.sha256(checkpoints[1]/'adapter_model.safetensors'),
                optimizer_and_rng_exact=equal_state(*states),
                rollout_reward_advantage_exact=steps[0]['records']==steps[1]['records'],
                gradient_norm_exact=steps[0]['gradient_norm']==steps[1]['gradient_norm'],
                loss_exact=steps[0]['mean_loss']==steps[1]['mean_loss'])
    values['batch_normalization_exact'] = steps[0]['batch_normalization'] == steps[1]['batch_normalization']
    values['success']=all(values.values())
    values['identity_sha256'] = train.canonical_hash(reports[0]['identity'])
    values['profile_horizon'] = last
    train.write_json(args.output,values)
    train.log('resume_verification_complete',**values)
    if not values['success']: raise AssertionError('Resume is not exactly reproducible')

if __name__=='__main__': main()
