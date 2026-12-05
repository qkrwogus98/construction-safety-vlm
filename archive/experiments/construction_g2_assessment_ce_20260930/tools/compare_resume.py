"""Compare a two-step continuous profile with a separate-process stopped/resumed profile."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def equal(left, right, path='root'):
    """Require exact nested equality, including tensors, NumPy RNG arrays and sequence types."""
    import numpy as np
    import torch
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left.cpu(), right.cpu()), path
    elif isinstance(left, np.ndarray):
        assert isinstance(right, np.ndarray) and left.dtype == right.dtype and np.array_equal(left, right), path
    elif isinstance(left, dict):
        assert isinstance(right, dict) and left.keys() == right.keys(), path
        for key in left:
            equal(left[key], right[key], f'{path}.{key}')
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right), path
        for i, (a, b) in enumerate(zip(left, right)):
            equal(a, b, f'{path}[{i}]')
    else:
        assert left == right, (path, left, right)


def read(path):
    """Read a JSON artifact without rewriting the source experiment."""
    return json.loads(path.read_text())


def main():
    """Compare exact scientific state and omit only declared resource/timing fields."""
    import torch
    from safetensors.torch import load_file
    parser = argparse.ArgumentParser()
    parser.add_argument('--continuous-dir', type=Path, required=True)
    parser.add_argument('--resumed-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(dict(event='process_resume_comparison_started', time=datetime.now(timezone.utc).isoformat())), flush=True)
    a, b = args.continuous_dir, args.resumed_dir
    equal(read(a/'identity.json'), read(b/'identity.json'))
    reports=[read(folder/'profile_report.json') for folder in (a,b)]
    assert all(r['success'] and r['step']==2 and r['profile_validation']['complete'] for r in reports)
    for name in ('adapter_model.safetensors',):
        equal(load_file(str(a/'checkpoint-2'/name)), load_file(str(b/'checkpoint-2'/name)), name)
    states=[torch.load(folder/'checkpoint-2/state.pt',map_location='cpu',weights_only=False) for folder in (a,b)]
    equal(states[0],states[1],'optimizer_rng_and_step')
    omit={'seconds','phase_seconds','peak_allocated_gib','peak_reserved_gib'}
    for step in (1,2):
        items=[read(folder/'steps'/f'step-{step:06d}.json') for folder in (a,b)]
        equal(*[{k:v for k,v in item.items() if k not in omit} for item in items], path=f'step{step}')
    values=[read(folder/'validation/step-000002.json') for folder in (a,b)]
    for r in values:
        assert r['complete'] and r['scope']=='resource_probe_not_performance'
    equal([{k:v for k,v in x.items() if k!='seconds'} for x in values[0]['records']],
          [{k:v for k,v in x.items() if k!='seconds'} for x in values[1]['records']], 'validation_predictions')
    result=dict(success=True,time=datetime.now(timezone.utc).isoformat(),
        continuous=str(a),resumed=str(b),adapter_exact=True,optimizer_rng_exact=True,
        step_records_exact=True,validation_answers_exact=True,verification_scope='separate OS processes, same GPU/software environment',
        excluded_resource_fields=sorted(omit),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(event='process_resume_comparison_passed',**result)),flush=True)


if __name__=='__main__':
    main()
