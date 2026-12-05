"""Protect checkpoint integrity, monitoring RNG, history rollback and object matching."""
import json
import random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from common import write_json, sha
from monitor import (choose_monitor, preserve_rng, mark_checkpoint, verify_checkpoint,
                     latest_checkpoint, reconcile_history, StepMonitor)
from monitor_metrics import parse_legacy_objects, maximum_matches


def test_fixed_balanced_subset():
    """Selection is unchanged by source ordering and preserves both assessment states."""
    rows = [dict(id=f'{s}-{i}', assessment=s) for s in ['normal','abnormal'] for i in range(8)]
    selected = choose_monitor(rows,4,42)
    assert selected == choose_monitor(rows[::-1],4,42)
    assert [r['assessment'] for r in selected].count('normal') == 2
    with pytest.raises(ValueError):
        choose_monitor(rows,3,42)


def test_evaluation_preserves_random_streams():
    """Python, NumPy and Torch sampling in evaluation cannot perturb later training."""
    random.seed(15); np.random.seed(15); torch.manual_seed(15)
    with preserve_rng():
        random.random(); np.random.random(); torch.rand(100)
    after=(random.random(),np.random.random(),torch.rand(3))
    random.seed(15); np.random.seed(15); torch.manual_seed(15)
    expected=(random.random(),np.random.random(),torch.rand(3))
    assert after[:2]==expected[:2]
    assert torch.equal(after[2],expected[2])


def fixture_checkpoint(root, step):
    """Build tiny file-completeness fixtures without loading a real optimizer state."""
    path=root/f'checkpoint-{step}'; path.mkdir()
    for name in ['adapter_model.safetensors','adapter_config.json','optimizer.pt','scheduler.pt','rng_state.pth','training_args.bin']:
        (path/name).write_text('fixture')
    write_json(path/'trainer_state.json',dict(global_step=step))
    mark_checkpoint(path,'identity')
    return path


def test_latest_rejects_partial_and_corrupted_checkpoints(tmp_path):
    """A newer interrupted write must not hide the last fully resumable state."""
    good=fixture_checkpoint(tmp_path,2)
    bad=fixture_checkpoint(tmp_path,4)
    (bad/'optimizer.pt').write_text('corrupted')
    (tmp_path/'checkpoint-6').mkdir()
    assert latest_checkpoint(tmp_path,'identity')==str(good.resolve())
    with pytest.raises(ValueError):
        verify_checkpoint(good,'different-identity')


def test_history_rollback_preserves_abandoned_evidence(tmp_path):
    """Only metrics after the resumed checkpoint move out of the active curve."""
    for step in [1,2,3]:
        write_json(tmp_path/f'step-{step:08d}.json',dict(step=step,training=dict(loss=step)))
        write_json(tmp_path/f'step-{step:08d}.predictions.json',[dict(answer='fixture')])
    reconcile_history(tmp_path,2)
    assert len(list(tmp_path.glob('step-*.json')))==4
    archive=list(tmp_path.glob('rolled_back_*'))[0]
    assert len(list(archive.iterdir()))==2
    assert len((tmp_path/'curve.csv').read_text().splitlines())==3


def test_multibox_names_and_coordinate_conversion():
    """Bracketed/plain object names work; normalized coordinates convert only when declared."""
    text='The [worker] at [10,20,100,80] stands. The ladder at [110,20,150,80] leans.'
    original=parse_legacy_objects(text,2000,1000,'original_pixels')['objects']
    converted=parse_legacy_objects(text,2000,1000,'normalized_1000')['objects']
    assert [o['name'] for o in original]==['worker','ladder']
    assert converted[0]['bbox_2d']==[20,20,200,80]
    assert original[0]['bbox_2d']==[10,20,100,80]
    truth=[original[0]]
    matched=maximum_matches([original[0],original[0],original[1]],truth,.5)
    assert matched['matched']==1
    assert len(matched['unmatched_prediction_indices'])==2
    wrong=[dict(name='excavator',bbox_2d=original[0]['bbox_2d'])]
    assert maximum_matches(wrong,truth,.5)['matched']==0


def test_matching_uses_augmenting_paths():
    """Maximum-cardinality matching must improve over naive first-match greedy selection."""
    gt=[dict(name='worker',bbox_2d=[0,0,10,10]),dict(name='worker',bbox_2d=[5,0,15,10])]
    pred=[dict(name='worker',bbox_2d=[2,0,12,10]),dict(name='worker',bbox_2d=[0,0,10,10])]
    assert maximum_matches(pred,gt,.5)['matched']==2


def test_stop_file_requests_save_without_extra_evaluation(tmp_path):
    """An external stop request is honored only by setting Trainer's safe boundary controls."""
    monitor=object.__new__(StepMonitor)
    monitor.output=tmp_path; monitor.stop_reason=None; monitor.config={'monitor_steps':1}
    def unexpected(*args):
        """Fail if a stop request launches more generation."""
        raise AssertionError('No evaluation expected')
    monitor.evaluate_subset=unexpected
    (tmp_path/'STOP').touch()
    control=SimpleNamespace(should_save=False,should_training_stop=False,should_evaluate=True)
    monitor.on_step_end(None,SimpleNamespace(global_step=3,max_steps=10),control)
    assert control.should_save and control.should_training_stop and not control.should_evaluate
    assert (tmp_path/'STOP').exists()  # Consumed only after on_save succeeds.


def test_periodic_monitor_does_not_evaluate_each_step(tmp_path):
    """A 200-update schedule performs generation only at the requested boundary."""
    monitor=object.__new__(StepMonitor)
    monitor.output=tmp_path; monitor.stop_reason=None; monitor.config={'monitor_steps':200}
    seen=[]
    def record(model,step):
        """Track callback scheduling without loading a model or GPU."""
        seen.append(step)
    monitor.evaluate_subset=record
    for step in [1,2,50,199,200,201,399,400]:
        control=SimpleNamespace(should_save=False,should_training_stop=False,should_evaluate=False)
        monitor.on_step_end(None,SimpleNamespace(global_step=step,max_steps=1000),control)
    assert seen==[200,400]
