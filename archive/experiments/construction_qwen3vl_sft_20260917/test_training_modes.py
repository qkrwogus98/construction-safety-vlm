"""Checks for language-only full training, metrics and complete checkpoints."""
import json
from types import SimpleNamespace
import pytest
import torch
from common import write_json
from modeling import set_training_scope,audit_training_scope
from monitor import choose_monitor,mark_checkpoint,verify_checkpoint
from periodic_bert import explanation,rescale


def test_explanation_preserves_negation_and_names():
    """The semantic score must not depend on bbox numbers or duplicated status tokens."""
    text='<grounding>The worker at [0, 1, 2, 3] is not wearing a helmet.</grounding>\n<answer>\nAssessment: Abnormal.\nA helmet is absent.\n</answer>'
    value=explanation(text)
    assert value=='The worker is not wearing a helmet. A helmet is absent.'
    assert rescale(torch.tensor(.7),torch.tensor(.8)).item()==pytest.approx(-.5)


def test_large_validation_subset_covers_every_id():
    """Two examples per N/Y scenario must be selected independently of input order."""
    rows=[dict(id=f'{s}-{i}-{j}',scenario=f'{s}-{i:02d}',assessment='normal' if s=='Y' else 'abnormal')
          for s in 'NY' for i in range(1,51) for j in range(5)]
    chosen=choose_monitor(rows,200,20260917)
    assert chosen==choose_monitor(rows[::-1],200,20260917)
    assert len({r['scenario'] for r in chosen})==100
    assert all(sum(r['scenario']==s for r in chosen)==2 for s in {r['scenario'] for r in rows})


def test_full_language_scope_and_visual_freeze():
    """All LLM weights/head are trainable while the visual/merger branch stays frozen."""
    model=torch.nn.Module()
    model.model=torch.nn.Module()
    model.model.language_model=torch.nn.Sequential(torch.nn.Linear(2,3),torch.nn.Linear(3,2))
    model.model.visual=torch.nn.Sequential(torch.nn.Linear(2,2))
    model.lm_head=torch.nn.Linear(2,3)
    model=set_training_scope(model,{'training_mode':'llm_full'})
    model.lm_head(model.model.language_model(torch.ones(1,2))).sum().backward()
    audit_training_scope(model,'llm_full',gradients=True)
    assert all(not p.requires_grad and p.grad is None for p in model.model.visual.parameters())
    assert all(p.requires_grad for p in model.model.language_model.parameters())
    with pytest.raises(ValueError):
        set_training_scope(model,{'training_mode':'wrong'})


def test_full_sharded_checkpoint_integrity(tmp_path):
    """Full-weight checkpoints need every shard plus optimizer/scheduler/RNG state."""
    p=tmp_path/'checkpoint-2';p.mkdir()
    for name in ['optimizer.pt','scheduler.pt','rng_state.pth','training_args.bin','config.json','model-1.safetensors','model-2.safetensors']:
        (p/name).write_text('fixture')
    write_json(p/'trainer_state.json',{'global_step':2})
    write_json(p/'model.safetensors.index.json',{'weight_map':{'a':'model-1.safetensors','b':'model-2.safetensors'}})
    mark_checkpoint(p,'identity')
    assert verify_checkpoint(p,'identity')==2
    (p/'model-2.safetensors').write_text('corrupt')
    with pytest.raises(ValueError):
        verify_checkpoint(p,'identity')
