"""Maintain independent epoch-end, best-validation and final checkpoint records."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from validation import ValidationStore, validate_cached_summary


def atomic(path,value):
    """Publish one complete checkpoint index atomically."""
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)


def refresh_catalog(output,epoch_steps,epochs,expected_samples):
    """Rebuild from completed validation artifacts so resume cannot retain a stale best."""
    output=Path(output)
    completed={}
    for path in (output/'validation').glob('step-*.json'):
        item=json.loads(path.read_text())
        step = int(path.stem.removeprefix('step-'))
        folder = path.with_suffix('')
        identity = json.loads((folder/'identity.json').read_text())
        store = ValidationStore(folder, identity)
        validate_cached_summary(item, store, step, 'full_validation')
        marker=output/f"checkpoint-{step}"/'COMPLETE.json'
        if (item['samples'] != expected_samples or not marker.exists()
                or hashlib.sha256(marker.read_bytes()).hexdigest() != identity['checkpoint_sha256']):
            raise ValueError('Validation checkpoint marker or population changed')
        completed[step]=item
    if completed:
        best=max(completed.values(),key=lambda r:(r['macro_f1'],-r['step']))
        atomic(output/'BEST_MACRO_F1.json',dict(step=best['step'],macro_f1=best['macro_f1'],checkpoint=f"checkpoint-{best['step']}",samples=best['samples'],classes=best['classes'],means=best['means'],rule='full_validation_macro_f1_earliest_tie'))
    catalog=[]
    for epoch in range(1,epochs+1):
        step=epoch*epoch_steps;marker=output/f'checkpoint-{step}'/'COMPLETE.json'
        if not marker.exists():continue
        item=completed.get(step)
        entry=dict(epoch=epoch,step=step,checkpoint=f'checkpoint-{step}',checkpoint_marker_sha256=hashlib.sha256(marker.read_bytes()).hexdigest(),validation_complete=item is not None,macro_f1=item['macro_f1'] if item else None)
        catalog.append(entry)
    atomic(output/'EPOCH_CHECKPOINTS.json',dict(steps_per_epoch=epoch_steps,total_epochs=epochs,checkpoints=catalog))
    final=epochs*epoch_steps
    if final in completed:
        atomic(output/'FINAL_CHECKPOINT.json',dict(step=final,epoch=epochs,checkpoint=f'checkpoint-{final}',macro_f1=completed[final]['macro_f1'],selection='final_completed_epoch_not_best',samples=expected_samples))
