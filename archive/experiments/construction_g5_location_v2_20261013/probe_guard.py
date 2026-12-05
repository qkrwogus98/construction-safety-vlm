"""Bounded validation-only GPU check of the G5 v2 decoder; never trains a model."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')


def main():
    """Profile three images first, then replay a fixed 12-image diagnostic set."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=Path('/mnt/nvme0ssd/vlm_con_2'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--memory-fraction',type=float,default=.16)
    args=parser.parse_args()
    from train import load_runtime,load_rows,write_json,log,sha256
    from core import score_components
    from location_contract import parse_location_fields
    from generation_guard import guarded_greedy
    import torch
    from transformers import set_seed
    root=Path(__file__).resolve().parent
    cfg=json.loads((root/'configs/g5_location_v2.json').read_text());cfg['cuda_memory_fraction']=args.memory_fraction
    assert os.environ.get('PYTHONHASHSEED')==str(cfg['seed'])
    assert torch.cuda.device_count()==1 and 0<args.memory_fraction<=.20
    free,total=torch.cuda.mem_get_info();assert free>24*2**30,'Insufficient free GPU memory for bounded probe'
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction,0)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(True);torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(False);torch.backends.cuda.enable_cudnn_sdp(False)
    set_seed(cfg['seed'])
    run=args.base/'runs/g5_batched_3epoch_1024_20261001'
    adapter=run/'checkpoint-19764'
    source_config=json.loads(Path(cfg['sft_config']).read_text())
    rows={r['id']:r for r in load_rows(Path(cfg['dataset_dir'])/'validation.jsonl')}
    records=[json.loads(p.read_text())['record'] for p in sorted((run/'validation/step-019764/records').glob('*.json'))]
    old={r['id']:r for r in records}
    failed=sorted(r['id'] for r in records if r['hit_token_budget'])[:8]
    good=sorted((r for r in rows.values() if not old[r['id']]['hit_token_budget']),
                key=lambda r:(-len(r['objects']),-r['width']*r['height'],r['id']))
    controls=[r['id'] for r in good[:4]];ids=failed+controls
    # The profile includes a known failed output, the largest control image, and
    # the control with most annotated objects; all selections use validation.
    largest=max((r for r in rows.values() if not old[r['id']]['hit_token_budget']),
                key=lambda r:(r['width']*r['height'],r['id']))['id']
    if largest not in controls:controls[-1]=largest;ids=failed+controls
    profile_ids=list(dict.fromkeys([failed[0],controls[0],largest]))
    order=profile_ids+[i for i in ids if i not in profile_ids]
    args.output.mkdir(parents=True,exist_ok=False)
    identity=dict(adapter=str(adapter),adapter_sha256=sha256(adapter/'adapter_model.safetensors'),
        config=cfg,selected_ids=ids,profile_ids=profile_ids,selection='8 sorted failed validation IDs + 4 high-object/large-image controls',
        code={p.name:sha256(p) for p in sorted(root.glob('*.py'))},gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        initial_free_gib=free/2**30,expected_memory_gib=10,maximum_allocator_fraction=args.memory_fraction,
        expected_probe_minutes=5,model_updates=False)
    write_json(args.output/'IDENTITY.json',identity)
    log('probe_start',images=len(ids),profile_images=len(profile_ids),free_gib=free/2**30,
        expected_memory_gib=10,expected_minutes=5)
    backend,_,scorer,focus_parser,structure_parser,_,load_processor,Ontology=load_runtime(cfg)
    ontology=Ontology.load(Path(cfg['sft_code'])/'object_ontology_v2.json')
    processor=load_processor(source_config);model=backend.load_policy(source_config,adapter,False)
    torch.cuda.reset_peak_memory_stats();out=[];started=time.perf_counter()

    def generate(row):
        """Reset RNG and positional state and return tokens plus timed guard evidence."""
        set_seed(cfg['seed'])
        assert sha256(Path(row['image']))==row['image_sha256']
        prefix=backend.prompt_inputs(processor,row)
        assert prefix['input_ids'].shape[1]+cfg['max_new_tokens']<=source_config['max_length']
        torch.cuda.synchronize();before=time.perf_counter()
        tokens,answer,terminated,events=guarded_greedy(model,processor,prefix,cfg['max_new_tokens'],backend,cfg['inference_guard'])
        torch.cuda.synchronize()
        return dict(token_ids=tokens.tolist(),answer=answer,terminated=terminated,events=events,
                    seconds=time.perf_counter()-before,tokens=len(tokens),
                    hit_token_budget=len(tokens)>=cfg['max_new_tokens'])

    for index,row_id in enumerate(order,1):
        row=rows[row_id];value=generate(row)
        if row_id in [failed[0],controls[0]]:
            replay=generate(row)
            assert value['token_ids']==replay['token_ids'] and value['events']==replay['events'],'Greedy replay mismatch'
            value['replay_exact']=True
        rewards=score_components(value['answer'],row,ontology,scorer,focus_parser,structure_parser)
        value.update(id=row_id,old_tokens=old[row_id]['tokens'],old_hit_token_budget=old[row_id]['hit_token_budget'],
            old_rewards=old[row_id]['rewards'],rewards=rewards,location_fields=parse_location_fields(value['answer']))
        write_json(args.output/'records'/f'{row_id}.json',value);out.append(value)
        log('probe_progress',done=index,total=len(order),id=row_id,tokens=value['tokens'],
            events=value['events'],terminated=value['terminated'],seconds=value['seconds'])
        if index==len(profile_ids):
            peak=torch.cuda.max_memory_allocated()/2**30
            assert peak<14,'Probe exceeds bounded memory expectation'
            write_json(args.output/'PROFILE.json',dict(complete=True,images=len(profile_ids),
                peak_allocated_gib=peak,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                estimated_remaining_seconds=sum(x['seconds'] for x in out)/len(out)*(len(order)-len(out))))
    summary=dict(complete=True,scope='validation diagnostic, deliberately enriched for old truncations; not a population score',
        samples=len(out),previously_truncated=sum(r['old_hit_token_budget'] for r in out),
        now_hit_token_budget=sum(r['hit_token_budget'] for r in out),
        now_terminated=sum(r['terminated'] for r in out),now_answer_closed=sum(r['location_fields']['answer_closed'] for r in out),
        interventions=sum(bool(r['events']) for r in out),exact_replays=sum(r.get('replay_exact',False) for r in out),
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        elapsed_seconds=time.perf_counter()-started,checkpoint_changed=False)
    write_json(args.output/'REPORT.json',summary);log('probe_complete',**summary)


if __name__=='__main__':main()
