"""CPU-only real-tokenizer and CE arithmetic checks; never loads a VLM."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


def sha256(path):
    """Hash exact checkpoint bytes without deserializing model weights."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def log(event, **fields):
    """Print timestamped CPU verification progress without launching model work."""
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=event, **fields)), flush=True)


def main():
    """Run only CPU tensor operations and tokenizer reads on independent SFT copies."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parent
    log('cpu_verification_started', output=str(args.output))
    completed = subprocess.run([sys.executable,'-m','unittest','discover','-s',str(root/'tests'),'-p','test_*.py','-v'],capture_output=True,text=True)
    (args.output/'UNIT_TESTS.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:
        raise RuntimeError('CPU unit tests failed')
    log('unit_tests_passed')
    import torch
    from transformers import AutoTokenizer, AutoProcessor
    from assessment_ce import build_assessment_ce_plan, assessment_nll, mean_image_nll
    assert not torch.cuda.is_initialized()
    tokenizer = AutoTokenizer.from_pretrained(cfg['adapter_path'], local_files_only=True, trust_remote_code=False)
    source_cfg = json.loads(Path(cfg['sft_config']).read_text())
    # Match modeling.load_processor without loading Qwen model weights.
    processor = AutoProcessor.from_pretrained(source_cfg['model_path'], local_files_only=True)
    processor.image_processor.size = {'shortest_edge':source_cfg['min_pixels'], 'longest_edge':source_cfg['max_pixels']}
    processor.tokenizer.padding_side = 'right'
    runtime_tokenizer = processor.tokenizer
    assert tokenizer.get_vocab() == runtime_tokenizer.get_vocab()
    assert tokenizer.special_tokens_map == runtime_tokenizer.special_tokens_map
    cases=[]
    template=('<focus>\nSituation Box: [10, 20, 900, 950]\n</focus>\n'
              '<grounding>\nObject: scaffold; Box: [10, 20, 900, 950]\n</grounding>\n'
              '<answer>\nAssessment: {label}\nSituation: future_sentinel\nRelated objects: scaffold\n</answer>')
    for source in ('Normal','Abnormal'):
        generated=tokenizer.encode(template.format(label=source),add_special_tokens=False)
        assert generated == runtime_tokenizer.encode(template.format(label=source),add_special_tokens=False)
        for target in ('normal','abnormal'):
            plan=build_assessment_ce_plan(tokenizer,generated,target)
            assert plan == build_assessment_ce_plan(runtime_tokenizer, generated, target)
            assert plan.valid, plan.reason
            values=torch.zeros(len(plan.completion_ids),requires_grad=True)
            nll=assessment_nll(values,plan)
            nll.backward()
            expected=torch.zeros_like(values)
            expected[plan.prefix_length:]= -1
            assert torch.equal(values.grad,expected)
            assert list(plan.completion_ids[:plan.prefix_length])==generated[:plan.prefix_length]
            assert 'future_sentinel' not in tokenizer.decode(plan.completion_ids)
            cases.append(dict(source=source,target=target,target_text=plan.target_text,
                target_ids=list(plan.completion_ids[plan.prefix_length:]),target_length=plan.target_length,
                original_prefix_ids_preserved=True,only_target_log_probs_receive_direct_loss=True))
    x=torch.tensor(2.,requires_grad=True)
    single=mean_image_nll([x]);duplicated=mean_image_nll([x,x,x,x])
    assert torch.equal(single,duplicated)
    duplicated.backward();assert x.grad.item()==1.
    assert mean_image_nll([]) is None
    log('tokenizer_and_loss_checks_passed', cases=len(cases))
    manifest=json.loads(Path(cfg['clone_manifest']).read_text())
    for folder in [Path(manifest['source']),Path(cfg['adapter_path']),Path(cfg['reference_adapter_path'])]:
        assert all(sha256(folder/name)==digest for name,digest in manifest['source_sha256'].items())
    assert not torch.cuda.is_initialized()
    report=dict(success=True,scope='CPU tokenizer/loss/clone integrity only',
        time=datetime.now(timezone.utc).isoformat(),tokenizer_class=type(tokenizer).__name__,
        runtime_processor_class=type(processor).__name__,runtime_and_copy_tokenizers_match=True,
        real_tokenizer_cases=cases,unit_test_exit=completed.returncode,
        duplicate_prefix_does_not_multiply_image_weight=True,all_invalid_image_has_no_ce=True,
        source_and_both_copies_match=True,gpu_model_loaded=False,optimizer_created=False,
        training_started=False,gpu_verification_pending=True,alpha_selected=False,
        source_sha256={str(p.relative_to(root)):sha256(p) for p in sorted(root.rglob('*.py'))})
    (args.output/'CPU_VERIFIED.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    log('cpu_verification_complete', report=str(args.output/'CPU_VERIFIED.json'), success=True)

if __name__=='__main__':
    main()
