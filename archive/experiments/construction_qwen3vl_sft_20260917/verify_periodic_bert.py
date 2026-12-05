"""Measure the real GPU scorer and verify official raw/rescaled equivalence before training."""
import argparse
import json
import time
from pathlib import Path
import torch
from common import log,write_json
from monitor import preserve_rng
from periodic_bert import PeriodicBERT,explanation


def main():
    """Compare our one-pass transform to the library's rescale branch on real embeddings."""
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True)
    args=p.parse_args();config=json.loads(Path(args.config).read_text())
    torch.manual_seed(17);before=torch.get_rng_state().clone()
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    with preserve_rng():
        engine=PeriodicBERT(config['bertscore'])
        rows=[dict(id='identical',answer='The worker is wearing a helmet.',reference_answer='The worker is wearing a helmet.'),
              dict(id='different',answer='An excavator is moving beside the barrier.',reference_answer='The opening has no protective cover.')]
        result,details=engine.score(rows)
        engine.scorer._rescale_with_baseline=True
        official=engine.scorer.score([explanation(r['answer']) for r in rows],[explanation(r['reference_answer']) for r in rows],batch_size=4)[2]
        difference=max(abs(float(official[i])-r['rescaled_f1']) for i,r in enumerate(details))
    assert torch.equal(before,torch.get_rng_state())
    assert difference<1e-6 and abs(details[0]['raw_f1']-1)<1e-5
    report=dict(success=True,official_rescaled_max_error=difference,rng_preserved=True,
                elapsed_seconds=time.perf_counter()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                summary=result,examples=details)
    write_json(args.out,report);log('bertscore_real_verification_complete',**report)


if __name__=='__main__':
    main()
