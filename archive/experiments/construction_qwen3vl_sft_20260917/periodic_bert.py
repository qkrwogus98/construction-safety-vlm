"""One cached RoBERTa-large scorer for raw and baseline-rescaled explanation scores."""
import importlib.metadata
import json
import re
import time
from pathlib import Path
import torch
from common import BOX, log, sha


def explanation(text):
    """Keep both public explanation blocks, object names and negations; remove coordinate/status syntax."""
    text=re.sub(r'(?is)<(think|reflect)>.*?</\1>',' ',text)
    text=re.sub(r'(?i)</?(?:grounding|answer)>','\n',text)
    text=re.sub(r'(?im)^\s*Assessment:\s*(?:Normal|Abnormal)\s*\.?\s*$','',text)
    text=re.sub(r'(?:\bat\s*)?'+BOX.pattern,' ',text,flags=re.I)
    return ' '.join(text.split())


def rescale(raw, baseline):
    """Apply the official per-component baseline transform; do not clip negative scores."""
    return (raw-baseline)/(1-baseline)


def extract_text(text, scope, reference=False):
    """Use an explicit versioned scope; never silently mix full prose and Situation scores."""
    if scope == 'situation_only':
        from situation_prompt_v5 import situation_text
        return situation_text(text, allow_legacy_reference=reference)
    if scope == 'legacy_explanation':
        return explanation(text)
    raise ValueError(f'Unsupported BERTScore scope: {scope}')


class PeriodicBERT:
    """Cache one frozen scorer; load/score inside caller's RNG-preservation context."""
    def __init__(self, config):
        """Verify exact package/model/baseline identities before constructing any scorer."""
        self.scope = config.get('scope', 'legacy_explanation')
        if self.scope not in {'situation_only', 'legacy_explanation'}:
            raise ValueError('Unsupported BERTScore text scope')
        import bert_score
        from bert_score import BERTScorer
        if importlib.metadata.version('bert-score')!='0.3.13':
            raise ValueError('BERTScore protocol requires version 0.3.13')
        lock=json.loads(Path(config['model_lock']).read_text())
        path=Path(lock['snapshot_path'])
        for name, expected in lock['files_sha256'].items():
            if sha(path/name)!=expected:
                raise ValueError('BERTScore model file changed')
        baseline=Path(bert_score.__file__).parent/'rescale_baseline/en/roberta-large.tsv'
        self.scorer=BERTScorer(model_type=str(path),num_layers=17,lang='en',idf=False,
                              rescale_with_baseline=False,use_fast_tokenizer=False,
                              baseline_path=str(baseline),device=config.get('device','cuda'),
                              batch_size=config.get('batch_size',4),nthreads=1)
        self.scorer._model.eval()
        for parameter in self.scorer._model.parameters():
            parameter.requires_grad_(False)
        self.baseline=self.scorer.baseline_vals.float()
        self.batch_size=config.get('batch_size',4)
        self.device=config.get('device','cuda')
        self.provenance=dict(model='roberta-large',revision=lock['revision'],model_lock_sha256=sha(config['model_lock']),
             num_layers=17,lang='en',idf=False,use_fast_tokenizer=False,package='bert-score==0.3.13',
             baseline_sha256=sha(baseline),baseline_values=self.baseline.tolist(),library_hash=self.scorer.hash,
             aggregation='arithmetic mean of per-example F1',device=self.device,batch_size=self.batch_size,
             extraction='grounding plus answer prose; remove status-only lines, tags and coordinate tuples',
             overflow_policy='official tokenizer prefix truncation, explicitly counted; full generated text retained')
        self.provenance['text_scope'] = self.scope
        self.provenance['empty_candidate_policy'] = 'raw P/R/F1=0; retained in denominator; baseline rescaling unchanged'
        if self.scope == 'situation_only':
            self.provenance['extraction'] = 'Situation only; names, boxes, Related objects and Assessment excluded'
            self.provenance['situation_extractor_sha256'] = sha(Path(__file__).with_name('situation_prompt_v4.py'))
        log('bertscore_loaded',**self.provenance)

    def score(self, predictions):
        """Run embeddings once, deriving raw and rescaled F1 from identical matches."""
        if not predictions:
            raise ValueError('No predictions to score')
        start=time.perf_counter()
        pairs=[]
        tokenizer=self.scorer._tokenizer
        for row in predictions:
            candidate = extract_text(row['answer'], self.scope)
            reference = extract_text(row['reference_answer'], self.scope, reference=True)
            if not reference:
                raise ValueError('Empty reference explanation')
            lengths=[len(tokenizer.encode(text,add_special_tokens=True,add_prefix_space=True,truncation=False))
                     for text in (candidate,reference)]
            pairs.append(dict(id=row['id'],candidate=candidate,reference=reference,empty_candidate=not bool(candidate),
                              candidate_truncated=lengths[0]>tokenizer.model_max_length,
                              reference_truncated=lengths[1]>tokenizer.model_max_length))
        # bert-score 0.3.13 assigns zero raw scores to empty candidates, but its
        # tokenizer path calls a removed Transformers method before doing so.
        # Preserve that score and every sample without passing empties to it.
        raw=torch.zeros((len(pairs),3),dtype=torch.float32)
        nonempty=[i for i,r in enumerate(pairs) if not r['empty_candidate']]
        if nonempty:
            with torch.inference_mode(), torch.autocast(self.device,dtype=torch.bfloat16,enabled=False):
                scores=self.scorer.score([pairs[i]['candidate'] for i in nonempty],
                                         [pairs[i]['reference'] for i in nonempty],batch_size=self.batch_size)
            raw[nonempty]=torch.stack(scores,dim=1).float().cpu()
        scaled=rescale(raw,self.baseline.cpu())
        if not torch.isfinite(raw).all() or not torch.isfinite(scaled).all():
            raise ValueError('Nonfinite BERTScore')
        for index,row in enumerate(pairs):
            row.update(raw_f1=float(raw[index,2]),rescaled_f1=float(scaled[index,2]))
        result=dict(mean_raw_f1=float(raw[:,2].double().mean()),mean_rescaled_f1=float(scaled[:,2].double().mean()),
                    sample_count=len(pairs),empty_candidates=sum(r['empty_candidate'] for r in pairs),
                    truncated_candidates=sum(r['candidate_truncated'] for r in pairs),
                    truncated_references=sum(r['reference_truncated'] for r in pairs),seconds=time.perf_counter()-start,
                    protocol=self.provenance)
        return result,pairs
