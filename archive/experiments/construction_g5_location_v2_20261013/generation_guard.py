"""Deterministic greedy-only guard against unbounded grounding-list repetition.

Training retains the unwarped sampling distribution; repeated object lines lose
the structure reward in location_contract. Forced decoding is never used by GRPO.
"""
from __future__ import annotations
from location_contract import parse_location_fields

VERSION = 'g5_grounding_guard_v2'
DEFAULT = dict(version=VERSION,reserve_answer_tokens=128,max_duplicate_object_lines=3)


def validate_guard(settings,max_new_tokens):
    """Reject unversioned guards and reserve a bounded answer budget explicitly."""
    if set(settings) != set(DEFAULT) or settings['version'] != VERSION:
        raise ValueError('Explicit, versioned inference guard required')
    reserve = settings['reserve_answer_tokens']
    if type(reserve) is not int or not 32 <= reserve < max_new_tokens:
        raise ValueError('Invalid answer token reserve')
    if type(settings['max_duplicate_object_lines']) is not int or settings['max_duplicate_object_lines'] < 1:
        raise ValueError('Positive duplicate-line threshold required')


class GroundingGuard:
    """Finish grounding at a complete line after a duplicate or budget threshold."""

    def __init__(self,tokenizer,prompt_length,max_new_tokens,eos_id,settings):
        """Bind a fresh guard to exactly one greedy response, with auditable events."""
        validate_guard(settings,max_new_tokens)
        self.tokenizer,self.prompt_length = tokenizer,prompt_length
        self.limit = max_new_tokens-settings['reserve_answer_tokens']
        self.eos_id,self.settings = eos_id,dict(settings)
        self.plan,self.plan_start = [],None
        self.events=[]

    def __call__(self,input_ids,scores):
        """Modify only forced section delimiters/EOS; leave ordinary logits intact."""
        if input_ids.shape[0] != 1:
            raise ValueError('Guard is audited only for single-image greedy inference')
        ids = input_ids[0,self.prompt_length:].tolist()
        forced = None
        if self.plan_start is not None and len(ids)-self.plan_start < len(self.plan):
            forced=self.plan[len(ids)-self.plan_start]
        else:
            text=self.tokenizer.decode(ids,skip_special_tokens=True)
            if '</answer>' in text:
                forced=self.eos_id
            elif text.count('<grounding>')==1 and '</grounding>' not in text and '<answer>' not in text:
                fields=parse_location_fields(text)
                boundary=bool(fields['objects']) and text.rstrip().endswith(']')
                duplicate=fields['duplicate_object_lines']>=self.settings['max_duplicate_object_lines']
                reason='duplicate_object' if duplicate else 'grounding_budget' if len(ids)>=self.limit else None
                if boundary and reason:
                    separator='' if text.endswith('\n') else '\n'
                    self.plan=self.tokenizer.encode(separator+'</grounding>\n<answer>\n',add_special_tokens=False)
                    self.plan_start=len(ids)
                    if not self.plan: raise ValueError('Empty delimiter plan')
                    self.events.append(dict(reason=reason,completion_tokens=len(ids),
                        duplicate_object_lines=fields['duplicate_object_lines'],object_lines=len(fields['objects']),
                        forced_delimiter_tokens=len(self.plan)))
                    forced=self.plan[0]
        if forced is not None:
            scores=scores.clone()
            scores[0].fill_(float('-inf'));scores[0,forced]=0.
        return scores


def guarded_greedy(model,processor,prefix,max_new_tokens,backend,settings):
    """Generate with delimiter intervention, retaining raw tokens and intervention log."""
    import torch
    from transformers import GenerationConfig,LogitsProcessorList
    validate_guard(settings,max_new_tokens)
    eos=model.generation_config.eos_token_id
    eos_ids=set(eos if isinstance(eos,(list,tuple)) else [eos])
    guard=GroundingGuard(processor.tokenizer,prefix['input_ids'].shape[1],max_new_tokens,min(eos_ids),settings)
    cfg=GenerationConfig(do_sample=False,max_new_tokens=max_new_tokens,use_cache=True,
        bos_token_id=model.generation_config.bos_token_id,eos_token_id=eos,
        pad_token_id=processor.tokenizer.pad_token_id,repetition_penalty=1.)
    backend.reset_rope(model);model.eval()
    with torch.no_grad():
        output=model.generate(**prefix,generation_config=cfg,logits_processor=LogitsProcessorList([guard]))
    ids=output[0,prefix['input_ids'].shape[1]:].detach().cpu()
    terminated=bool(len(ids) and int(ids[-1]) in eos_ids)
    return ids,processor.tokenizer.decode(ids,skip_special_tokens=True),terminated,list(guard.events)
