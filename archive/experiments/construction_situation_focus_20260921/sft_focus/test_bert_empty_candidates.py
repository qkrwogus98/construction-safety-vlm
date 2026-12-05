"""Regression coverage for missing Situation fields with Transformers 5 tokenizers."""
from types import SimpleNamespace
import pytest
import torch
from periodic_bert import PeriodicBERT


def make_engine():
    """Use a strict scorer that fails if any empty string reaches the library."""
    calls=[]
    def score(candidates,references,batch_size):
        """Return stable nonempty scores and record the exact library inputs."""
        assert all(candidates) and all(references)
        calls.append((candidates,references))
        return tuple(torch.full((len(candidates),),v) for v in (.8,.7,.75))
    engine=PeriodicBERT.__new__(PeriodicBERT)
    engine.scope='situation_only'
    engine.device='cpu'
    engine.batch_size=4
    engine.baseline=torch.tensor([.8,.8,.8])
    engine.provenance={}
    engine.scorer=SimpleNamespace(score=score,_tokenizer=SimpleNamespace(
        encode=lambda text,**kwargs: [0]+list(range(len(text.split())))+[2],model_max_length=512))
    return engine,calls


def row(identifier,situation):
    """Provide either a declared Situation or a format failure without inventing text."""
    return dict(id=identifier,answer='<answer>\n'+situation+'\n</answer>',
                reference_answer='<answer>\nSituation: The opening is covered.\n</answer>')


def test_mixed_missing_situations_preserve_order_and_denominator():
    """Missing answers get zero raw F1, keep their rows and retain negative rescaling."""
    engine,calls=make_engine()
    summary,rows=engine.score([row('a','Assessment: Normal'),row('b','Situation: Covered opening.'),row('c','')])
    assert len(calls)==1 and calls[0][0]==['Covered opening.']
    assert [r['id'] for r in rows]==['a','b','c']
    assert [r['raw_f1'] for r in rows]==[0,.75,0]
    assert summary['sample_count']==3 and summary['empty_candidates']==2
    assert summary['mean_raw_f1']==pytest.approx(.25)
    assert rows[0]['rescaled_f1']==pytest.approx(-4)


def test_all_missing_never_call_library():
    """A fully malformed batch remains a scored batch rather than crashing or disappearing."""
    engine,calls=make_engine()
    summary,_=engine.score([row('a',''),row('b','Assessment: Normal')])
    assert calls==[] and summary['mean_raw_f1']==0 and summary['empty_candidates']==2


def test_nonempty_scores_unchanged():
    """Ordinary Situation predictions follow the original library scoring path."""
    engine,_=make_engine()
    summary,_=engine.score([row('a','Situation: Covered opening.')])
    assert summary['mean_raw_f1']==.75 and summary['empty_candidates']==0


def test_empty_reference_still_rejected():
    """A broken ground truth must not be silently treated as an incorrect candidate."""
    engine,_=make_engine()
    value=row('a','Situation: Covered opening.')
    value['reference_answer']=''
    with pytest.raises(ValueError,match='Empty reference'):
        engine.score([value])


def test_no_predictions_rejected():
    """Empty evaluations should never report a successful numeric mean."""
    engine,_=make_engine()
    with pytest.raises(ValueError,match='No predictions'):
        engine.score([])
