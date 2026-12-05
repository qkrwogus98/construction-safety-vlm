"""Regression tests for leakage, coordinate conversion, masking and token-weighted loss."""
import json
from pathlib import Path
import pytest
from common import (source_answer,normalize_answer,boxes_in_answer,remap_image,chat,make_prompt,prompt_template)
from prepare import grouped_validation


def reference(assessment='Normal'):
    """Return a tiny fixture; this is not a research annotation."""
    return f'<grounding>\nThe worker at [10, 20, 100, 80] is visible.\n</grounding>\n<answer>\nAssessment: {assessment}.\nFixture.\n</answer>'


def test_conflicting_assessment():
    """An explicit label must not silently disagree with the supervised answer."""
    with pytest.raises(ValueError,match='conflicts'):
        source_answer(dict(messages=[dict(role='assistant',content=reference())],assessment='abnormal'))


def test_coordinate_axes_and_no_prose_change():
    """Non-square images expose mistaken x/y scaling and preserve all non-box text."""
    answer=reference()
    normalized=normalize_answer(answer,200,100)
    assert '[50, 200, 500, 800]' in normalized
    assert normalized.replace('[50, 200, 500, 800]','[10, 20, 100, 80]')==answer


@pytest.mark.parametrize('box',['[100, 20, 10, 80]','[-1, 20, 100, 80]','[10, 20, 201, 80]'])
def test_invalid_boxes_rejected(box):
    """Incorrect source geometry cannot be repaired silently."""
    with pytest.raises(ValueError):
        boxes_in_answer(box,200,100)


def test_remap_rejects_unrelated_and_traversal(tmp_path):
    """A root remap must never select a file from outside the dataset."""
    root=tmp_path/'data'
    root.mkdir()
    (root/'x.jpg').write_bytes(b'test')
    assert remap_image('/old/data/x.jpg','/old/data',root)==root/'x.jpg'
    with pytest.raises(ValueError):
        remap_image('/other/x.jpg','/old/data',root)
    with pytest.raises(ValueError):
        remap_image('/old/data/../../escape.jpg','/old/data',root)


def test_grouping_reproducibility_and_no_split_group():
    """Input permutation must not change which location groups go to validation."""
    rows=[dict(id=f'{g}-{s}',scenario=s,metadata={'location_id':str(g)}) for g in range(10) for s in ['N-01','Y-01']]
    train,valid=grouped_validation(rows,'metadata.location_id',.2,123)
    train2,valid2=grouped_validation(list(reversed(rows)),'metadata.location_id',.2,123)
    assert {r['id'] for r in valid}=={r['id'] for r in valid2}
    assert not {r['metadata']['location_id'] for r in train}&{r['metadata']['location_id'] for r in valid}
    assert {r['scenario'] for r in train}=={'N-01','Y-01'}


def test_no_reference_or_path_leakage():
    """Generation chat construction must omit both the answer and label-bearing path."""
    row=dict(prompt='Assess the image.',answer='SECRET_REFERENCE',image='/N-01/abnormal.jpg',metadata={'situation_id':'N-01'})
    encoded=json.dumps(chat(row,False))
    assert all(secret not in encoded for secret in ['SECRET_REFERENCE','N-01','abnormal.jpg','metadata'])


def test_coordinate_prompt_matches_contract():
    """Export coordinate choices must change instructions explicitly, not heuristically."""
    c=json.loads((Path(__file__).parent/'contract_source.json').read_text())
    assert 'not 0–1 or 0–1000' in make_prompt(c,200,100)
    c['coordinate_space']='normalized_1000_xyxy'
    assert 'Do not use original pixel coordinates' in make_prompt(c,200,100)


def test_source_question_is_preserved_verbatim():
    """A fresh server contract must not silently inherit an older local wording variant."""
    c=json.loads((Path(__file__).parent/'contract_source.json').read_text())
    text=make_prompt(c,200,100)+'\nAn additional approved formatting rule.'
    row={'image_width':200,'image_height':100,'messages':[{'role':'user','content':[{'type':'image'},{'type':'text','text':text}]},{'role':'assistant','content':reference()}]}
    c['source_prompt_template']=prompt_template(row)
    assert make_prompt(c,200,100)==text
    assert make_prompt(c,400,300)==text.replace('width=200, height=100','width=400, height=300')


def test_accumulated_loss_matches_concatenated_tokens():
    """Unequal answer lengths must not accidentally give each microbatch equal weight."""
    import torch
    from train import TokenMeanTrainer
    class FakeModel:
        """Expose learnable logits to test gradients independently of Qwen weights."""
        def __call__(self,logits,use_cache=False):
            """Return the provided differentiable logits."""
            from types import SimpleNamespace
            assert use_cache is False
            return SimpleNamespace(logits=logits)
    trainer=object.__new__(TokenMeanTrainer)
    torch.manual_seed(42)
    a=torch.randn(1,5,7,requires_grad=True)
    b=torch.randn(1,3,7,requires_grad=True)
    la=torch.tensor([[-100,-100,2,3,4]])
    lb=torch.tensor([[-100,-100,1]])
    loss=trainer.compute_loss(FakeModel(),{'logits':a,'labels':la},num_items_in_batch=4)+trainer.compute_loss(FakeModel(),{'logits':b,'labels':lb},num_items_in_batch=4)
    expected=torch.nn.functional.cross_entropy(torch.cat([a[0,1:4],b[0,1:2]]),torch.tensor([2,3,4,1]))
    assert torch.allclose(loss,expected)


def test_exif_requires_audit_and_preserves_stored_raster(tmp_path):
    """A 90-degree tag must not rotate pixels while source boxes remain unchanged."""
    from PIL import Image
    from modeling import load_image
    path=tmp_path/'orientation.png'
    image=Image.new('RGB',(12,8),'red')
    image.putpixel((0,0),(0,255,0))
    exif=Image.Exif(); exif[274]=6
    image.save(path,exif=exif)
    with pytest.raises(ValueError):
        load_image({'image':str(path)})
    decoded=load_image({'image':str(path),'exif_orientation':6,'image_orientation_policy':'stored_pixels_no_exif'})
    assert decoded.size==(12,8)
    assert decoded.getpixel((0,0))==(0,255,0)
    assert decoded.getexif().get(274,1)==1
