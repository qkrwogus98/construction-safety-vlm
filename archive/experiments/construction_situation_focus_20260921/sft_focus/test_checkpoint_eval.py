"""Protect held-out membership, name-aware geometry and judge input formatting."""
import json
from types import SimpleNamespace
import pytest
from common import sha,write_json,write_rows
from checkpoint_eval import select_rows,score_local,judge_one


def test_scoring_normalized_boxes_keeps_name_requirement():
    """Geometry alone cannot earn credit for a different object class."""
    rows=[dict(id='x',assessment='normal',width=2000,height=1000,
               objects=[dict(name='worker',bbox_xyxy_px=[200,100,600,400])])]
    prediction=[dict(id='x',answer='The excavator at [100,100,300,400] is stationary.\nAssessment: Normal.')]
    summary,_=score_local(rows,prediction,{})
    assert summary['status_accuracy_diagnostic']==1 and summary['name_iou_recall_05']==0
    prediction[0]['answer']=prediction[0]['answer'].replace('excavator','worker')
    summary,_=score_local(rows,prediction,{})
    assert summary['name_iou_recall_075']==1


def test_split_tampering_rejected(tmp_path):
    """Checkpoint selection must read only the frozen validation file."""
    rows=[dict(id=f'{status}{i}',assessment=status,coordinate_space='normalized_1000_xyxy',object_coordinate_space='original_pixels_xyxy') for status in ['normal','abnormal'] for i in range(4)]
    write_rows(tmp_path/'validation.jsonl',rows)
    write_json(tmp_path/'manifest.json',dict(export_sha256={'validation':sha(tmp_path/'validation.jsonl')}))
    config=dict(dataset_dir=str(tmp_path),seed=7)
    assert len(select_rows(config,'validation',4))==4
    (tmp_path/'validation.jsonl').write_text('corrupted')
    with pytest.raises(ValueError):
        select_rows(config,'validation',4)


def test_judge_payload_is_image_aware_and_separate_from_iou(monkeypatch):
    """Test the actual SDK payload builder without making any network request."""
    from PIL import Image
    monkeypatch.setattr('checkpoint_eval.load_image',lambda row:Image.new('RGB',(2,2)))
    captured={}
    def create(**kwargs):
        """Capture a Responses API request and return a valid synthetic response."""
        captured.update(kwargs)
        return SimpleNamespace(output_text=json.dumps(dict(score=3,reason='Weak linkage.',needs_review=False)),id='mock',model='mock-model')
    client=SimpleNamespace(responses=SimpleNamespace(create=create))
    value=judge_one(client,'mock-model',dict(answer='reference',image='/do/not/send/path',scenario='N-01'),'candidate')
    assert value['score']==3 and captured['store'] is False
    assert captured['input'][0]['content'][0]['image_url'].startswith('data:image/png;base64,')
    assert '/do/not/send/path' not in json.dumps(captured)
    assert 'Do not score numeric bbox overlap' in captured['instructions']
