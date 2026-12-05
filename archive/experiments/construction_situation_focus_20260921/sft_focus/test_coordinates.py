"""Regression checks for versioned normalized targets and original-pixel evaluation."""
import copy
import json
from pathlib import Path
import pytest
from common import BOX, make_prompt, normalize_answer, prediction_coordinate_mode
from migrate_coordinates import convert_row
from monitor_metrics import parse_legacy_objects, maximum_matches


def contracts():
    """Create matching pixel/normalized fixture contracts with a preserved source question."""
    source=json.loads((Path(__file__).parent/'contract_source.json').read_text())
    target=copy.deepcopy(source)
    target['coordinate_space']='normalized_1000_xyxy'
    target['model_prompt_template']=make_prompt(target,'__SOURCE_WIDTH__','__SOURCE_HEIGHT__')
    return source,target


def example():
    """Use a non-square image to expose swapped axes and accidental double scaling."""
    source,target=contracts()
    answer='<grounding>\nThe worker at [537.6, 68.04, 877.44, 422.28] is visible.\n</grounding>\n<answer>\nAssessment: Normal.\nThe worker is protected.\n</answer>'
    row=dict(id='fixture',width=1920,height=1080,prompt=make_prompt(source,1920,1080),answer=answer,
             assessment='normal',coordinate_space='original_pixels_xyxy',object_coordinate_space='original_pixels_xyxy',
             image='/never/opened.jpg',metadata={'situation_bboxes_xyxy_px':[[1,2,1900,1000]]},
             objects=[dict(name='worker',bbox_xyxy_px=[537.6,68.04,877.44,422.28])])
    return row,source,target


def test_normalized_targets_preserve_pixel_gt_and_prose():
    """Only the coordinate instruction and answer box values may change."""
    row,source,target=example()
    converted,stats=convert_row(row,source,target)
    assert '[280, 63, 457, 391]' in converted['answer']
    assert converted['objects']==row['objects'] and converted['metadata']==row['metadata']
    assert BOX.sub('<B>',converted['answer'])==BOX.sub('<B>',row['answer'])
    assert 'must use 0–1000 normalized coordinates' in converted['prompt']
    assert 'must use ORIGINAL-image' not in converted['prompt']
    assert stats['max_roundtrip_pixel_error']<1e-9
    assert stats['min_roundtrip_iou']>1-1e-12


def test_declared_coordinates_roundtrip_before_name_iou_matching():
    """The declared normalized frame is converted once before matching pixel ground truth."""
    row,source,target=example()
    converted,_=convert_row(row,source,target)
    mode=prediction_coordinate_mode(converted)
    assert mode=='normalized_1000'
    parsed=parse_legacy_objects(converted['answer'],1920,1080,mode)
    gt=[dict(name=o['name'],bbox_2d=o['bbox_xyxy_px']) for o in row['objects']]
    assert maximum_matches(parsed['objects'],gt,.75)['matched']==1
    wrong=parse_legacy_objects(converted['answer'],1920,1080,'original_pixels')
    assert maximum_matches(wrong['objects'],gt,.5)['matched']==0
    with pytest.raises(ValueError,match='double normalization'):
        convert_row(converted,source,target)


def test_active_question_is_same_for_sft_and_generation():
    """Generation and supervised chat share exactly the same normalized instruction."""
    from common import chat
    row,source,target=example()
    converted,_=convert_row(row,source,target)
    assert chat(converted,True)[0]==chat(converted,False)[0]
    assert chat(converted,False)[0]['content'][1]['text']==make_prompt(target,1920,1080)
    assert len(chat(converted,False))==1


def test_normalized_contract_refuses_conflicting_active_template():
    """An archived pixel instruction must not become the active normalized question."""
    source,target=contracts()
    target['model_prompt_template']=make_prompt(source,'__SOURCE_WIDTH__','__SOURCE_HEIGHT__')
    with pytest.raises(ValueError,match='disagree'):
        make_prompt(target,1920,1080)
