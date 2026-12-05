"""Geometry and decoding regression tests using real reward code and CPU tensors."""
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
BASE=Path('/mnt/nvme0ssd/vlm_con_2')
if not BASE.exists(): BASE=ROOT.parent
SFT=BASE/'construction_situation_focus_20260921/sft_focus'
BACKEND=BASE/('grpo' if (BASE/'grpo').exists() else 'construction_qwen3vl_grpo_20260917')
sys.path[:0]=[str(ROOT),str(SFT),str(BACKEND)]
from location_contract import parse_location_fields,score_components_v2
from focus_contract import parse_focus_response
from situation_prompt_v5 import parse_structure
from object_matching_v2 import ObjectOntology
from rewards import score_response

FOCUS='<focus>\nSituation Box: [10, 20, 100, 200]\n</focus>\n'
OBJ='Object: worker; Box: [10, 20, 100, 200]'
TAIL='\n</grounding>\n<answer>\nAssessment: Normal\nSituation: worker standing\nRelated objects: worker\n</answer>'
ROW=dict(id='fixture',coordinate_space='normalized_1000_xyxy',object_coordinate_space='original_pixels_xyxy',
         width=1000,height=1000,assessment='normal',objects=[dict(name='worker',bbox_xyxy_px=[10,20,100,200])],
         focus_bbox_normalized_1000=[10,20,100,200])


class LocationTests(unittest.TestCase):
    """Ensure bbox credit survives tail failure without weakening geometry checks."""

    @classmethod
    def setUpClass(cls):
        """Use the actual frozen ontology instead of a permissive mock."""
        cls.ontology=ObjectOntology.load(SFT/'object_ontology_v2.json')

    def score(self,text):
        """Run the complete v2 reward path on the synthetic annotated image."""
        return score_components_v2(text,ROW,self.ontology,score_response,parse_focus_response,parse_structure)

    def test_complete_and_truncated_geometry_equal(self):
        """A missing answer tail affects format/class, not already complete boxes."""
        complete=self.score(FOCUS+'<grounding>\n'+OBJ+TAIL)
        partial=self.score(FOCUS+'<grounding>\n'+OBJ+'\nObject: worker; Box: [')
        self.assertEqual(complete,dict(assessment=1.,structure=1.,object_iou=1.,situation_iou=1.))
        self.assertEqual(partial,dict(assessment=0.,structure=0.,object_iou=1.,situation_iou=1.))

    def test_invalid_geometry_does_not_get_credit(self):
        """Reject reversed, out-of-range, incomplete, NaN and excessive coordinates."""
        for bad in ['[100,20,10,200]','[-1,20,100,200]','[10,20,100,1001]',
                    '[10,20,100]','[10,20,100,200,300]','[NaN,20,100,200]']:
            with self.subTest(box=bad):
                r=self.score(FOCUS.replace('[10, 20, 100, 200]',bad)+'<grounding>\n'+OBJ.replace('[10, 20, 100, 200]',bad))
                self.assertEqual((r['object_iou'],r['situation_iou']),(0.,0.))

    def test_duplicates_cannot_inflate_iou_and_lose_structure(self):
        """Two identical objects cannot match the single GT twice."""
        r=self.score(FOCUS+'<grounding>\n'+OBJ+'\n'+OBJ+TAIL)
        self.assertEqual(r['object_iou'],1.);self.assertEqual(r['structure'],0.)
        self.assertEqual(r['assessment'],1.)

    def test_duplicate_sections_rejected(self):
        """Multiple focus/grounding openings are not silently combined."""
        f=parse_location_fields(FOCUS+FOCUS+'<grounding>\n'+OBJ+'\n<grounding>\n'+OBJ)
        self.assertIsNone(f['focus_bbox']);self.assertEqual(f['objects'],[])

    def test_answer_objects_not_scored(self):
        """Object-shaped text after the answer delimiter cannot add geometry credit."""
        r=self.score(FOCUS+'<grounding>\n<answer>\n'+OBJ+'\n</answer>')
        self.assertEqual(r['object_iou'],0.)

    def test_unknown_object_name_not_rewarded(self):
        """Correct coordinates with an unsupported name still fail name matching."""
        r=self.score(FOCUS+'<grounding>\n'+OBJ.replace('worker','xyz_unseen_type'))
        self.assertEqual(r['object_iou'],0.)


class CharTokenizer:
    """Provide reversible ASCII tokens for deterministic delimiter tests."""

    def encode(self,text,**kwargs):
        """Map characters to code points without hidden BOS/EOS insertion."""
        return list(map(ord,text))

    def decode(self,ids,**kwargs):
        """Decode only the supplied completion tokens."""
        return ''.join(map(chr,ids))


class GuardTests(unittest.TestCase):
    """Check scoped interventions and deterministic fresh-guard replay on CPU."""

    def run_guard(self,text,limit=1024):
        """Exercise the real logits processor on a single synthetic response."""
        import torch
        from generation_guard import GroundingGuard,DEFAULT
        guard=GroundingGuard(CharTokenizer(),0,limit,1,DEFAULT)
        ids=torch.tensor([list(map(ord,text))]);scores=torch.zeros(1,256)
        return guard,guard(ids,scores),ids

    def test_valid_multiple_instances_unchanged(self):
        """Same object type at different coordinates and repeated digits stay allowed."""
        import torch
        guard,scores,_=self.run_guard(FOCUS+'<grounding>\n'+OBJ+'\n'+OBJ.replace('100, 200','110, 210'))
        self.assertTrue(torch.equal(scores,torch.zeros_like(scores)));self.assertEqual(guard.events,[])

    def test_duplicate_closes_grounding(self):
        """A repeated complete object line triggers only section delimiters."""
        import torch
        text=FOCUS+'<grounding>\n'+'\n'.join([OBJ]*4)
        guard,scores,ids=self.run_guard(text)
        suffix=[]
        for _ in range(len(guard.plan)):
            token=int(scores.argmax());suffix.append(token)
            ids=torch.cat([ids,torch.tensor([[token]])],dim=1)
            scores=guard(ids,torch.zeros_like(scores))
        self.assertEqual(CharTokenizer().decode(suffix),'\n</grounding>\n<answer>\n')
        self.assertEqual(guard.events[0]['reason'],'duplicate_object')

    def test_occasional_duplicate_does_not_cut_remaining_objects(self):
        """One or two duplicate lines alone do not prematurely end a finite list."""
        import torch
        for copies in (2,3):
            guard,scores,_=self.run_guard(FOCUS+'<grounding>\n'+'\n'.join([OBJ]*copies))
            self.assertEqual(guard.events,[])
            self.assertTrue(torch.equal(scores,torch.zeros_like(scores)))

    def test_budget_closes_only_at_complete_object(self):
        """Reserve answer room without interrupting an ordinary box midway."""
        text=FOCUS+'<grounding>\n'+' '*450+OBJ
        guard,_,_=self.run_guard(text,512)
        self.assertEqual(guard.events[0]['reason'],'grounding_budget')
        guard,_,_=self.run_guard(text[:-1],512);self.assertEqual(guard.events,[])

    def test_answer_close_forces_eos(self):
        """A finished answer terminates before a second response can start."""
        _,scores,_=self.run_guard(FOCUS+'<grounding>\n'+OBJ+TAIL)
        self.assertEqual(int(scores.argmax()),1)

    def test_fresh_guard_replay(self):
        """The same exact generated prefix produces identical intervention state."""
        import torch
        text=FOCUS+'<grounding>\n'+'\n'.join([OBJ]*4)
        a,x,_=self.run_guard(text);b,y,_=self.run_guard(text)
        self.assertEqual(a.events,b.events);self.assertTrue(torch.equal(x,y))


if __name__=='__main__':unittest.main()
