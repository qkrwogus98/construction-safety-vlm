"""Validate review-only edits, field roles, physical signage and frozen answers."""
import copy
import unittest
import review as r


class FullReviewTests(unittest.TestCase):
    def setUp(self):
        """Use a concise legitimate source example as a structural test fixture."""
        self.source={'id':'s1','existing_think':'A screen labeled as a spark-prevention cover stands beside the saw.',
            'existing_reflect':'The screen forms a barrier beside the cutting area.',
            'hazard_name_target':'No Hazard Detected','existence_target':'Not exist'}
        self.row={'id':'s1','image_inspected':True,'source_labels_read':True,'prior_explanation_read':True,
            'decision':'keep','think':self.source['existing_think'],'reflect':self.source['existing_reflect'],
            'change_reasons':[],'review_note':'The description and safety connection are relevant.',
            'source_explanation_fit':'supported','audit_note':''}

    def test_physical_labeled_screen_allowed(self):
        """The previous failure must not recur for an ordinary image inscription."""
        self.assertEqual(r.validate({'records':[self.row]},[self.source]),[self.row])

    def test_safety_interpretation_not_banned(self):
        """Allow normal/abnormal safety words when they are not critiques of GT."""
        row=copy.deepcopy(self.row);row.update(decision='revise',change_reasons=['reflect_not_verification'],
            reflect='The continuous barrier supports a normal edge-protection assessment for the visible section.')
        r.validate({'records':[row]},[self.source])

    def test_explicit_label_comment_rejected(self):
        """Detect actual ground-truth discussion rather than banning the word labeled."""
        for text in ['The provided normal label is doubtful.','This conflicts with the normal assessment.',
                     'The source annotation is wrong about the ground truth label.']:
            row=copy.deepcopy(self.row);row.update(decision='revise',reflect=text,change_reasons=['label_meta_comment'])
            with self.assertRaises(ValueError): r.validate({'records':[row]},[self.source])

    def test_keep_must_be_exact(self):
        """A keep decision cannot silently edit accepted target text."""
        row=copy.deepcopy(self.row);row['reflect']+=' Extra.'
        with self.assertRaises(ValueError):r.validate({'records':[row]},[self.source])

    def test_revise_requires_edit(self):
        """Prevent inflated revision counts when the text has not changed."""
        row=copy.deepcopy(self.row);row.update(decision='revise',change_reasons=['other'])
        with self.assertRaises(ValueError):r.validate({'records':[row]},[self.source])

    def test_no_coordinates_or_answer_fields(self):
        """Keep the user's no-bbox SFT target contract intact."""
        for text in ['Box [1, 2, 3, 4] is safe.','Hazard Name: something','<answer>normal</answer>']:
            row=copy.deepcopy(self.row);row.update(decision='revise',think=text,change_reasons=['format_issue'])
            with self.assertRaises(ValueError):r.validate({'records':[row]},[self.source])

    def test_all_three_inputs_must_be_read(self):
        """Review requires image, ground truth and existing explanation, not just labels."""
        for key in ['image_inspected','source_labels_read','prior_explanation_read']:
            row=copy.deepcopy(self.row);row[key]=False
            with self.assertRaises(ValueError):r.validate({'records':[row]},[self.source])

    def test_keep_preserves_original_authorship(self):
        """A Sol review does not retroactively make unchanged Astra text Sol-authored."""
        original={'id':'s1','answer':'original','provenance':{'teacher_model':'gpt-6-astra'}}
        r.ORIGINALS['s1']=original
        self.assertEqual(r.make_teacher(self.source,self.row,{'protocol_sha256':'a'*64}),original)

    def test_revised_final_is_fixed(self):
        """The reviewer cannot alter source final labels through generated explanations."""
        row=copy.deepcopy(self.row);row['decision']='revise'
        result=r.make_teacher(self.source,row,{'protocol_sha256':'a'*64})
        self.assertTrue(result['answer'].endswith('Hazard Name: No Hazard Detected; Existence: Not exist.</answer>'))
        self.assertEqual(result['provenance']['teacher_model'],'gpt-6.1-sol')


if __name__=='__main__':
    unittest.main()
