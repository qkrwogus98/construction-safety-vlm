"""Check failures that would corrupt a source-conditioned teacher corpus."""
import copy
import unittest
from generate_train import validate


class ContractTests(unittest.TestCase):
    """Reject missing pixels, mixed sample IDs and modified target structures."""

    def setUp(self):
        """Use explicit synthetic content for parser checks, never as corpus data."""
        self.sources = [{"id": "a"}, {"id": "b"}]
        self.valid = {"records": [{"id": name, "image_inspected": True,
            "source_labels_read": True, "think": "A rail is visible.",
            "reflect": "It borders the depicted platform.", "alignment": "supported",
            "annotation_note": ""} for name in ("a", "b")]}

    def test_missing_and_reordered_rows_are_rejected(self):
        """Generation must match the fixed image attachment order exactly."""
        for indices in ([0], [1, 0], [0, 0]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                validate({"records": [self.valid["records"][i] for i in indices]}, self.sources)

    def test_unseen_pixels_cannot_pass(self):
        """A false image acknowledgement must stop the batch, not become a label."""
        value = copy.deepcopy(self.valid)
        value["records"][0]["image_inspected"] = False
        with self.assertRaises(ValueError):
            validate(value, self.sources)

    def test_coordinates_and_target_injection_are_rejected(self):
        """Model text cannot inject boxes, format blocks or source final fields."""
        for text in ("[1, 2, 3, 4]", "bbox_2d", "<answer>Normal</answer>", "Existence: Exist"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                value = copy.deepcopy(self.valid)
                value["records"][0]["think"] = text
                validate(value, self.sources)

    def test_conflicts_are_retained_with_notes(self):
        """Apparent conflicts stay in the corpus audit and are not silently dropped."""
        value = copy.deepcopy(self.valid)
        value["records"][0]["alignment"] = "apparent_conflict"
        with self.assertRaises(ValueError):
            validate(value, self.sources)
        value["records"][0]["annotation_note"] = "Source and visible arrangement differ."
        self.assertEqual(len(validate(value, self.sources)), 2)


if __name__ == "__main__":
    unittest.main()
