"""Check failures that would corrupt a source-conditioned teacher corpus."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from generate_train import validate, stage_images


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

    def test_server_local_staging_uses_exact_bytes_without_network(self):
        """Transport changes must preserve image bytes and avoid SSH/subprocess calls."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.jpg"
            source.write_bytes(b"synthetic transport-test bytes; not a dataset image")
            out = root / "stage"
            out.mkdir()
            row = {"id": "test", "image": str(source),
                   "image_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
            with patch("generate_train.subprocess.run") as network:
                paths = stage_images([row], out)
                network.assert_not_called()
            self.assertEqual(paths[0].read_bytes(), source.read_bytes())

    def test_modified_source_image_is_rejected(self):
        """A changed local image must fail rather than produce a silently different target."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.jpg"
            source.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                stage_images([{"id": "test", "image": str(source), "image_sha256": "0" * 64}], root)


if __name__ == "__main__":
    unittest.main()
