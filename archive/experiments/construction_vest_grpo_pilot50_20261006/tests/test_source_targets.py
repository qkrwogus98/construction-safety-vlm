"""CPU regression checks for the approved whole-train source-target export."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("vest_source_export", ROOT / "tools/prepare_source_short_sft.py")
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)


class SourceTargetTests(unittest.TestCase):
    """Use all 100 scenario types, with no held-out files present in the fixture."""

    def setUp(self):
        """Build original train and immutable preparation files, including GT-only traps."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.prepared, self.original, self.code = [self.root / name for name in ("prepared", "original", "code")]
        for folder in (self.prepared, self.original, self.code):
            folder.mkdir()
        self.prompt = "Inspect the one primary situation. Provide native VEST output."
        (self.code / "evaluation_prompt.txt").write_text(self.prompt + "\n")
        self.config = {"stage": "sft", "warmup_recipe": "source_short_v1", "prepared_data_dir": str(self.prepared),
                       "original_dataset_dir": str(self.original), "preparation_code_dir": str(self.code),
                       "expected_counts": {"train": 100, "validation": 1, "test": 1}}
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps(self.config))
        original, policies, references, drafts, catalog = [], [], [], [], {}
        for polarity in ("N", "Y"):
            for index in range(1, 51):
                code = f"{polarity}-{index:02d}"
                assessment = "abnormal" if polarity == "N" else "normal"
                situation = f"condition {index} is {'unsafe' if polarity == 'N' else 'safe'}"
                value = {"assessment": assessment, "source_situation": situation, "condition_id": f"{index:02d}",
                         "hazard_condition": f"condition {index} is unsafe",
                         "hazard_name_target": situation if polarity == "N" else "No Hazard Detected",
                         "existence_target": "Exist" if polarity == "N" else "Not exist"}
                catalog[code] = value
                policy = {"id": f"train-{code}", "image": "/images/source.jpg", "image_sha256": "a" * 64,
                          "width": 640, "height": 480, "image_orientation_policy": "raw_pixels_no_exif_transpose",
                          "exif_orientation": 1, "prompt": self.prompt}
                source = {key: value for key, value in policy.items() if key != "prompt"}
                source.update(scenario=code, assessment=assessment,
                              answer=f"Assessment: {assessment.title()}\nSituation: {situation}\nObject: GT_ONLY_TRAP; Box: [1, 2, 3, 4]",
                              objects=[{"name": "GT_ONLY_TRAP", "box": [1, 2, 3, 4]}])
                reference = {"id": policy["id"], "split": "train", "scenario": code, **value,
                             "label_authority": "source_annotation; no new visual/human verification"}
                draft = {"id": policy["id"], "answer": exporter.data._source_answer(reference),
                         "training_ready": False, "coordinates_supervised": False,
                         "provenance": exporter.data.DRAFT_PROVENANCE}
                original.append(source); policies.append(policy); references.append(reference); drafts.append(draft)
        self.values = (original, policies, references, drafts)
        self.taxonomy = {"scenarios": catalog, "derived_from": "train only", "label_authority": references[0]["label_authority"]}
        for path, rows in ((self.original / "train.jsonl", original),
                           (self.prepared / "train.policy_inputs.jsonl", policies),
                           (self.prepared / "train.reward_references.jsonl", references),
                           (self.prepared / "train.warmup_DRAFT.jsonl", drafts)):
            exporter.write_jsonl(path, rows)
        exporter.atomic_json(self.prepared / "taxonomy.json", self.taxonomy)
        self.rehash()

    def rehash(self):
        """Refresh fixture manifest only, allowing deeper semantic mutation tests."""
        report = {"status": "complete", "warmup_training_ready": False,
                  "source_sha256": {"train": exporter.data._sha256(self.original / "train.jsonl")},
                  "prompt_sha256": exporter.data._sha256(self.code / "evaluation_prompt.txt"),
                  "outputs_sha256": {p.name: exporter.data._sha256(p) for p in self.prepared.iterdir() if p.name != "REPORT.json"}}
        exporter.atomic_json(self.prepared / "REPORT.json", report)

    def export(self, destination):
        """Bypass only production sample-count config parsing for the small fixture."""
        with mock.patch.object(exporter.data, "read_config", return_value=self.config), contextlib.redirect_stdout(io.StringIO()):
            return exporter.export_targets(self.config_path, destination)

    def test_repeated_exports_match_preserve_sources_and_need_no_held_out_files(self):
        """All targets preserve source labels while GT coordinates and held-out data stay absent."""
        before = {p: p.read_bytes() for p in self.prepared.iterdir()}
        first = self.export(self.root / "first")
        second = self.export(self.root / "second")
        self.assertEqual(first["outputs_sha256"], second["outputs_sha256"])
        self.assertEqual(first["count"], 100)
        self.assertEqual(first["scenario_count"], 100)
        self.assertEqual(first["assessment_counts"], {"abnormal": 50, "normal": 50})
        self.assertEqual(first["held_out_label_files_read"], [])
        self.assertEqual(before, {p: p.read_bytes() for p in self.prepared.iterdir()})
        raw = (self.root / "first/train.sft_targets.jsonl").read_text()
        self.assertNotIn("GT_ONLY_TRAP", raw)
        self.assertNotIn("[1, 2, 3, 4]", raw)
        self.assertTrue(all(r["provenance"] == "deterministic_source_template" for r in exporter.data._read_jsonl(self.root / "first/train.sft_targets.jsonl")))

    def test_original_label_disagreement_is_not_overwritten_from_preparation(self):
        """A hash-consistent altered original label cannot be ignored in favor of the draft."""
        rows = self.values[0]
        rows[0]["answer"] = rows[0]["answer"].replace("condition 1 is unsafe", "different condition")
        exporter.write_jsonl(self.original / "train.jsonl", rows)
        self.rehash()
        with self.assertRaisesRegex(ValueError, "original train labels"):
            self.export(self.root / "bad")
        self.assertFalse((self.root / "bad/REPORT.json").exists())
        self.assertTrue((self.root / "bad/FAILED.json").exists())

    def test_duplicate_id_or_reordered_draft_is_rejected(self):
        """Every original image must have exactly its own target at the same position."""
        rows = self.values[3]
        rows[0], rows[1] = rows[1], rows[0]
        exporter.write_jsonl(self.prepared / "train.warmup_DRAFT.jsonl", rows)
        self.rehash()
        with self.assertRaisesRegex(ValueError, "IDs or order"):
            self.export(self.root / "reordered")
        rows[1]["id"] = rows[0]["id"]
        exporter.write_jsonl(self.prepared / "train.warmup_DRAFT.jsonl", rows)
        self.rehash()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.export(self.root / "duplicated")

    def test_coordinate_target_is_rejected_even_if_copied_consistently(self):
        """Coordinate exclusion survives coordinated changes to source, reference and draft."""
        original, policies, references, drafts = self.values
        sentence = "unsafe area [1, 2, 3, 4]"
        original[0]["answer"] = f"Assessment: Abnormal\nSituation: {sentence}"
        references[0]["source_situation"] = references[0]["hazard_name_target"] = sentence
        self.taxonomy["scenarios"]["N-01"].update(source_situation=sentence, hazard_name_target=sentence)
        drafts[0]["answer"] = exporter.data._source_answer(references[0])
        with self.assertRaisesRegex(ValueError, "Coordinates"):
            exporter.validate_records(self.config, original, policies, references, drafts, self.taxonomy, self.prompt)

    def test_all_scenarios_must_be_present(self):
        """An incomplete scenario catalog cannot pass a full-corpus approval."""
        del self.taxonomy["scenarios"]["Y-50"]
        with self.assertRaisesRegex(ValueError, "100 train scenarios"):
            exporter.validate_records(self.config, *self.values, self.taxonomy, self.prompt)

    def test_existing_destination_and_source_output_are_rejected(self):
        """Repeated commands preserve published evidence and never overwrite source files."""
        target = self.root / "existing"
        target.mkdir()
        with self.assertRaises(FileExistsError):
            self.export(target)
        with self.assertRaisesRegex(ValueError, "separate"):
            self.export(self.prepared / "new")


if __name__ == "__main__":
    unittest.main()
