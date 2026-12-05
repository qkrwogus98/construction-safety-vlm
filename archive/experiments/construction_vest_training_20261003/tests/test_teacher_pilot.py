"""CPU tests for deterministic train-only pilot export without teacher execution."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("vest_teacher_pilot_test_module", ROOT / "teacher_pilot.py")
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


def candidate_rows():
    """Provide 50 paired train conditions with two distinct images per class."""
    result = []
    for condition in range(1, 51):
        for assessment in ("normal", "abnormal"):
            for instance in range(2):
                identifier = f"opaque-{condition:02d}-{assessment[0]}-{instance}"
                sentence = f"condition {condition} is visible and {assessment}"
                result.append({"id": identifier, "image": f"/source/label-bearing/{identifier}.jpg", "prompt": "fixed policy prompt",
                               "image_sha256": "a" * 64, "width": 640, "height": 480,
                               "image_orientation_policy": "stored_pixels_no_exif", "exif_orientation": 1,
                               "answer": "source-short text",
                               "reference": {"id": identifier, "split": "train", "assessment": assessment,
                                             "condition_id": f"{condition:02d}", "source_situation": sentence,
                                             "hazard_name_target": sentence if assessment == "abnormal" else "No Hazard Detected",
                                             "existence_target": "Exist" if assessment == "abnormal" else "Not exist",
                                             "label_authority": "source_annotation; no new visual/human verification"}})
    return result


class TeacherPilotTests(unittest.TestCase):
    """Check the invariants that prevent a proposal from looking like real labels."""

    def test_selection_is_balanced_diverse_and_independent_of_input_order(self):
        """Thirty records cover thirty conditions with fifteen decisions per class."""
        rows = candidate_rows()
        chosen = pilot.choose_pilot(rows, 30, 17)
        self.assertEqual(chosen, pilot.choose_pilot(list(reversed(rows)), 30, 17))
        self.assertEqual(len(chosen), 30)
        self.assertEqual(sum(row["reference"]["assessment"] == "normal" for row in chosen), 15)
        self.assertEqual(len({row["reference"]["condition_id"] for row in chosen}), 30)
        self.assertNotEqual([row["id"] for row in chosen], [row["id"] for row in pilot.choose_pilot(rows, 30, 18)])

    def test_held_out_candidate_is_rejected_without_fallback(self):
        """Any validation/test row passed to selection must fail, even if unselected."""
        rows = candidate_rows()
        rows[-1]["reference"]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "train only"):
            pilot.choose_pilot(rows)

    def test_count_and_balance_requirements_fail_explicitly(self):
        """Odd counts or insufficient polarity classes cannot silently change scope."""
        for count in (0, 1, 3, 31):
            with self.assertRaises(ValueError):
                pilot.choose_pilot(candidate_rows(), count)
        normal = [row for row in candidate_rows() if row["reference"]["assessment"] == "normal"]
        with self.assertRaisesRegex(ValueError, "balanced"):
            pilot.choose_pilot(normal, 30)

    def test_schemas_separate_trainable_model_output_from_review_needed(self):
        """Human/ready claims cannot be fabricated by the pilot's label schema."""
        schema = pilot.teacher_schema()
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["required"]), {"id", "answer", "provenance"})
        provenance = schema["properties"]["provenance"]["properties"]
        self.assertNotIn("human_reviewed", provenance["review_authority"]["enum"])
        self.assertIs(provenance["source_bbox_used"]["const"], False)
        flagged = pilot.review_needed_schema()
        self.assertIs(flagged["properties"]["training_ready"]["const"], False)
        self.assertNotIn("answer", flagged["properties"])

    def export_fixture(self, root, name="output", count=30, seed=None):
        """Mock strict source reading only; exercise the actual filesystem exporter."""
        config_path = root / "config.json"
        config = {"stage": "sft", "warmup_recipe": "source_short_v1", "seed": 17,
                  "prepared_data_dir": str(root / "prepared"), "preparation_code_dir": str(root / "code"),
                  "original_dataset_dir": str(root / "original"), "expected_counts": {"train": 13176, "validation": 1647, "test": 1647}}
        config_path.write_text(json.dumps(config))
        identity = {"identity_sha256": "b" * 64}
        with patch.object(pilot.data_contract, "read_config", return_value=config) as read_config, \
             patch.object(pilot.data_contract, "load_rows", return_value=candidate_rows()) as load_rows, \
             patch.object(pilot.data_contract, "data_identity", return_value=identity) as read_identity, redirect_stdout(io.StringIO()):
            report = pilot.export_pilot(config_path, root / name, count=count, seed=seed)
        read_config.assert_called_once_with(config_path, stage="sft")
        load_rows.assert_called_once_with(config, "train")
        read_identity.assert_called_once_with(config)
        return report, root / name

    def test_export_writes_no_teacher_labels_and_no_gt_annotations(self):
        """Export must consist of instructions/manifest/schema, not fabricated answers."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            report, output = self.export_fixture(root)
            self.assertEqual(report["status"], "export_complete_teacher_not_run")
            self.assertEqual(report["teacher_api_calls"], 0)
            self.assertEqual(report["human_reviews_created"], 0)
            self.assertEqual(report["trainable_teacher_records_created"], 0)
            self.assertIs(report["pilot_is_not_full_training_corpus"], True)
            self.assertFalse((output / "train.teacher.jsonl").exists())
            rows = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 30)
            for row in rows:
                self.assertEqual(row["split"], "train")
                self.assertIs(row["training_ready"], False)
                for forbidden in ("objects", "focus_bbox", "focus_bbox_normalized_1000", "answer", "scenario", "condition_id", "bbox_2d"):
                    self.assertNotIn(forbidden, row)
            events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
            self.assertEqual(events[0]["event"], "pilot_export_started")
            self.assertEqual(events[-1]["event"], "pilot_export_completed")
            self.assertEqual(report["prompt_sha256"], pilot._sha256(output / "PROMPT.md"))
            for name, digest in report["outputs_sha256"].items():
                self.assertEqual(digest, pilot._sha256(output / name))

    def test_manifest_and_prompt_are_reproducible_without_source_mutation(self):
        """Different export directories yield the same manifest and prompt bytes."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first, a = self.export_fixture(root, "a")
            before = (root / "config.json").read_bytes()
            second, b = self.export_fixture(root, "b")
            self.assertEqual((a / "manifest.jsonl").read_bytes(), (b / "manifest.jsonl").read_bytes())
            self.assertEqual((a / "PROMPT.md").read_bytes(), (b / "PROMPT.md").read_bytes())
            self.assertEqual(first["selected_ids"], second["selected_ids"])
            self.assertEqual(before, (root / "config.json").read_bytes())

    def test_export_refuses_existing_destination(self):
        """Running twice must not overwrite prior pilot evidence or reviews."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.export_fixture(root)
            with self.assertRaises(FileExistsError):
                self.export_fixture(root)

    def test_export_requires_source_short_and_rejects_input_subdirectory(self):
        """A teacher output is not silently reused as new ground-truth input."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "config.json"
            path.write_text("{}")
            external = {"warmup_recipe": "external_teacher_v1"}
            with patch.object(pilot.data_contract, "read_config", return_value=external):
                with self.assertRaisesRegex(ValueError, "source_short_v1"):
                    pilot.export_pilot(path, root / "out")
            config = {"warmup_recipe": "source_short_v1", "seed": 17, "prepared_data_dir": str(root / "prepared"),
                      "preparation_code_dir": str(root / "code"), "original_dataset_dir": str(root / "original")}
            with patch.object(pilot.data_contract, "read_config", return_value=config):
                with self.assertRaisesRegex(ValueError, "immutable"):
                    pilot.export_pilot(path, root / "prepared" / "out")

    def test_cli_defaults_to_thirty_and_configuration_seed(self):
        """The CLI is an export entrypoint with no live/teacher/model switch."""
        with patch.object(pilot, "export_pilot", return_value={}) as export:
            pilot.main(["--config", "/tmp/example.json", "--output", "/tmp/new_pilot"])
        export.assert_called_once_with(Path("/tmp/example.json").resolve(), Path("/tmp/new_pilot"), 30, None)


if __name__ == "__main__":
    unittest.main()
