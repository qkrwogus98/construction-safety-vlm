"""Meaningful CPU checks for split integrity, immutable drafts and scheduling."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("vest_training_data_contract", ROOT / "data_contract.py")
data = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(data)


def write_json(path, value):
    """Persist a fixture object in the same JSON type contract as prepared data."""
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path, values):
    """Write complete fixture records without blank rows or truncated tails."""
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in values), encoding="utf-8")


class DataContractTests(unittest.TestCase):
    """Exercise failure paths rather than mirroring the successful merge only."""

    def setUp(self):
        """Construct a tiny structurally valid preparation without model loading."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.prepared = self.root / "prepared"
        self.code = self.root / "code"
        self.prepared.mkdir()
        self.code.mkdir()
        self.prompt = 'Look at the image; return <think>, <reflect>, <answer> and "bbox_2d" evidence.'
        (self.code / "evaluation_prompt.txt").write_text(self.prompt + "\n")
        (self.code / "prepare_data.py").write_text('"""Fixture preparation source."""\n')
        self.config = {"prepared_data_dir": str(self.prepared), "preparation_code_dir": str(self.code),
                       "expected_counts": {"train": 2, "validation": 1, "test": 1},
                       "warmup_recipe": "source_short_v1", "adaptation_acknowledged": True,
                       "model_path": "/models/" + data.MODEL_REVISION, "model_revision": data.MODEL_REVISION}
        self.catalog = {
            "N-01": {"assessment": "abnormal", "source_situation": "railing has a visible gap", "condition_id": "01",
                     "hazard_condition": "railing has a visible gap", "hazard_name_target": "railing has a visible gap", "existence_target": "Exist"},
            "Y-01": {"assessment": "normal", "source_situation": "railing is installed", "condition_id": "01",
                     "hazard_condition": "railing has a visible gap", "hazard_name_target": "No Hazard Detected", "existence_target": "Not exist"}}
        self.taxonomy = {"version": "vest-source-conversion-v1", "derived_from": "train only",
                         "label_authority": "source_annotation; no new visual/human verification", "scenarios": self.catalog}
        write_json(self.prepared / "taxonomy.json", self.taxonomy)
        for split, count in self.config["expected_counts"].items():
            policies, references, drafts = [], [], []
            for index in range(count):
                identifier = f"{split}-{index}"
                scenario = "Y-01" if index % 2 else "N-01"
                policy = {"id": identifier, "image": "/images/label-bearing-path.jpg", "prompt": self.prompt,
                          "image_sha256": "a" * 64, "width": 640, "height": 480,
                          "image_orientation_policy": "raw_pixels_no_exif_transpose", "exif_orientation": 1}
                reference = {"id": identifier, "split": split, "scenario": scenario, **self.catalog[scenario],
                             "label_authority": self.taxonomy["label_authority"]}
                draft = {"id": identifier, "answer": data._source_answer(reference), "training_ready": False,
                         "coordinates_supervised": False, "provenance": data.DRAFT_PROVENANCE}
                policies.append(policy); references.append(reference); drafts.append(draft)
            for name, rows in (("policy_inputs", policies), ("reward_references", references), ("warmup_DRAFT", drafts),
                               ("evaluation_ONLY", [{"id": row["id"], "objects": ["GT only"], "focus_bbox": [1, 2, 3, 4]} for row in policies])):
                write_jsonl(self.prepared / f"{split}.{name}.jsonl", rows)
        write_jsonl(self.prepared / "scenario_review.jsonl", [{"scenario": "N-01"}])
        self.report = {"status": "complete", "version": "vest-source-conversion-v1", "ids_and_order_preserved": True,
                       "split_id_overlap": 0, "dropped_rows": 0, "source_bbox_used_in_training_payload": False,
                       "warmup_training_ready": False,
                       "counts": {split: {"count": count} for split, count in self.config["expected_counts"].items()},
                       "source_sha256": {split: "b" * 64 for split in self.config["expected_counts"]},
                       "prompt_sha256": data._sha256(self.code / "evaluation_prompt.txt")}
        self.rehash()

    def rehash(self):
        """Update only fixture hashes so semantic corruption reaches schema checks."""
        self.report["outputs_sha256"] = {path.name: data._sha256(path) for path in self.prepared.glob("*.json*")
                                          if path.name != "REPORT.json"}
        write_json(self.prepared / "REPORT.json", self.report)

    def change_rows(self, filename, mutate):
        """Alter one fixture export and refresh hashes to test deeper validation."""
        path = self.prepared / filename
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        mutate(rows)
        write_jsonl(path, rows)
        self.rehash()

    def select_source_targets(self):
        """Create a pinned approval artifact containing the unchanged fixture targets."""
        self.selected = self.root / "selected"
        self.selected.mkdir()
        drafts = data._read_jsonl(self.prepared / "train.warmup_DRAFT.jsonl")
        targets = [{"id": row["id"], "answer": row["answer"], "provenance": "deterministic_source_template"} for row in drafts]
        write_jsonl(self.selected / "train.sft_targets.jsonl", targets)
        write_jsonl(self.selected / "scenario_audit.jsonl", [{"scenario": "N-01"}, {"scenario": "Y-01"}])
        write_json(self.selected / "RECIPE.json", {"recipe": "source_short_v1"})
        self.selected_report = {"version": "vest-approved-source-targets-v1", "status": "complete",
            "recipe": "source_short_v1", "recipe_approved": True, "provenance": "deterministic_source_template",
            "split": "train", "count": 2, "source_train_sha256": self.report["source_sha256"]["train"]}
        self.config["selected_source_targets_dir"] = str(self.selected)
        self.repin_selected_targets()

    def repin_selected_targets(self):
        """Refresh fixture approval hashes to exercise content checks independently of hashing."""
        names = ("train.sft_targets.jsonl", "scenario_audit.jsonl", "RECIPE.json")
        self.selected_report["outputs_sha256"] = {name: data._sha256(self.selected / name) for name in names}
        write_json(self.selected / "REPORT.json", self.selected_report)
        self.config["selected_source_targets_report_sha256"] = data._sha256(self.selected / "REPORT.json")

    def test_selected_targets_match_existing_training_answers_and_are_pinned(self):
        """Selection changes provenance, not source answers or held-out targets."""
        original = data.load_rows(self.config, "train")
        validation = data.load_rows(self.config, "validation")
        self.select_source_targets()
        self.assertEqual(data.load_rows(self.config, "train"), original)
        self.assertEqual(data.load_rows(self.config, "validation"), validation)
        self.assertIn("train.sft_targets.jsonl", data.data_identity(self.config)["selected_source_targets_sha256"])
        self.assertFalse(data._read_json(self.prepared / "REPORT.json")["warmup_training_ready"])

    def test_selected_target_file_and_report_hash_mutation_are_rejected(self):
        """A pinned artifact cannot be replaced while retaining an old training identity."""
        self.select_source_targets()
        target = self.selected / "train.sft_targets.jsonl"
        target.write_text(target.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "file hash"):
            data.load_rows(self.config, "train")
        report = self.selected / "REPORT.json"
        report.write_text(report.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "report hash"):
            data.load_rows(self.config, "train")

    def test_rehashed_target_cannot_add_facts_or_claim_human_provenance(self):
        """Even a repinned file must preserve the selected source-only answer contract."""
        self.select_source_targets()
        path = self.selected / "train.sft_targets.jsonl"
        rows = data._read_jsonl(path)
        rows[0]["answer"] = rows[0]["answer"].replace("<think>", "<think>A worker is missing a helmet. ")
        write_jsonl(path, rows)
        self.repin_selected_targets()
        with self.assertRaisesRegex(ValueError, "changed the approved"):
            data.load_rows(self.config, "train")
        rows[0]["provenance"] = "human_reviewed"
        write_jsonl(path, rows)
        self.repin_selected_targets()
        with self.assertRaisesRegex(ValueError, "provenance"):
            data.load_rows(self.config, "train")

    def test_merge_has_no_evaluation_annotations_and_preserves_false_flags(self):
        """GT object/region annotations must remain absent from model fields."""
        before = (self.prepared / "train.warmup_DRAFT.jsonl").read_bytes()
        rows = data.load_rows(self.config, "train")
        self.assertEqual([row["id"] for row in rows], ["train-0", "train-1"])
        self.assertEqual(set(rows[0]), data.POLICY_FIELDS | {"answer", "reference"})
        self.assertNotIn("GT only", json.dumps(rows))
        self.assertNotIn("bbox_2d", rows[0]["answer"])
        self.assertEqual(rows[1]["reference"]["existence_target"], "Not exist")
        self.assertEqual(before, (self.prepared / "train.warmup_DRAFT.jsonl").read_bytes())

    def test_model_field_leakage_is_rejected(self):
        """Even a hash-consistent export cannot add object GT to policy input."""
        self.change_rows("train.policy_inputs.jsonl", lambda rows: rows[0].update(objects=["GT"]))
        with self.assertRaisesRegex(ValueError, "annotation leakage"):
            data.load_rows(self.config, "train")

    def test_added_reasoning_or_coordinates_are_rejected(self):
        """The source-short adaptation cannot quietly fabricate richer evidence."""
        self.change_rows("train.warmup_DRAFT.jsonl", lambda rows: rows[0].update(answer=rows[0]["answer"] + ' bbox_2d: [[1,2,3,4]]'))
        with self.assertRaisesRegex(ValueError, "added facts"):
            data.load_rows(self.config, "train")

    def test_held_out_mapping_must_be_frozen_train_taxonomy(self):
        """Held-out categories cannot be added while loading validation."""
        self.change_rows("validation.reward_references.jsonl", lambda rows: rows[0].update(scenario="N-99"))
        with self.assertRaisesRegex(ValueError, "frozen train taxonomy"):
            data.load_rows(self.config, "validation")

    def test_export_reordering_is_rejected(self):
        """Matching ID sets are insufficient: prepared exact order must agree."""
        self.change_rows("train.reward_references.jsonl", lambda rows: rows.reverse())
        with self.assertRaisesRegex(ValueError, "exact order"):
            data.load_rows(self.config, "train")

    def test_cross_split_overlap_is_rejected(self):
        """A train ID copied into held-out policy metadata must fail before load."""
        self.change_rows("test.policy_inputs.jsonl", lambda rows: rows[0].update(id="train-0"))
        with self.assertRaisesRegex(ValueError, "overlap"):
            data.load_rows(self.config, "train")

    def test_hash_mutation_is_rejected_before_semantic_validation(self):
        """A changed prepared draft invalidates identity instead of being reused."""
        path = self.prepared / "train.warmup_DRAFT.jsonl"
        path.write_text(path.read_text().replace("primary", "new"))
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            data.load_rows(self.config, "train")

    def test_missing_acknowledgment_is_rejected(self):
        """Preparation's false readiness cannot become implicit training approval."""
        self.config["adaptation_acknowledged"] = False
        with self.assertRaisesRegex(ValueError, "explicit adaptation"):
            data.load_rows(self.config, "train")

    def test_identity_pins_exports_prompt_and_code(self):
        """Identity changes when executable preparation content changes."""
        identity = data.data_identity(self.config)
        self.assertEqual(len(identity["prepared_files_sha256"]), 15)
        (self.code / "prepare_data.py").write_text('"""Changed fixture source."""\n')
        self.assertNotEqual(identity["identity_sha256"], data.data_identity(self.config)["identity_sha256"])

    def test_sampling_order_is_independent_of_input_order_and_global_rng(self):
        """Restart order/seed should depend only on the pinned explicit inputs."""
        rows = [{"id": str(index)} for index in range(20)]
        self.assertEqual(data.stable_order(rows, 17, 0), data.stable_order(list(reversed(rows)), 17, 0))
        self.assertNotEqual(data.stable_order(rows, 17, 0), data.stable_order(rows, 17, 1))
        self.assertEqual(data.candidate_seed(17, 4, "image"), data.candidate_seed(17, 4, "image"))
        self.assertNotEqual(data.candidate_seed(17, 4, "image"), data.candidate_seed(17, 5, "image"))

    def teacher_fixture(self):
        """Provide an external model-generated train corpus with honest provenance."""
        teacher = self.root / "teacher"
        teacher.mkdir()
        self.config.update(warmup_recipe="external_teacher_v1", teacher_data_dir=str(teacher))
        rows = []
        references = [json.loads(line) for line in (self.prepared / "train.reward_references.jsonl").read_text().splitlines()]
        for reference in references:
            rows.append({"id": reference["id"],
                         "answer": data._source_answer(reference).replace("<think>", "<think>I inspect the visible railing. "),
                         "provenance": {"teacher_model": "external-example-model", "teacher_prompt_sha256": "c" * 64,
                                        "review_authority": "model_generated_not_human_reviewed",
                                        "source_bbox_used": False, "coordinates_supervised": False}})
        write_jsonl(teacher / "train.teacher.jsonl", rows)
        return teacher, rows

    def test_external_teacher_requires_train_and_keeps_held_out_labels_separate(self):
        """Only supplied train reasoning changes; absent held-out teacher uses source labels."""
        teacher, rows = self.teacher_fixture()
        train = data.load_rows(self.config, "train")
        self.assertEqual(train[0]["answer"], rows[0]["answer"])
        validation = data.load_rows(self.config, "validation")
        self.assertNotIn("I inspect", validation[0]["answer"])
        identity = data.data_identity(self.config)
        self.assertEqual(set(identity["teacher_files_sha256"]), {"train"})
        (teacher / "train.teacher.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "absent"):
            data.load_rows(self.config, "validation")

    def test_external_teacher_cannot_claim_human_review(self):
        """Model output provenance is never relabeled as human annotation."""
        teacher, rows = self.teacher_fixture()
        rows[0]["provenance"]["review_authority"] = "human_reviewed"
        write_jsonl(teacher / "train.teacher.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "human review"):
            data.load_rows(self.config, "train")

    def test_external_teacher_cannot_add_coordinates(self):
        """A richer teacher trace still cannot smuggle GT localization supervision."""
        teacher, rows = self.teacher_fixture()
        rows[0]["answer"] = rows[0]["answer"].replace("</think>", " [1, 2, 3, 4]</think>")
        write_jsonl(teacher / "train.teacher.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "coordinate target"):
            data.load_rows(self.config, "train")

    def test_partial_final_batch_and_exposure_are_exact(self):
        """Five images at batch two means three updates with last denominator one."""
        plan = data.stage_plan({"prompts_per_step": 2, "epochs": 2, "max_steps": None}, 5)
        self.assertEqual((plan["total_steps"], plan["last_batch_size"], plan["planned_image_exposures"]), (6, 1, 10))
        capped = data.stage_plan({"prompts_per_step": 2, "epochs": 2, "max_steps": 4}, 5)
        self.assertEqual((capped["last_batch_size"], capped["planned_image_exposures"]), (2, 7))

    def test_production_configs_pin_comparison_and_starting_adapter(self):
        """Production GRPO uses the completed teacher SFT and full train exactly once."""
        grpo = data.read_config(ROOT / "configs/grpo_vest_fulltrain.json", "grpo")
        self.assertEqual(data.stage_plan(grpo, 13176)["total_steps"], 6588)
        self.assertEqual(grpo["warmup_recipe"], "external_teacher_v1")
        self.assertIn("vest_sft_fulltrain_1epoch_20261005", grpo["initial_adapter_path"])
        self.assertEqual(grpo["learning_rate"], 2e-6)
        self.assertEqual(grpo["eval_steps"], 1000)
        self.assertEqual(grpo["paper_reward_contract"]["format_max"], .5)
        self.assertTrue(grpo["paper_reward_contract"]["type_zero_for_normal_gt"])
        with tempfile.TemporaryDirectory() as directory:
            changed = dict(grpo, initial_adapter_path="/runs/focus_sft_adapter")
            path = Path(directory) / "invalid.json"
            write_json(path, changed)
            with self.assertRaisesRegex(ValueError, "Focus"):
                data.read_config(path, "grpo")

    def test_advantage_epsilon_cannot_silently_override_legacy_constant(self):
        """Reject a declared epsilon that legacy score_group would otherwise ignore."""
        grpo = data.read_config(ROOT / "configs/grpo_vest_fulltrain.json", "grpo")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid-epsilon.json"
            write_json(path, {**grpo, "advantage_epsilon": 1e-5})
            with self.assertRaisesRegex(ValueError, "fixes advantage_epsilon to 1e-6"):
                data.read_config(path, "grpo")

    def test_sampling_warps_cannot_break_single_update_policy_assumption(self):
        """Reject valid sampling ranges that change the distribution used as old."""
        grpo = data.read_config(ROOT / "configs/grpo_vest_fulltrain.json", "grpo")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "warped-sampling.json"
            for key, value in (("temperature", .7), ("top_p", .9), ("top_k", 20)):
                with self.subTest(setting=key):
                    write_json(path, {**grpo, key: value})
                    with self.assertRaisesRegex(ValueError, "unwarped sampling"):
                        data.read_config(path, "grpo")


if __name__ == "__main__":
    unittest.main()
