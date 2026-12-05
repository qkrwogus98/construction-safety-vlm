"""Protect the changed paper gates and explicit study-launch boundary."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from legacy import ProfileJudge
from train import profile_gate, validation_checkpoint_eligible


class PaperGateTests(unittest.TestCase):
    """Test operational failures that could silently change the comparison."""

    def test_baseline_is_reported_but_excluded_from_selected_grpo_checkpoint(self):
        """A strong step-zero score must not masquerade as an RL-trained checkpoint."""
        config = {"selection_policy": {"exclude_baseline_step0": True}}
        self.assertFalse(validation_checkpoint_eligible(config, 0))
        self.assertTrue(validation_checkpoint_eligible(config, 1000))
        self.assertTrue(validation_checkpoint_eligible(config, 6588))

    def test_normal_resource_fixture_never_returns_type_reward(self):
        """Resource-only mock rewards must obey the same normal-GT eligibility rule."""
        judge = ProfileJudge()
        self.assertEqual([judge.score({"assessment": "normal"}, "candidate", "q")["type"] for _ in range(4)], [0.] * 4)
        with self.assertRaises(ValueError):
            judge.score({}, "candidate", "q")

    def test_failed_or_missing_live_rubric_cannot_authorize_training(self):
        """Measured latency alone is insufficient for accepting the semantic judge."""
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            device = {"name": "fixture", "total_gib": 96., "memory_fraction": .35}
            resource = {"status": "complete", "identity_key": "id", "full_settings": True,
                        "sampled_tokens_repeat_exact": True, "device": device}
            replay = {**resource, "status": "passed"}
            for name, value in (("profile.json", resource), ("resume.json", replay)):
                (folder / name).write_text(json.dumps(value))
            args = SimpleNamespace(profile=folder / "profile.json", resume_verification=folder / "resume.json",
                                   judge_profile=folder / "judge.json")
            for status in (None, "failed"):
                args.judge_profile.write_text(json.dumps({"status": "complete", "identity_key": "id",
                    "live_api_measured": True, "rubric_status": status}))
                with self.assertRaisesRegex(ValueError, "rubric"):
                    profile_gate(args, {"key": "id", "config": {"stage": "grpo"}}, device)

    def test_manager_uses_script_paths_without_shell_environment_aliases(self):
        """An unset GRPO_DIR cannot redirect logs to /logs or select another model."""
        spec = importlib.util.spec_from_file_location("vest_paper_manager", ROOT / "tools/manage.py")
        manager = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(manager)
        argv = manager.command("train", manager.paths(), resume=True)
        self.assertIn("--resume", argv)
        self.assertIn("--live-judge", argv)
        self.assertNotIn("bash", argv)
        self.assertEqual(manager.paths()["config"], ROOT / "configs/grpo_vest_fulltrain.json")


if __name__ == "__main__":
    unittest.main()
